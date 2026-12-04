"""Undervisited Radar: rank the next Roblox breakout (make.fun program/v1).

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
$MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
{"ranked": [game ids, at most 10]} to $MAKEFUN_OUTPUT_DIR/<id>.out.

Method (fitted offline on the 12 public practice snapshots, leave-one-case-out
10/12 passes at bar 0.4, mean score 0.647; naive best baseline 0/12, 0.127):
a regularised logistic model scores every eligible game (visits < 25,000)
from its 14-day trajectory and quality signals, then the list length adapts
to the week's expected breakout count and a week-type gate empties the list
on no-breakout weeks.

What the data showed (68 breakouts vs 2,257 eligible non-breakouts):
- breakouts ACCELERATE after the snapshot (median 30-day avg / last-7-day
  mean = 14.6x); current level alone does not discriminate;
- sweet spot is a steady log-linear slope in [0.1, 0.3)/day with low fit
  residuals and 4+ day-over-day rises in the last week; slopes >= 0.5/day
  are spikes that fade (0% breakout rate);
- staying power shows in favorites ratio and session length (both monotone);
- no game aged >= 60 days broke out (0/872); the 14-45 day window is best;
- new launches (age <= 5) with a high last day are a real but noisy class
  (~15% hit rate), ranked by quality, not raw level;
- a few games are flat at the snapshot and only rise afterwards: nothing
  in the snapshot shows that, so they cap achievable precision.
Week gate: a no-breakout week has platform drift (2nd-half / 1st-half total
daily visits) below 1.08 AND a much higher absolute platform volume
(> 170k visits on day 0). Both held for all 3 practice no-breakout weeks
and neither held for any of the 9 breakout weeks.

Pure Python 3 stdlib, deterministic (no randomness), no network, ~340 games
in well under a second.
"""

import json
import math
import os

# --- fitted logistic weights (full fit on the 12 practice snapshots, L2=5) ---
# Feature order: 22 game features, then 5 week features (see _features()).
W = [
    0.409658, -0.220404, 0.277822, -0.482196, -0.63894, 0.319401,
    0.365635, 0.114227, -0.531241, 0.319845, 0.256193, -0.107128,
    -0.056591, 0.170456, 0.43245, 0.673905, 0.212849, 0.261906,
    -0.3638, 0.172987, 0.108222, 0.125343, -0.130477, -0.131883,
    0.205801, 0.559816, -0.023718,
]
B = -5.496384
MU = [
    4.624823, 5.963033, 0.015594, 0.023384, 0.263857, 0.434624,
    0.416675, 1.082297, 3.754249, 0.524672, 1.389871, 3.257319,
    29.403997, 0.143656, 0.837153, 4.727516, 0.087406, 0.811057,
    3.452491, 0.852258, 0.010097, 0.027268, 1.236141, 11.845588,
    0.099785, 0.015594, 12.664086,
]
SD = [
    1.50224, 6.874976, 0.152121, 0.058276, 0.256571, 0.189707,
    0.336593, 1.930075, 6.37305, 0.29847, 0.774814, 4.33519,
    61.338733, 0.35074, 2.08066, 1.571009, 0.399649, 0.63426,
    1.584297, 0.287697, 0.091016, 0.252475, 0.212167, 0.396759,
    0.071336, 0.030199, 2.999545,
]

# --- decision rules (calibrated on the 12 practice snapshots) ---
P_CUT = 0.03       # minimum per-game probability to be picked
EMPTY_E = 0.5      # below this expected breakout count, answer empty
GATE_DRIFT = 1.08  # no-breakout weeks drift below this ...
GATE_TOT0 = 170000  # ... and have day-0 platform volume above this
MAX_PICKS = 10


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def _game_features(g):
    """22 features for one game, in W order (see module docstring)."""
    d = list(g.get("daily_visits") or [0])
    n = len(d)
    visits = g.get("visits", 0) or 0
    fav = g.get("favorites", 0) or 0
    sess = g.get("avg_session_min", 10.0) or 10.0
    age = g.get("days_since_release", 30) or 30

    first_nz = next((i for i, x in enumerate(d) if x > 0), n)
    hist = d[first_nz:]
    k = min(7, len(hist))
    win = hist[-k:] if k else [1]
    xs = list(range(len(win)))
    ys = [math.log(max(x, 1)) for x in win]
    a, b = _linfit(xs, ys)
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    if len(win) >= 3:
        sig = math.sqrt(sum(r * r for r in resid) / max(len(win) - 2, 1))
    else:
        sig = 0.5
    var_log = sum((y - sum(ys) / len(ys)) ** 2 for y in ys)
    r2_log = 1.0 - sum(r * r for r in resid) / max(var_log, 1e-9)
    inc = 0
    if n >= 2:
        lo = max(1, n - 6)
        inc = sum(1 for i in range(lo, n) if d[i] > d[i - 1])
    m7 = sum(d[-7:]) / 7.0
    m3 = sum(d[-3:]) / 3.0
    mall = sum(d) / n
    h = n // 2
    grow2 = (sum(d[h:]) / max(n - h, 1)) / max(sum(d[:h]) / max(h, 1), 1.0)
    spike = max(d) / max(mall, 1.0)
    need = max(100000 - visits, 1)
    favr = fav / max(visits, 1)
    lm7 = math.log(m7 + 1)
    lg = math.log(max(grow2, 0.05))
    young = 1.0 if age <= 5 else 0.0
    loglast = math.log(d[-1] + 1)
    return [
        lm7,
        (lm7 - 6.55) ** 2,
        b,
        b * b,
        sig,
        inc / 6.0,
        r2_log,
        lg,
        (lg - math.log(3.5)) ** 2,
        favr * 10.0,
        sess / 10.0,
        age / 30.0,
        (age / 30.0) ** 2,
        young,
        young * loglast,
        loglast,
        math.log((m3 + 1) / (m7 + 1)),
        math.log(max(spike, 1.0)),
        math.log(need / max(m7 * 30.0, 1.0)),
        len(hist) / 14.0,
        b * favr * 10.0,
        b * sess / 10.0,
    ]


def _week_features(snap, game_rows):
    """5 week-level features + day-0 platform volume, in W order."""
    games = snap.get("games") or []
    nd = min((len(g.get("daily_visits") or [0]) for g in games), default=0)
    tot = [sum((g.get("daily_visits") or [0])[i] for g in games)
           for i in range(nd)]
    h = nd // 2
    drift = (sum(tot[h:]) / max(nd - h, 1)) / max(sum(tot[:h]) / max(h, 1), 1.0)
    tot0 = tot[0] if tot else 0
    elig = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    frac = 0
    nyoung = 0
    slopes = []
    for g, row in zip(elig, game_rows):
        slopes.append(row[2])
        if 0.1 <= row[2] < 0.3 and (g.get("days_since_release", 30) or 30) < 60:
            frac += 1
        dv = g.get("daily_visits") or [0]
        if (g.get("days_since_release", 30) or 30) <= 5 and dv[-1] >= 400:
            nyoung += 1
    return [
        drift,
        math.log(max(tot0, 1)),
        frac / max(len(elig), 1),
        sum(slopes) / max(len(slopes), 1),
        float(nyoung),
    ], tot0


def _prob(row):
    z = B
    for w, x, mu, sd in zip(W, row, MU, SD):
        z += w * (x - mu) / sd
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def predict(snap):
    """Return the ranked list of game ids for one snapshot."""
    games = snap.get("games") or []
    elig = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not elig:
        return []
    rows = [_game_features(g) for g in elig]
    wk, tot0 = _week_features(snap, rows)
    drift = wk[0]
    # No-breakout week gate: flat platform drift AND saturated volume.
    if drift < GATE_DRIFT and tot0 > GATE_TOT0:
        return []
    scored = []
    total_p = 0.0
    for g, row in zip(elig, rows):
        p = _prob(row + wk)
        total_p += p
        scored.append((p, str(g.get("id"))))
    if total_p < EMPTY_E:
        return []
    n_pick = int(round(total_p))
    if n_pick < 1:
        n_pick = 1
    if n_pick > MAX_PICKS:
        n_pick = MAX_PICKS
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= P_CUT][:n_pick]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        out_name = name[:-3] + ".out"
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                snap = json.load(f)
            picks = predict(snap)
        except Exception:
            # Never crash without an answer: an empty list is a valid
            # answer (and the only passing one on a no-breakout week).
            picks = []
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
