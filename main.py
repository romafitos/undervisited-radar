"""Undervisited Radar: pick the Roblox games (visits < 25k) likely to break out.
A logistic model scores each game from its 14-day trend; list length follows
the expected breakout count; flat, saturated weeks return an empty list."""
import json, math, os

# logistic weights, feature means and spreads (22 game + 5 week features)
W = [.4097, -.2204, .2778, -.4822, -.6389, .3194, .3656, .1142, -.5312, .3198,
     .2562, -.1071, -.0566, .1705, .4325, .6739, .2128, .2619, -.3638, .173,
     .1082, .1253, -.1305, -.1319, .2058, .5598, -.0237]
B = -5.4964
MU = [4.6248, 5.963, .0156, .0234, .2639, .4346, .4167, 1.0823, 3.7542, .5247,
      1.3899, 3.2573, 29.404, .1437, .8372, 4.7275, .0874, .8111, 3.4525,
      .8523, .0101, .0273, 1.2361, 11.8456, .0998, .0156, 12.6641]
SD = [1.5022, 6.875, .1521, .0583, .2566, .1897, .3366, 1.9301, 6.3731, .2985,
      .7748, 4.3352, 61.3387, .3507, 2.0807, 1.571, .3996, .6343, 1.5843,
      .2877, .091, .2525, .2122, .3968, .0713, .0302, 2.9995]


def dv(g):
    return g.get("daily_visits") or [0]


def age(g):
    return g.get("days_since_release", 30) or 30


def feats(g):
    d = list(dv(g))
    n = len(d)
    vis = g.get("visits", 0) or 0
    fr = (g.get("favorites", 0) or 0) / max(vis, 1)
    ses = g.get("avg_session_min", 10.0) or 10.0
    t = age(g)
    i0 = next((i for i, x in enumerate(d) if x > 0), n)
    hist = d[i0:]
    k = min(7, len(hist))
    w = hist[-k:] if k else [1]
    xs = list(range(len(w)))
    ys = [math.log(max(x, 1)) for x in w]
    mx = sum(xs) / len(w)
    my = sum(ys) / len(w)
    den = sum((x - mx) ** 2 for x in xs)
    if den:
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
        a = my - b * mx
    else:
        a, b = my, 0.0
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    ss = sum(r * r for r in res)
    sig = math.sqrt(ss / max(len(w) - 2, 1)) if len(w) >= 3 else 0.5
    vl = sum((y - sum(ys) / len(ys)) ** 2 for y in ys)
    inc = sum(1 for i in range(max(1, n - 6), n) if d[i] > d[i - 1]) if n >= 2 else 0
    m7 = sum(d[-7:]) / 7.0
    m3 = sum(d[-3:]) / 3.0
    h = n // 2
    g2 = (sum(d[h:]) / max(n - h, 1)) / max(sum(d[:h]) / max(h, 1), 1.0)
    l7 = math.log(m7 + 1)
    lg = math.log(max(g2, 0.05))
    yo = 1.0 if t <= 5 else 0.0
    ll = math.log(d[-1] + 1)
    return [l7, (l7 - 6.55) ** 2, b, b * b, sig, inc / 6.0,
            1.0 - ss / max(vl, 1e-9), lg, (lg - math.log(3.5)) ** 2, fr * 10.0,
            ses / 10.0, t / 30.0, (t / 30.0) ** 2, yo, yo * ll, ll,
            math.log((m3 + 1) / (m7 + 1)),
            math.log(max(max(d) / max(sum(d) / n, 1.0), 1.0)),
            math.log(max(100000 - vis, 1) / max(m7 * 30.0, 1.0)),
            len(hist) / 14.0, b * fr * 10.0, b * ses / 10.0]


def predict(s):
    games = s.get("games") or []
    el = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not el:
        return []
    rows = [feats(g) for g in el]
    nd = min((len(dv(g)) for g in games), default=0)
    tot = [sum(dv(g)[i] for g in games) for i in range(nd)]
    h = nd // 2
    dr = (sum(tot[h:]) / max(nd - h, 1)) / max(sum(tot[:h]) / max(h, 1), 1.0)
    t0 = tot[0] if tot else 0
    if dr < 1.08 and t0 > 170000:  # flat, saturated week: nobody breaks out
        return []
    fq = sum(1 for g, r in zip(el, rows) if 0.1 <= r[2] < 0.3 and age(g) < 60)
    ny = sum(1 for g in el if age(g) <= 5 and dv(g)[-1] >= 400)
    wk = [dr, math.log(max(t0, 1)), fq / len(el),
          sum(r[2] for r in rows) / len(rows), float(ny)]
    sc = []
    for g, r in zip(el, rows):
        z = B
        for c, x, m, sd in zip(W, r + wk, MU, SD):
            z += c * (x - m) / sd
        p = 1.0 if z > 30 else 0.0 if z < -30 else 1.0 / (1.0 + math.exp(-z))
        sc.append((p, str(g.get("id"))))
    e = sum(p for p, _ in sc)
    if e < 0.5:
        return []
    sc.sort(key=lambda q: (-q[0], q[1]))
    return [i for p, i in sc if p >= 0.03][:min(max(int(round(e)), 1), 10)]


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(dst, exist_ok=True)
    try:
        names = sorted(os.listdir(src))
    except OSError:
        names = []
    for f in names:
        if not f.endswith(".in"):
            continue
        try:
            with open(os.path.join(src, f), encoding="utf-8") as fh:
                out = predict(json.load(fh))
        except Exception:
            out = []
        with open(os.path.join(dst, f[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": out}) + "\n")


if __name__ == "__main__":
    main()
