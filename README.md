# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/romafitos/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/romafitos/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, Top-15 paid). `main.py` (Python 3 stdlib only, no network) reads one snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` and writes a ranked list of at most 10 eligible game ids (visits < 25,000) to `$MAKEFUN_OUTPUT_DIR/<id>.out` — the games most likely to pass 100,000 visits within 30 days.

## Method

A regularised logistic model scores every eligible game from its 14-day trajectory and quality signals, fitted offline on the 12 public practice snapshots. The list length adapts to the week's expected breakout count, and a week-type gate answers with an empty list on no-breakout weeks (the only passing answer there).

What the practice data showed (68 breakouts vs 2,257 eligible non-breakouts):

- Breakouts **accelerate** after the snapshot (median 30-day average / last-7-day mean = 14.6x). Current level alone does not discriminate.
- Sweet spot: steady log-linear slope in [0.1, 0.3)/day with low fit residuals and 4+ day-over-day rises in the last week. Slopes >= 0.5/day are one-day spikes that fade (0% breakout rate).
- Staying power shows in favorites ratio and session length (both monotone).
- No game aged >= 60 days broke out (0/872); the 14–45 day window is best.
- New launches (age <= 5) with a high last day are a real but noisy class (~15% hit rate), ranked by quality, not raw level.
- A few games are flat at the snapshot and only rise afterwards — nothing in the snapshot shows that, so they cap achievable precision.

Week gate: a no-breakout week has platform drift (2nd-half / 1st-half total daily visits) below 1.08 **and** much higher absolute platform volume (> 170k visits on day 0). Both held for all 3 practice no-breakout weeks, and neither held for any of the 9 breakout weeks.

## Validation (official checker, bar 0.4)

| case | type | score | result |
|------|------|-------|--------|
| ex1 | example | 1.000 | pass |
| p01 | quiet (T=2) | 0.387 | fail |
| p02 | quiet (T=2) | 0.296 | fail |
| p03 | quiet (T=3) | 0.469 | pass |
| p04 | normal (T=5) | 0.640 | pass |
| p05 | normal (T=4) | 0.509 | pass |
| p06 | normal (T=7) | 0.784 | pass |
| p07 | viral (T=15) | 0.560 | pass |
| p08 | viral (T=14) | 0.864 | pass |
| p09 | viral (T=16) | 0.505 | pass |
| p10–p12 | no breakout | 1.000 | pass (empty list) |

Practice: **10/12 pass, mean score 0.668** (leave-one-case-out: 10/12, mean 0.647). Best naive baseline: 0/12, mean 0.127. Two quiet weeks miss by a hair — with only 2 true breakouts, rank-1 precision is a coin flip against young-launch lookalikes.

Deterministic: two runs write byte-identical output. Runtime ~40 ms per case under `env -i python3 -I -S` (cap 2 s).

## Run locally

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

Grade it exactly like the server does, from the unpacked kit directory:

```sh
node cli/makefun.mjs grade-local --kit . --bot /path/to/undervisited-radar --driver process
```

## License

MIT — see [LICENSE](LICENSE).
