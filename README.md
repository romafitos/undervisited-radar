# Undervisited Radar

Ranks Roblox games under 25k visits by breakout odds. A logistic model reads
each game's 14-day visit trend, favorites and session length; the list length
follows the week's expected breakout count, and flat, saturated weeks get [].

Run: `MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py`

MIT license.
