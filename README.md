# Undervisited Radar: Rank the Next Roblox Breakout

An entry for the make.fun competition **Undervisited Radar: Rank the Next Roblox Breakout** (`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`): a program that reads one snapshot of Roblox game records and writes a ranked shortlist of the games under 25,000 visits most likely to pass 100,000 visits within the next 30 days.

## The program

`main.py` (Python 3.13, standard library only; no network; deterministic) reads the snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible game ids, likeliest first — to `/output/<id>.out`.

It fits an OLS model on log future-30-day visits (fitted on the kit's 12 public practice snapshots, R²≈0.86) and converts it to a breakout probability against the visits still needed to reach 100,000. Features include spike-cleaned median level, a Theil–Sen log-slope shrunk by history length, slope saturation terms, step-up vs one-day-spike decay, favorites ratio, session length, release age, and the platform-wide drift. The list length maximises expected nDCG under a breakout-count prior from the drift; when the drift marks a week where nothing breaks out, it answers with an empty list.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py   # writes out/<id>.out
```

Without those variables it reads `/input/<id>.in` and writes `/output/<id>.out`, as the sandbox expects. About 0.05 s per case (cap 2 s).

## Local verification

Against the kit's 13 public examples with the kit checker: 12/13 pass (ex1 score 1.0; 11/12 practice snapshots at the 0.4 bar; the one miss, p01, scores 0.387). Leave-one-case-out validation gives the same 11/12, so the fit is not overfit to the practice set.

## License

MIT

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ZKCLJW/undervisited-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ZKCLJW/undervisited-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
