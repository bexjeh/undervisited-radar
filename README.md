# Undervisited Radar: Rank the Next Roblox Breakout

[![undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bexjeh/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bexjeh/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one snapshot of Roblox game records and writes a ranked shortlist of
the games under 25,000 total visits most likely to pass 100,000 visits
within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a logistic model fitted on the 12 public practice snapshots. The model
combines:

- **Sustained growth, not spikes.** Each game's 14 daily visit counts are
  despiked (capped at 3x the median nonzero day) before a log-linear growth
  slope is fitted, so a single viral day cannot masquerade as a trend.
- **Level against the gap.** The recent daily level is compared with the
  visits still needed to reach 100,000, so a game must plausibly close the
  gap in 30 days.
- **Staying power.** Favorites share and average session length, which the
  practice data shows decide whether growth keeps going or fizzles.
- **Steadiness.** The share of recent days that rose day over day: genuine
  growers climb most days, noisy games do not.
- **Week kind.** The platform-wide drift (total daily visits, last day vs
  first) separates quiet, normal and viral weeks from weeks where nothing
  breaks out.

The list length is then chosen to maximise the expected checker score under
the model's own probabilities, computed exactly with a Poisson-binomial
distribution. A flat-or-falling week gets an empty list (any pick scores 0
there); a viral week always fills all ten slots, because with more than ten
breakouts extra picks are free.

## Usage

The grader runs the program with one snapshot mounted at `/input/<id>.in`;
it writes `{"ranked": [...]}` to `/output/<id>.out`. Locally:

```sh
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output python3 main.py
```

## Local results

Scored with the kit's own checker on the 13 public examples
(`node examples/reference/checker/pack/main.ts`):

- Example `ex1`: score 1.0000 (pass, picks `g114` alone).
- Practice snapshots: **10 of 12 pass at the 0.4 bar** (p02 0.64, p03 0.77,
  p05 0.56, p06 0.65, p07 0.52, p08 0.87, p09 0.58; all three no-breakout
  weeks score 1.0000 with an empty list).
- The two misses are quiet weeks (p01 0.00, p04 0.21) whose breakouts
  include games that were flat or declining at the snapshot and only started
  rising afterwards — nothing in the snapshot shows that.
- Leave-one-case-out cross-validation of the same model: 10 of 12 pass,
  mean score 0.62.
- Runtime: about 0.05 s per snapshot, deterministic (identical bytes on
  repeat runs).
