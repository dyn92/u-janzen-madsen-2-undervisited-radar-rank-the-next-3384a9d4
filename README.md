# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.py` is a self-contained Python 3 program (standard library only,
fully deterministic). For every snapshot file `<id>.in` in the input
directory it writes `{"ranked": [...]}` to `<id>.out` in the output
directory. The ranked list holds the games that have fewer than 25,000
lifetime visits at snapshot time yet are judged most likely to exceed
100,000 visits during the following 30 days, most likely first, with
at most ten entries. A snapshot with no credible candidate produces an
empty list — the program would rather call a quiet week quiet than pad
the ranking.

## How the model works

Each eligible game is scored by a logistic regression on 24 features:

- **Traffic level** — final day, trailing 3-day and 7-day averages and
  the whole-window average of daily visits, plus lifetime visits.
- **Growth** — least-squares slopes of log daily visits over the full
  window and over the last seven days.
- **Engagement** — favourites per visit and average session minutes,
  including their product.
- **Shape of the history** — days since release, number of days with
  any traffic, peak day relative to the final day, a "released within
  the last week" flag and its interaction with the weekly slope.
- **Forward view** — two 30-day projections that compound the weekly
  slope (floored at −5% per day, capped at +15% and +25%), the number
  of days the current pace would need to reach 100k, short-term
  momentum and acceleration.
- **Snapshot context** — platform drift (traffic of the last two days
  versus the first two, summed over all games) and the game's
  percentile rank among eligible games for both traffic level and
  slope.

The regression coefficients were fitted on the twelve public practice
snapshots shipped with the bounty kit and are embedded in `main.py` as
data tables.

A gate sits above the per-game scores. If platform drift is below
`DRIFT_MIN` (1.07) the week is reported quiet. It is also quiet when
the summed breakout probabilities fall below `EXPECTED_MIN` (0.9) and
even the most optimistic 30-day projection stays under the 100,000
target. Otherwise the number of picks follows the expected breakout
count, clamped between `PICKS_MIN` (4) and `PICKS_MAX` (10). All gate
constants are named at the top of `main.py`, next to `TARGET_VISITS`
and `ELIGIBLE_BELOW`. A game record with an empty daily history is
treated as a single zero-traffic day instead of causing an error;
this never changes the output for well-formed snapshots.

## Running it

```
python3 main.py <input-dir> <output-dir>
```

Without arguments it reads `/input` and writes `/output`, matching
the grader's mount points.

## Development score

Scored with the bounty's rule on the kit's public examples (worked
example weighted 4, each practice week weighted 8; a correct empty
week earns full marks), this entry totals **60.9 / 100**. The worked
example and all three no-breakout weeks score perfectly.
