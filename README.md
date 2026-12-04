# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (pure Python 3 standard library, deterministic) reads each
snapshot mounted at `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: the games still under 25,000 total visits that are
most likely to pass 100,000 visits within the 30 days after the
snapshot, likeliest first, at most 10 of them — or an empty list when
the week looks quiet.

## The model

Scoring is a logistic regression over 24 features per game:

- recent traffic levels — final day plus trailing 3-day, 7-day and
  whole-window averages;
- growth — least-squares slopes of log daily visits over the full
  window and over the last seven days;
- staying power — favourites per visit and average session minutes;
- age in days, the number of days with any traffic, and the peak day
  relative to the final day;
- two 30-day projections that compound the tail slope under different
  growth caps, the days the current pace would need to reach 100k,
  short-term momentum and acceleration;
- snapshot context — overall platform drift (last two days versus
  first two) and the game's percentile rank for level and for slope
  among the eligible games.

The coefficients were fitted on the twelve public practice snapshots
in the bounty kit. A snapshot-level gate sits on top of the per-game
scores: if platform traffic is not drifting upward, or if the summed
breakout probabilities and the best 30-day projection both stay low,
the entry predicts no breakouts for that week. The number of picks
scales with the expected breakout count, clamped between 4 and 10.
The gate thresholds live in named constants at the top of `main.py`
(`DRIFT_MIN`, `EXPECTED_MIN`, `PICKS_MIN`, `PICKS_MAX`, alongside
`TARGET_VISITS` and `ELIGIBLE_BELOW`), and a game record with no daily
history is treated as a single zero-traffic day rather than crashing;
neither change alters the output on any valid snapshot.

## Running it

```
python3 main.py <input-dir> <output-dir>
```

With no arguments it defaults to `/input` and `/output`, matching how
the grader mounts the files.

## Development score

On the kit's public examples the entry scores a weighted 60.9/100
under the bounty's scoring rule (the worked example and all three
no-breakout weeks score perfectly).
