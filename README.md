# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (pure Python 3 standard library, deterministic) reads the snapshot
mounted at `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: the games under 25,000 total visits most likely to pass
100,000 visits within the 30 days after the snapshot, likeliest first, at
most 10 — or an empty list when the week looks quiet.

The model is a logistic regression over 24 features per game: recent visit
levels, log-growth slopes (whole window and tail), favorites per visit and
session length as staying power, age, two exponential-growth projections of
the 30-day total, pace-to-100k, momentum and acceleration, plus snapshot
context (platform drift and within-snapshot percentiles). Weights were
fitted on the twelve public practice snapshots in the bounty kit; a
snapshot-level gate (platform drift plus summed breakout probability) keeps
quiet weeks empty. On the kit's public examples the entry reproduces the
reference behaviour with a weighted dev score of 60.9/100 (the brief's
example and all three no-breakout weeks score perfectly).

Run locally:

```
python3 main.py <input-dir> <output-dir>
```

With no arguments it uses `/input` and `/output`, as the grader mounts them.
