"""Undervisited Radar: forecast which small games break out next.

The program scans a directory of snapshot files.  Every snapshot lists
games together with their lifetime visit totals and a recent daily
traffic history.  For each snapshot the program emits the ids of the
games that are still small -- fewer than 25,000 lifetime visits -- yet
look likely to pass 100,000 visits within thirty days of the snapshot.
Ids come out best-first and there are never more than ten of them.
When a snapshot shows no credible breakout candidate the answer is an
empty ranking rather than a forced guess.

Scoring is done by a logistic regression over twenty-four features per
game.  The features mix the game's own recent traffic (last day,
short and long trailing averages), the trend of its log traffic over
the whole window and over the final week, engagement ratios
(favourites per visit, average session length), age and activity
counts, two compounded thirty-day traffic projections, the time the
present pace would need to reach the target, momentum and
acceleration ratios, and two snapshot-relative quantities: how the
game's level and slope rank against the other eligible games, plus the
platform-wide traffic drift of the snapshot itself.  On top of the
per-game probabilities a snapshot gate decides whether the week is
active at all and how many picks to return.

Everything is plain Python 3 standard library and the computation is
deterministic, so the same input directory always produces the same
output files.
"""

import bisect
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model parameters.  These three tables are pure data produced by
# the offline training run: COEF holds one logistic coefficient per
# feature slot, while CENTRE and SPREAD hold the mean and scale used to
# standardise each slot before the coefficients are applied.  Slot zero
# is the intercept (centre 0, spread 1).
# ---------------------------------------------------------------------------
COEF = (
    -4.336206515157934, -0.05034398272347058, 0.08387034445174618,
    0.011293178084344772, 0.2514886079719944, 0.7267416045137968,
    -0.6166151626024952, 0.36542761839629023, 0.22406822860939735,
    -0.22500214660389492, 0.026032291434497912, -0.5833234267960153,
    0.41578194375893857, -0.019289504968024174, 0.47317609534599203,
    -0.06747280723039757, -0.03935665215704016, 0.2070288197739333,
    0.00953157847268464, -0.13068883859391753, 0.3177567006726792,
    0.10212497847956842, 0.012235432963976398, -0.04849534730547752,
)
CENTRE = (
    0.0, 0.8060290587825589, 0.6731755348414689, 0.6606889581983124,
    0.6753594381916211, 0.0762578509363918, 0.0727607089366021,
    0.5246721000601697, 0.6949354838709677, 0.5780501792114695,
    0.8522580645161291, 2.349344061324821, 0.7833372953571796,
    0.7998854226655293, 1.3663136165269176, 1.6414755283263585,
    1.3537040574632535, 1.3693907308922975, 0.16516129032258065,
    -0.007072052164032833, 0.5031667683023184, 0.5041962544123283,
    0.6216405860856693, 0.4339107478824912,
)
SPREAD = (
    1.0, 0.13149902098839392, 0.2208732039983199, 0.21460571645246976,
    0.22442979694556273, 0.43470294538842946, 0.715365394429272,
    0.2984697492663668, 0.38740678536009854, 0.37716311669877906,
    0.2876971381497694, 3.7008600391041133, 0.14139621083819176,
    0.1786728103813988, 0.3795638863451307, 1.2433313778491417,
    0.3236162352825347, 1.1922852176762275, 0.37132605416474734,
    0.22241387677226185, 0.288081271266775, 0.28882515320472235,
    0.7278615897197385, 0.42144981329111875,
)

# Breakout definition and eligibility ceiling.
TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
HORIZON_DAYS = 30

# Snapshot gate constants.  A week counts as active only when the
# platform drift reaches DRIFT_MIN.  It is declared quiet when the
# expected number of breakouts is under EXPECTED_MIN *and* even the
# most optimistic projection cannot reach the target.  The number of
# returned picks is always clamped into PICKS_MIN..PICKS_MAX.
DRIFT_MIN = 1.07
EXPECTED_MIN = 0.9
PICKS_MIN = 4
PICKS_MAX = 10


def _log_trend(pairs):
    """Slope of the least-squares line through (day, log value) points.

    Days with a non-positive value cannot be logged and are skipped.
    Fewer than three usable points, or days that do not vary at all,
    yield a slope of exactly zero.
    """
    pts = [(d, math.log(v)) for d, v in pairs if v > 0]
    if len(pts) < 3:
        return 0.0
    n = float(len(pts))
    avg_day = sum(d for d, _ in pts) / n
    avg_log = sum(lv for _, lv in pts) / n
    denom = sum((d - avg_day) ** 2 for d, _ in pts)
    if denom <= 0:
        return 0.0
    numer = sum((d - avg_day) * (lv - avg_log) for d, lv in pts)
    return numer / denom


def _summarise(game):
    """Reduce one raw game record to the summary numbers the model uses."""
    # Guard for degenerate records: an empty history is read as one
    # silent day so the indexing below never fails; genuine records
    # always carry a history and are unaffected.
    history = game["daily_visits"] or [0]
    total = game["visits"]

    final_day = history[-1]
    avg3 = sum(history[-3:]) / 3.0
    avg7 = sum(history[-7:]) / 7.0
    avg_all = sum(history) / len(history)
    # The four days preceding the final three feed the acceleration
    # ratio; short histories fall back to the 3-day average.
    if len(history) >= 7:
        prior4 = sum(history[-7:-3]) / 4.0
    else:
        prior4 = avg3

    numbered = list(enumerate(history))
    trend_full = _log_trend(numbered)
    trend_week = _log_trend(numbered[-7:])

    def compound(cap):
        """Project 30 days of traffic at the (capped) weekly trend."""
        growth = trend_week
        if growth < -0.05:
            growth = -0.05
        elif growth > cap:
            growth = cap
        rate_today = avg3
        gained = 0.0
        for day_index in range(HORIZON_DAYS):
            if day_index > 0:
                rate_today *= math.exp(growth)
            gained += rate_today
        return total + gained

    return {
        "total": total,
        "final": final_day,
        "avg3": avg3,
        "avg7": avg7,
        "avg_all": avg_all,
        "trend_full": trend_full,
        "trend_week": trend_week,
        "days_live": sum(1 for v in history if v > 0),
        "peak": max(history),
        "fav_ratio": (game["favorites"] / total) if total else 0.0,
        "session": game["avg_session_min"],
        "age": game["days_since_release"],
        "young": 1.0 if game["days_since_release"] <= 7 else 0.0,
        "forecast_low": compound(0.15),
        "forecast_high": compound(0.25),
        "days_needed": (TARGET_VISITS - total) / max(1.0, avg3),
        "momentum": final_day / max(1.0, avg7),
        "accel": avg3 / max(1.0, prior4),
    }


def _feature_row(stats, drift, rank_level, rank_slope):
    """Build the 24-slot feature vector for one summarised game.

    ``drift`` is the snapshot-wide traffic drift; ``rank_level`` and
    ``rank_slope`` are this game's percentile ranks (0..1) for its
    3-day traffic level and its weekly trend among the eligible games
    of the same snapshot.
    """
    return [
        1.0,
        math.log1p(stats["total"]) / 10.0,
        math.log1p(stats["avg3"]) / 7.0,
        math.log1p(stats["avg7"]) / 7.0,
        math.log1p(stats["final"]) / 7.0,
        stats["trend_full"] * 5.0,
        stats["trend_week"] * 5.0,
        stats["fav_ratio"] * 10.0,
        stats["session"] / 20.0,
        min(stats["age"], 60) / 60.0,
        stats["days_live"] / 14.0,
        stats["peak"] / max(1.0, stats["final"]),
        math.log1p(stats["forecast_low"]) / 12.0,
        math.log1p(stats["forecast_high"]) / 12.0,
        drift,
        stats["avg3"] / max(1.0, stats["avg_all"]),
        math.log1p(stats["days_needed"]) / 5.0,
        stats["momentum"],
        stats["young"],
        stats["trend_week"] * stats["young"] * 5.0,
        rank_level,
        rank_slope,
        math.log1p(stats["accel"]) / 2.0,
        stats["fav_ratio"] * stats["session"] / 2.0,
    ]


def _breakout_probability(row):
    """Apply the standardised logistic regression to a feature row."""
    score = 0.0
    for slot, coef in enumerate(COEF):
        score += coef * (row[slot] - CENTRE[slot]) / SPREAD[slot]
    if score > 30.0:
        score = 30.0
    elif score < -30.0:
        score = -30.0
    return 1.0 / (1.0 + math.exp(-score))


def rank_snapshot(snapshot):
    """Return the ordered breakout picks for one snapshot dict."""
    games = snapshot["games"]

    # Platform drift compares the traffic of the last two days in each
    # game's history with that of its first two days, summed over the
    # whole snapshot.
    head = sum(sum(g["daily_visits"][:2]) for g in games)
    tail = sum(sum(g["daily_visits"][-2:]) for g in games)
    drift = tail / max(1, head)

    pool = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    if not pool:
        return []

    stats = [_summarise(g) for g in pool]
    level_axis = sorted(s["avg3"] for s in stats)
    slope_axis = sorted(s["trend_week"] for s in stats)

    def percentile(axis, value):
        return bisect.bisect(axis, value) / max(1, len(axis))

    chances = []
    for s in stats:
        row = _feature_row(
            s,
            drift,
            percentile(level_axis, s["avg3"]),
            percentile(slope_axis, s["trend_week"]),
        )
        chances.append(_breakout_probability(row))

    expected = sum(chances)
    rosiest = max(s["forecast_high"] for s in stats)

    # Snapshot gate: a non-rising platform is quiet by definition, and
    # so is a week whose expected breakout count and best projection
    # both fall short of the target.
    if drift < DRIFT_MIN:
        return []
    if expected < EXPECTED_MIN and rosiest < TARGET_VISITS:
        return []

    wanted = round(expected * 0.85)
    if wanted > PICKS_MAX:
        wanted = PICKS_MAX
    if wanted > len(pool):
        wanted = len(pool)
    if wanted < PICKS_MIN:
        wanted = PICKS_MIN

    order = sorted(range(len(chances)), key=lambda i: -chances[i])
    return [pool[i]["id"] for i in order[:wanted]]


def main(argv):
    source_dir = argv[1] if len(argv) > 1 else "/input"
    dest_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(dest_dir, exist_ok=True)
    for entry in sorted(os.listdir(source_dir)):
        if not entry.endswith(".in"):
            continue
        with open(os.path.join(source_dir, entry)) as fh:
            snapshot = json.load(fh)
        payload = {"ranked": rank_snapshot(snapshot)}
        out_name = entry[: -len(".in")] + ".out"
        with open(os.path.join(dest_dir, out_name), "w") as fh:
            fh.write(json.dumps(payload) + "\n")


if __name__ == "__main__":
    main(sys.argv)
