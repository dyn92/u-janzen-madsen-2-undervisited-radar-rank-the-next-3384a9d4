"""Undervisited Radar -- pick the small games most likely to break out.

For every snapshot file in the input directory this program writes a
ranked list of game ids: the titles still below 25,000 lifetime visits
that the model expects to clear 100,000 visits during the 30 days after
the snapshot date, ordered from most to least likely, capped at ten
names.  A snapshot that looks quiet produces an empty list instead.

Each eligible game is scored by a logistic regression on 24 numbers:
its recent traffic level (final day, trailing 3-day, 7-day and
whole-window averages), the least-squares slope of log daily visits
across the full window and across just the last week, favourites per
visit and mean session minutes as stickiness signals, release age, the
count of days with any traffic, the peak day relative to the final day,
two forward projections that compound the tail slope for 30 days under
different slope caps, how many days the current pace would need to
reach 100k, short-term momentum and acceleration, and two pieces of
snapshot context -- overall platform drift and the game's percentile
rank for level and for slope among the eligible set.  The regression
coefficients below were fitted against the twelve practice snapshots
shipped in the bounty kit.

Only the Python 3 standard library is used and the output is fully
deterministic: identical input always yields identical rankings.
"""

import bisect
import json
import math
import os
import sys

# Fitted logistic-regression parameters (data, copied verbatim from the
# training run): coefficient, feature mean and feature scale per slot.
WTS = [
    -4.336206515157934, -0.05034398272347058, 0.08387034445174618,
    0.011293178084344772, 0.2514886079719944, 0.7267416045137968,
    -0.6166151626024952, 0.36542761839629023, 0.22406822860939735,
    -0.22500214660389492, 0.026032291434497912, -0.5833234267960153,
    0.41578194375893857, -0.019289504968024174, 0.47317609534599203,
    -0.06747280723039757, -0.03935665215704016, 0.2070288197739333,
    0.00953157847268464, -0.13068883859391753, 0.3177567006726792,
    0.10212497847956842, 0.012235432963976398, -0.04849534730547752,
]
MU = [
    0.0, 0.8060290587825589, 0.6731755348414689, 0.6606889581983124,
    0.6753594381916211, 0.0762578509363918, 0.0727607089366021,
    0.5246721000601697, 0.6949354838709677, 0.5780501792114695,
    0.8522580645161291, 2.349344061324821, 0.7833372953571796,
    0.7998854226655293, 1.3663136165269176, 1.6414755283263585,
    1.3537040574632535, 1.3693907308922975, 0.16516129032258065,
    -0.007072052164032833, 0.5031667683023184, 0.5041962544123283,
    0.6216405860856693, 0.4339107478824912,
]
SD = [
    1.0, 0.13149902098839392, 0.2208732039983199, 0.21460571645246976,
    0.22442979694556273, 0.43470294538842946, 0.715365394429272,
    0.2984697492663668, 0.38740678536009854, 0.37716311669877906,
    0.2876971381497694, 3.7008600391041133, 0.14139621083819176,
    0.1786728103813988, 0.3795638863451307, 1.2433313778491417,
    0.3236162352825347, 1.1922852176762275, 0.37132605416474734,
    0.22241387677226185, 0.288081271266775, 0.28882515320472235,
    0.7278615897197385, 0.42144981329111875,
]

TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
HORIZON_DAYS = 30

# Snapshot-level gate thresholds (see predict): a week is only called
# active when platform traffic is drifting upward by at least
# DRIFT_MIN, and it is only reported quiet when BOTH the summed
# breakout probabilities stay below EXPECTED_MIN and even the rosiest
# 30-day projection stays below TARGET_VISITS.  When picks are made,
# their count is clamped into the PICKS_MIN..PICKS_MAX range.
DRIFT_MIN = 1.07
EXPECTED_MIN = 0.9
PICKS_MIN = 4
PICKS_MAX = 10


def slope_fit(indexed_values):
    """Least-squares slope of log(value) against the day index.

    Points whose value is not positive have no logarithm and are left
    out; with fewer than three usable points there is no trend worth
    reporting, so the slope is defined as zero.
    """
    usable = [(day, math.log(val)) for day, val in indexed_values if val > 0]
    if len(usable) < 3:
        return 0.0
    count = len(usable)
    mean_day = sum(day for day, _ in usable) / count
    mean_log = sum(lv for _, lv in usable) / count
    spread = sum((day - mean_day) ** 2 for day, _ in usable)
    if spread <= 0:
        return 0.0
    cross = sum((day - mean_day) * (lv - mean_log) for day, lv in usable)
    return cross / spread


def raw_feats(game):
    """Distil one game's raw record into the quantities the model eats."""
    # Edge guard: a record with no daily history at all is treated as a
    # single zero-traffic day instead of crashing on daily[-1]; records
    # with any history (all valid input) are completely unaffected.
    daily = game["daily_visits"] or [0]
    visits = game["visits"]

    last_day = daily[-1]
    mean_3 = sum(daily[-3:]) / 3
    mean_7 = sum(daily[-7:]) / 7
    mean_all = sum(daily) / len(daily)
    # The four days just before the final three, for acceleration.
    earlier_4 = sum(daily[-7:-3]) / 4 if len(daily) >= 7 else mean_3

    indexed = list(enumerate(daily))
    trend_all = slope_fit(indexed)
    trend_tail = slope_fit(indexed[-7:])

    active_days = sum(1 for val in daily if val > 0)
    peak_day = max(daily)
    fav_rate = game["favorites"] / visits if visits else 0.0

    def project(slope_cap, starting_rate):
        # Compound the tail trend for HORIZON_DAYS days, never letting
        # the daily growth rate drop below -5% or exceed the cap, and
        # add the accumulated visits on top of the lifetime total.
        rate = max(-0.05, min(slope_cap, trend_tail))
        running = starting_rate
        gained = 0.0
        for step in range(HORIZON_DAYS):
            if step:
                running *= math.exp(rate)
            gained += running
        return visits + gained

    is_young = 1.0 if game["days_since_release"] <= 7 else 0.0
    return {
        "v": visits,
        "l1": last_day,
        "l3": mean_3,
        "l7": mean_7,
        "l14": mean_all,
        "sl_all": trend_all,
        "sl_tail": trend_tail,
        "nz": active_days,
        "peak": peak_day,
        "fav": fav_rate,
        "sess": game["avg_session_min"],
        "age": game["days_since_release"],
        "proj15": project(0.15, mean_3),
        "proj25": project(0.25, mean_3),
        "young": is_young,
        "need_days": (TARGET_VISITS - visits) / max(1.0, mean_3),
        "momentum": last_day / max(1.0, mean_7),
        "accel": mean_3 / max(1.0, earlier_4),
    }


def vectorize(feats, context):
    """Assemble the fixed 24-slot feature vector for one game.

    ``context`` carries the snapshot-wide drift figure and this game's
    percentile ranks among the eligible games.
    """
    return [
        1.0,
        math.log1p(feats["v"]) / 10,
        math.log1p(feats["l3"]) / 7,
        math.log1p(feats["l7"]) / 7,
        math.log1p(feats["l1"]) / 7,
        feats["sl_all"] * 5,
        feats["sl_tail"] * 5,
        feats["fav"] * 10,
        feats["sess"] / 20,
        min(feats["age"], 60) / 60,
        feats["nz"] / 14,
        feats["peak"] / max(1.0, feats["l1"]),
        math.log1p(feats["proj15"]) / 12,
        math.log1p(feats["proj25"]) / 12,
        context["drift"],
        feats["l3"] / max(1.0, feats["l14"]),
        math.log1p(feats["need_days"]) / 5,
        feats["momentum"],
        feats["young"],
        feats["sl_tail"] * feats["young"] * 5,
        context["pct_l3"],
        context["pct_slope"],
        math.log1p(feats["accel"]) / 2,
        feats["fav"] * feats["sess"] / 2,
    ]


def predict(snapshot):
    """Return the ranked breakout picks for one snapshot (maybe empty)."""
    games = snapshot["games"]

    # Platform drift: traffic in the last two days versus the first two.
    opening = sum(sum(g["daily_visits"][:2]) for g in games)
    closing = sum(sum(g["daily_visits"][-2:]) for g in games)
    drift = closing / max(1, opening)

    eligible = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    if not eligible:
        return []

    feats = [raw_feats(g) for g in eligible]
    levels = sorted(f["l3"] for f in feats)
    slopes = sorted(f["sl_tail"] for f in feats)

    def percentile(sorted_values, value):
        return bisect.bisect(sorted_values, value) / max(1, len(sorted_values))

    probabilities = []
    for f in feats:
        context = {
            "drift": drift,
            "pct_l3": percentile(levels, f["l3"]),
            "pct_slope": percentile(slopes, f["sl_tail"]),
        }
        vec = vectorize(f, context)
        logit = sum(
            coef * (vec[i] - MU[i]) / SD[i] for i, coef in enumerate(WTS)
        )
        logit = max(-30.0, min(30.0, logit))
        probabilities.append(1.0 / (1.0 + math.exp(-logit)))

    expected = sum(probabilities)
    best_projection = max(f["proj25"] for f in feats)

    # Snapshot-level gate: a falling platform, or a week where neither
    # the expected breakout count nor the rosiest projection reaches
    # the target, is reported as a quiet week with no picks at all.
    if drift < DRIFT_MIN:
        return []
    if expected < EXPECTED_MIN and best_projection < TARGET_VISITS:
        return []

    how_many = max(
        PICKS_MIN, min(PICKS_MAX, round(expected * 0.85), len(eligible))
    )
    by_probability = sorted(
        range(len(probabilities)), key=lambda i: -probabilities[i]
    )
    return [eligible[i]["id"] for i in by_probability[:how_many]]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name)) as handle:
            snapshot = json.load(handle)
        result = {"ranked": predict(snapshot)}
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(sys.argv)
