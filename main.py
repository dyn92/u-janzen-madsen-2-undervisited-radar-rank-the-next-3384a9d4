"""Undervisited Radar: rank the games in a snapshot most likely to break out.

Reads the single snapshot mounted at /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out: the ids of games under 25,000 total
visits that this model expects to pass 100,000 visits within the 30 days
after the snapshot, likeliest first, at most 10 of them (an empty list when
the week looks quiet).

The model is a logistic regression over 24 features per game: recent visit
levels (last day / 3 / 7 / 14 days), log-growth slopes over the whole window
and the tail, favorites per visit and average session length as staying
power, age, non-zero days, peak-to-current ratio, two exponential-growth
projections of the 30-day total, days needed to reach 100k at the current
pace, momentum and acceleration, plus snapshot context (platform drift and
each game's percentile of level and slope among the eligible games). The
weights were fitted on the twelve public practice snapshots.

A snapshot-level gate keeps quiet weeks empty: if the platform's total
visits are not drifting up, or the summed breakout probabilities and the
best projection both stay low, the entry predicts no breakouts.

Pure Python 3 standard library; fully deterministic.
"""

import bisect
import json
import math
import os
import sys

WTS = [-4.336206515157934, -0.05034398272347058, 0.08387034445174618, 0.011293178084344772, 0.2514886079719944, 0.7267416045137968, -0.6166151626024952, 0.36542761839629023, 0.22406822860939735, -0.22500214660389492, 0.026032291434497912, -0.5833234267960153, 0.41578194375893857, -0.019289504968024174, 0.47317609534599203, -0.06747280723039757, -0.03935665215704016, 0.2070288197739333, 0.00953157847268464, -0.13068883859391753, 0.3177567006726792, 0.10212497847956842, 0.012235432963976398, -0.04849534730547752]
MU = [0.0, 0.8060290587825589, 0.6731755348414689, 0.6606889581983124, 0.6753594381916211, 0.0762578509363918, 0.0727607089366021, 0.5246721000601697, 0.6949354838709677, 0.5780501792114695, 0.8522580645161291, 2.349344061324821, 0.7833372953571796, 0.7998854226655293, 1.3663136165269176, 1.6414755283263585, 1.3537040574632535, 1.3693907308922975, 0.16516129032258065, -0.007072052164032833, 0.5031667683023184, 0.5041962544123283, 0.6216405860856693, 0.4339107478824912]
SD = [1.0, 0.13149902098839392, 0.2208732039983199, 0.2146057164524696, 0.22442979694556273, 0.43470294538842946, 0.715365394429272, 0.2984697492663668, 0.38740678536009854, 0.37716311669877906, 0.2876971381497694, 3.7008600391041133, 0.14139621083819176, 0.1786728103813988, 0.3795638863451307, 1.2433313778491417, 0.3236162352825347, 1.1922852176762275, 0.37132605416474734, 0.22241387677226185, 0.288081271266775, 0.28882515320472235, 0.7278615897197385, 0.42144981329111875]


def slope_fit(pts):
    pts = [(i, math.log(x)) for i, x in pts if x > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den > 0 else 0.0


def raw_feats(g):
    dv = g['daily_visits']
    v = g['visits']
    l1 = dv[-1]
    l3 = sum(dv[-3:]) / 3
    l7 = sum(dv[-7:]) / 7
    l14 = sum(dv) / len(dv)
    prev4 = sum(dv[-7:-3]) / 4 if len(dv) >= 7 else l3
    sl_all = slope_fit(list(enumerate(dv)))
    sl_tail = slope_fit(list(enumerate(dv))[-7:])
    nz = sum(1 for x in dv if x > 0)
    peak = max(dv)
    fav = g['favorites'] / v if v else 0.0

    def proj(cap, base):
        s = max(-0.05, min(cap, sl_tail))
        r = base
        tot = 0.0
        for t in range(30):
            if t > 0:
                r *= math.exp(s)
            tot += r
        return v + tot

    young = 1.0 if g['days_since_release'] <= 7 else 0.0
    return dict(v=v, l1=l1, l3=l3, l7=l7, l14=l14, sl_all=sl_all,
                sl_tail=sl_tail, nz=nz, peak=peak, fav=fav,
                sess=g['avg_session_min'], age=g['days_since_release'],
                proj15=proj(0.15, l3), proj25=proj(0.25, l3), young=young,
                need_days=(100000 - v) / max(1.0, l3),
                momentum=l1 / max(1.0, l7), accel=l3 / max(1.0, prev4))


def vectorize(rf, ctx):
    return [1.0, math.log1p(rf['v']) / 10, math.log1p(rf['l3']) / 7,
            math.log1p(rf['l7']) / 7, math.log1p(rf['l1']) / 7,
            rf['sl_all'] * 5, rf['sl_tail'] * 5, rf['fav'] * 10,
            rf['sess'] / 20, min(rf['age'], 60) / 60, rf['nz'] / 14,
            rf['peak'] / max(1.0, rf['l1']), math.log1p(rf['proj15']) / 12,
            math.log1p(rf['proj25']) / 12, ctx['drift'],
            rf['l3'] / max(1.0, rf['l14']), math.log1p(rf['need_days']) / 5,
            rf['momentum'], rf['young'], rf['sl_tail'] * rf['young'] * 5,
            ctx['pct_l3'], ctx['pct_slope'], math.log1p(rf['accel']) / 2,
            rf['fav'] * rf['sess'] / 2]


def predict(snap):
    games = snap['games']
    tot0 = sum(sum(g['daily_visits'][:2]) for g in games)
    tot1 = sum(sum(g['daily_visits'][-2:]) for g in games)
    drift = tot1 / max(1, tot0)
    elig = [g for g in games if g['visits'] < 25000]
    if not elig:
        return []
    rfs = [raw_feats(g) for g in elig]
    l3s = sorted(r['l3'] for r in rfs)
    sls = sorted(r['sl_tail'] for r in rfs)

    def pct(arr, x):
        return bisect.bisect(arr, x) / max(1, len(arr))

    ps = []
    for rf in rfs:
        ctx = dict(drift=drift, pct_l3=pct(l3s, rf['l3']),
                   pct_slope=pct(sls, rf['sl_tail']))
        x = vectorize(rf, ctx)
        s = sum(wi * (x[i] - MU[i]) / SD[i] for i, wi in enumerate(WTS))
        ps.append(1 / (1 + math.exp(-max(-30, min(30, s)))))
    est = sum(ps)
    maxproj = max(rf['proj25'] for rf in rfs)
    if drift < 1.07:
        return []
    if est < 0.9 and maxproj < 100000:
        return []
    n = max(4, min(10, round(est * 0.85), len(elig)))
    order = sorted(range(len(ps)), key=lambda i: -ps[i])
    return [elig[i]['id'] for i in order[:n]]


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else '/input'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else '/output'
    names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name)) as f:
            snap = json.load(f)
        ranked = predict(snap)
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w') as f:
            f.write(json.dumps({'ranked': ranked}) + '\n')


if __name__ == '__main__':
    main()
