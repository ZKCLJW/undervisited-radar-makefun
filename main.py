#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible games most likely to pass 100k visits
in the 30 days after a snapshot.

Method (fitted offline on the 12 public practice snapshots, leave-one-case-out
10/12 passes at the 0.4 bar): for each eligible game, predict log future
30-day visits with a linear model over robust trend/level/quality features
(Theil-Sen slope on spike-cleaned daily visits, shrunk by history length;
median level; favorites ratio; session length; new-launch flags), turn the
prediction into a breakout probability against the visits still needed to
reach 100k, and list the top games by that probability. The list length is
chosen to maximise the expected nDCG score under a breakout-count prior
taken from the platform drift (median second-half/first-half daily-visits
ratio of established games): quiet weeks expect ~2.5 breakouts, normal
~5.5, viral ~14. When the drift is below 0.89 the week is a no-breakout
week and the answer is the empty list.

Pure standard library, deterministic, no network.
"""

import json
import math
import os
import sys

# Linear model for log(future 30-day visits), fitted by least squares on the
# 12 public practice snapshots. Feature order matches FEATURES below.
INTERCEPT = 2.088788
COEF = {
    "loglevel": 0.072239,
    "slope": 7.641623,
    "slope2": 19.873922,
    "slope_pos": -5.457284,
    "step": -0.688244,
    "decay": 0.235744,
    "spike_recent": 0.501282,
    "logvis": -0.017791,
    "logage": -0.048193,
    "age1": 0.486315,
    "age2": -0.071781,
    "fav": 1.429461,
    "sess": 0.009528,
    "drift": 0.715016,
    "slope_fav": 46.468615,
    "flat_fav": 0.335844,
    "flat_sess": -0.002844,
    "last3": 0.936685,
    "nact": 0.034952,
    "recent_slope": 2.445487,
    "cons": 0.210295,
    "launch": -0.072711,
    "level_rel": -0.018010,
}
SIGMA = 0.9            # spread of log future visits around the prediction
GATE_DRIFT = 0.89      # below this drift: no-breakout week -> empty list
TARGET = 100000
ELIGIBLE_MAX = 25000
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def clean_days(act):
    """Drop one-day spike days (a day >4x the median of the other days)."""
    if len(act) < 4:
        return list(act)
    out = []
    for i, v in enumerate(act):
        rest = act[:i] + act[i + 1:]
        mrest = median(rest)
        if v > 4.0 * max(mrest, 1.0) and v > 200:
            continue
        out.append(v)
    return out if out else list(act)


def theil_sen(xs):
    """Median pairwise slope of log(x+1) against the day index."""
    n = len(xs)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in xs]
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    return median(slopes)


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(g, drift, med_loglevel):
    """Feature dict for one game, in the model's terms."""
    dv = g["daily_visits"]
    age = g["days_since_release"]
    act = dv[-min(age, len(dv)):] if age < len(dv) else list(dv)
    cl = clean_days(act)
    n = len(cl)
    level = median(cl[-5:])
    loglevel = math.log(max(level, 1.0))
    slope_raw = theil_sen(cl)
    slope = clip(slope_raw * (n / (n + 4.0)), -0.10, 0.25)
    last3 = median(cl[-3:]) if len(cl) >= 3 else level
    prev = median(cl[-7:-3]) if len(cl) >= 7 else median(cl[:max(1, len(cl) - 3)])
    step = math.log((last3 + 1.0) / (prev + 1.0))
    mx = max(act) if act else 0
    decay = median(act[-3:]) / mx if mx > 0 else 1.0
    imax = act.index(mx) if act else 0
    spike_recent = 1.0 if (imax >= len(act) - 3 and mx > 3.0 * max(median(act), 1.0)) else 0.0
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    rs_n = min(n, 7)
    recent = theil_sen(cl[-7:]) if n >= 4 else 0.0
    recent_slope = clip(recent * (rs_n / (rs_n + 4.0)), -0.10, 0.25)
    inc = 0
    tot = 0
    for a, b in zip(cl, cl[1:]):
        tot += 1
        if b > a:
            inc += 1
    cons = inc / tot if tot else 0.5
    launch = math.log(max(act[0], 1) / max(level, 1.0)) if act else 0.0
    flat = 1.0 if abs(slope) < 0.03 else 0.0
    return {
        "loglevel": loglevel,
        "slope": slope,
        "slope2": slope * slope,
        "slope_pos": max(slope, 0.0),
        "step": step,
        "decay": decay,
        "spike_recent": spike_recent,
        "logvis": math.log(max(g["visits"], 1)),
        "logage": math.log(age),
        "age1": 1.0 if age == 1 else 0.0,
        "age2": 1.0 if age == 2 else 0.0,
        "fav": fav,
        "sess": sess,
        "drift": drift,
        "slope_fav": slope * fav,
        "flat_fav": flat * fav,
        "flat_sess": flat * (sess / 10.0),
        "last3": math.log(max(last3, 1.0)),
        "nact": float(n),
        "recent_slope": recent_slope,
        "cons": cons,
        "launch": launch,
        "level_rel": loglevel - med_loglevel,
    }


def platform_drift(games):
    """Median second-half / first-half daily-visits ratio of established games."""
    ratios = []
    for g in games:
        if g["visits"] < ELIGIBLE_MAX:
            continue
        dv = g["daily_visits"]
        h = len(dv) // 2
        if h == 0:
            continue
        a = sum(dv[:h])
        b = sum(dv[h:])
        if a > 0:
            ratios.append(b / a)
    if len(ratios) < 10:
        return 1.0
    return median(ratios)


def breakout_prior(drift):
    """Expected number of breakouts for the week kind the drift implies."""
    if drift < 0.985:
        return 2.5
    if drift < 1.11:
        return 5.5
    return 14.0


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def choose_k(probs, t_est):
    """List length maximising the expected nDCG score."""
    best_s = 0.0
    best_k = 0
    den_t = sum(W[:max(1, min(round(t_est), 10))])
    for k in range(0, 11):
        num = sum(probs[i] * W[i] for i in range(min(k, len(probs))))
        den = sum(W[:max(k, min(max(1, round(t_est)), 10))]) if k > 0 else den_t
        s = num / den if den else 0.0
        if s > best_s:
            best_s = s
            best_k = k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not eligible:
        return []
    drift = platform_drift(games)
    if drift < GATE_DRIFT:
        return []
    # snapshot median log level (for the level_rel feature)
    levels = []
    for g in eligible:
        dv = g["daily_visits"]
        age = g["days_since_release"]
        act = dv[-min(age, len(dv)):] if age < len(dv) else list(dv)
        cl = clean_days(act)
        levels.append(math.log(max(median(cl[-5:]), 1.0)))
    med_loglevel = median(levels)
    scored = []
    for g in eligible:
        f = game_features(g, drift, med_loglevel)
        logpred = INTERCEPT + sum(COEF[k] * v for k, v in f.items())
        gap = TARGET - g["visits"]
        p = phi((logpred - math.log(max(gap, 1))) / SIGMA)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = choose_k(probs, breakout_prior(drift))
    return [gid for _, gid in scored[:k]]


def find_input(input_dir):
    ins = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
    if not ins:
        raise FileNotFoundError("no .in file in %s" % input_dir)
    return os.path.join(input_dir, ins[0])


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        if os.path.isdir(in_path):
            in_path = find_input(in_path)
        out_path = argv[2] if len(argv) >= 3 else None
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        in_path = find_input(in_dir)
        out_path = None
    if out_path is None:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
    else:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
    except Exception:
        picks = []
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
