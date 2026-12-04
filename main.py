"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot from the input directory (MAKEFUN_INPUT_DIR or /input,
a single <id>.in file) and writes {"ranked": [...]} to the output directory
(MAKEFUN_OUTPUT_DIR or /output) as <id>.out.

Method: every eligible game (visits < 25000) gets a breakout probability from
a logistic model fitted on the 12 public practice snapshots.  The model
combines a despiked log-growth slope, the level of recent daily visits
against the visits still needed to reach 100k, favorites share, session
length, age, and a platform-wide drift ratio that tells quiet, normal and
viral weeks apart.  The list length is then chosen to maximise the expected
checker score under the model's own probabilities (exact Poisson-binomial
calculation); a week whose platform drift is flat or falling gets an empty
list, and a viral week always fills all ten slots.  The program is fully
deterministic: the same snapshot always produces the same bytes.
"""

import json
import math
import os

# Logistic weights fitted on the 12 public practice snapshots (see README).
# Feature order: g14, max(0, g14 - 0.10), log(need / (30 * level)),
# favorites share, avg session / 20, nonzero days / 14, log(age),
# platform ratio, g7, log(level + 1), recent-rise consistency.
W = [
    -5.872498390094889,
    0.7334577736689079,
    0.05943599413310569,
    -0.8514018381800383,
    0.402558672213331,
    0.323437989919301,
    0.16957692943769564,
    -0.5225241293850711,
    0.6535127869477454,
    -0.17369620725655277,
    1.0087516135461145,
    0.3801213061399248,
]
MU = [
    0.009766146469328461,
    0.006911760835815922,
    3.403902620986185,
    0.052467210006016916,
    0.6949354838709673,
    0.8522580645161282,
    3.5727746340272803,
    1.4332986237061582,
    0.009107564646193656,
    4.672230464176752,
    0.43261648745519776,
]
SD = [
    0.07899764605946832,
    0.02581871994934074,
    1.5582355245893111,
    0.029846974926636672,
    0.3874067853600984,
    0.2876971381497669,
    1.5817431155028097,
    0.4603449747275057,
    0.10060238673717958,
    1.4851211680807195,
    0.18658590768544867,
]

EMPTY_RATIO = 1.08
VIRAL_RATIO = 1.70
MAX_PICKS = 10


def despike(daily):
    """Cap each day at 3x the median nonzero day, so one spike day cannot
    masquerade as sustained growth."""
    nonzero = sorted(v for v in daily if v > 0)
    if not nonzero:
        return list(daily)
    median = nonzero[len(nonzero) // 2]
    cap = 3.0 * median
    return [v if v <= cap else cap for v in daily]


def log_slope(series):
    """Least-squares slope of log daily visits over the given days."""
    xs = []
    ys = []
    for i, v in enumerate(series):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def consistency(daily):
    """Share of the last few day-to-day steps that rose: steady growers
    climb most days, spiky or noisy games do not."""
    n = len(daily)
    k = min(6, n - 1)
    if k <= 0:
        return 0.0
    rises = 0
    for i in range(n - k, n):
        if daily[i] > daily[i - 1]:
            rises += 1
    return rises / k


def breakout_prob(game, platform_ratio):
    """Probability this eligible game passes 100k visits in the next 30 days."""
    daily = game["daily_visits"]
    clean = despike(daily)
    nonzero = [v for v in clean if v > 0]
    if nonzero:
        level = sum(nonzero[-3:]) / min(3, len(nonzero))
    else:
        level = 0.0
    nz = sum(1 for v in daily if v > 0)
    visits = game["visits"]
    need = 100000 - visits
    if level > 0:
        log_thr = math.log(need / (30.0 * level))
    else:
        log_thr = 9.0
    g14 = log_slope(clean)
    g7 = log_slope(clean[-7:])
    age = game["days_since_release"]
    if age < 1:
        age = 1
    feats = [
        g14,
        g14 - 0.10 if g14 > 0.10 else 0.0,
        log_thr,
        game["favorites"] / visits if visits > 0 else 0.0,
        game["avg_session_min"] / 20.0,
        nz / 14.0,
        math.log(age),
        platform_ratio,
        g7,
        math.log(level + 1.0),
        consistency(clean),
    ]
    z = W[0]
    for wi, xi, mi, si in zip(W[1:], feats, MU, SD):
        z += wi * (xi - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def poisson_binomial(probs, tmax):
    """dp[t] = P(exactly t of the given independent events happen)."""
    dp = [0.0] * (tmax + 1)
    dp[0] = 1.0
    for p in probs:
        ndp = [0.0] * (tmax + 1)
        q = 1.0 - p
        for t in range(tmax + 1):
            v = dp[t] * q
            if t > 0:
                v += dp[t - 1] * p
            ndp[t] = v
        dp = ndp
    return dp


def best_length(probs):
    """List length (0..10) maximising the expected checker score, where the
    picks are the highest-probability games in order."""
    n = len(probs)
    if n == 0:
        return 0
    tmax = min(50, n)
    dp = poisson_binomial(probs, tmax)
    w = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    ideal = [0.0] * (MAX_PICKS + 1)
    for k in range(1, MAX_PICKS + 1):
        ideal[k] = ideal[k - 1] + w[k - 1]
    # For each of the top picks, the breakout distribution without it.
    excl = []
    for i in range(min(MAX_PICKS, n)):
        rest = probs[:i] + probs[i + 1:]
        excl.append(poisson_binomial(rest, tmax))
    best_l = 0
    best_e = -1.0
    for length in range(0, MAX_PICKS + 1):
        exp_score = 0.0
        for t in range(tmax + 1):
            pt = dp[t]
            if pt <= 0.0:
                continue
            if length == 0:
                if t == 0:
                    exp_score += pt
                continue
            gain = 0.0
            for i in range(length):
                if t >= 1:
                    pcond = probs[i] * excl[i][t - 1] / pt
                    gain += w[i] * pcond
            den = ideal[length if length > min(t, MAX_PICKS) else min(t, MAX_PICKS)]
            exp_score += pt * gain / den
        if exp_score > best_e + 1e-12:
            best_e = exp_score
            best_l = length
    return best_l


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        return 0
    if not names:
        return 0
    name = names[0]
    with open(os.path.join(in_dir, name), encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    games = snap.get("games", []) if isinstance(snap, dict) else []
    if not games:
        picks = []
    else:
        # Platform drift: total daily visits on the last day vs the first.
        ndays = max(len(g.get("daily_visits", [])) for g in games)
        totals = [0] * ndays
        for g in games:
            for i, v in enumerate(g.get("daily_visits", [])):
                totals[i] += v
        if totals and totals[0] > 0:
            platform_ratio = totals[-1] / totals[0]
        else:
            platform_ratio = 1.0
        scored = []
        for g in games:
            try:
                if g["visits"] >= 25000:
                    continue
                p = breakout_prob(g, platform_ratio)
            except (KeyError, TypeError, ValueError):
                continue
            scored.append((p, str(g["id"])))
        scored.sort(key=lambda t: (-t[0], t[1]))
        if platform_ratio < EMPTY_RATIO:
            picks = []
        elif platform_ratio >= VIRAL_RATIO:
            picks = [gid for _, gid in scored[:MAX_PICKS]]
        else:
            length = best_length([p for p, _ in scored])
            picks = [gid for _, gid in scored[:length]]
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
