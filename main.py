#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot from MAKEFUN_INPUT_DIR/<id>.in and writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out.

Method: a logistic model scores every eligible game (under 25,000 total
visits) on despiked log-growth, how its recent level compares with the
visits still needed for 100,000, favorites share, session length,
day-over-day rise consistency, age, and the platform-wide drift. The
list length is chosen to maximise the expected checker score under an
exact Poisson-binomial model of how many breakouts the week holds.
Flat or falling weeks get an empty list; viral weeks fill all 10 slots.

Pure Python 3 stdlib, deterministic, no network.
"""

import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots
# (ridge-regularised gradient descent, lambda = 2). Feature order:
#   1, g14, hinge(g14 - 0.10), log(need / (30 * L)), favorites share,
#   session / 20, nonzero-day share, log(age), platform drift, g7,
#   log(L + 1), rise consistency.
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

MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
EMPTY_WEEK_DRIFT = 1.08
VIRAL_DRIFT = 1.70


def despike(days):
    """Cap one-day spikes at 3x the median nonzero day."""
    nonzero = [v for v in days if v > 0]
    if not nonzero:
        return list(days)
    ordered = sorted(nonzero)
    median = ordered[len(ordered) // 2]
    cap = 3.0 * median
    if cap <= 0:
        return list(days)
    return [v if v <= cap else cap for v in days]


def log_slope(series):
    """Slope of log(daily visits) against day index, over nonzero days."""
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


def recent_level(despiked):
    """Mean of the last three nonzero despiked days (the game's level)."""
    nz = [v for v in despiked if v > 0]
    if not nz:
        return 0.0
    tail = nz[-3:]
    return sum(tail) / len(tail)


def rise_consistency(despiked):
    """Share of the last few day-over-day steps that went up."""
    n = len(despiked)
    k = min(6, n - 1)
    if k <= 0:
        return 0.0
    ups = 0
    for i in range(n - k, n):
        if despiked[i] > despiked[i - 1]:
            ups += 1
    return ups / k


def game_probability(game, drift):
    """Breakout probability for one eligible game."""
    days = game.get("daily_visits") or []
    n = len(days)
    ds = despike(days)
    level = recent_level(ds)
    visits = game.get("visits", 0)
    need = TARGET_VISITS - visits
    if level > 0:
        gap = math.log(need / max(30.0 * level, 1.0))
    else:
        gap = 9.0
    slope_all = log_slope(ds)
    slope_week = log_slope(ds[-7:])
    feats = [
        slope_all,
        max(0.0, slope_all - 0.10),
        gap,
        game.get("favorites", 0) / max(visits, 1),
        game.get("avg_session_min", 0.0) / 20.0,
        (sum(1 for v in days if v > 0) / n) if n else 0.0,
        math.log(max(1, game.get("days_since_release", 1))),
        drift,
        slope_week,
        math.log(level + 1.0),
        rise_consistency(ds),
    ]
    z = W[0]
    for j, x in enumerate(feats):
        z += W[j + 1] * (x - MU[j]) / SD[j]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Last-day over first-day total platform visits (all games)."""
    if not games:
        return 1.0
    n = len(games[0].get("daily_visits") or [])
    if n == 0:
        return 1.0
    totals = [0.0] * n
    for g in games:
        for i, v in enumerate(g.get("daily_visits") or []):
            if i < n:
                totals[i] += v
    return totals[-1] / max(totals[0], 1.0)


def poisson_binomial(probs, tmax):
    """Distribution of the total number of successes."""
    dp = [0.0] * (tmax + 1)
    dp[0] = 1.0
    for p in probs:
        ndp = [0.0] * (tmax + 1)
        for t in range(tmax + 1):
            ndp[t] = dp[t] * (1.0 - p)
            if t > 0:
                ndp[t] += dp[t - 1] * p
        dp = ndp
    return dp


def best_length(probs_sorted):
    """List length (0..10) maximising the expected checker score.

    Exact Poisson-binomial over all eligible games; for each candidate
    length the expected gain uses P(pick i is a breakout | T = t) from
    leave-one-out distributions, and the denominator is the ideal
    discounted gain for max(L, min(T, 10)).
    """
    n = len(probs_sorted)
    if n == 0:
        return 0
    tmax = min(50, n)
    dp = poisson_binomial(probs_sorted, tmax)
    disc = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    ideal = [0.0] * (MAX_PICKS + 1)
    for m in range(1, MAX_PICKS + 1):
        ideal[m] = ideal[m - 1] + disc[m - 1]
    # Leave-one-out distributions for the top 10 picks.
    cond = []
    for i in range(min(MAX_PICKS, n)):
        rest = probs_sorted[:i] + probs_sorted[i + 1:]
        cond.append(poisson_binomial(rest, tmax))
    best_l, best_e = 0, -1.0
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
                    gain += disc[i] * probs_sorted[i] * cond[i][t - 1] / pt
            exp_score += pt * gain / ideal[max(length, min(t, MAX_PICKS))]
        if exp_score > best_e + 1e-12:
            best_e, best_l = exp_score, length
    return min(best_l, n)


def validate_picks(ranked, games):
    """Drop anything that would fail the answer format: duplicates,
    ids not in the snapshot, ineligible games, or more than 10 picks."""
    eligible = {g.get("id") for g in games if g.get("visits", 0) < ELIGIBLE_VISITS}
    seen = set()
    clean = []
    for gid in ranked:
        if gid in eligible and gid not in seen:
            seen.add(gid)
            clean.append(gid)
        if len(clean) >= MAX_PICKS:
            break
    return clean


def rank_games(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        scored.append((game_probability(g, drift), g.get("id")))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    if drift < EMPTY_WEEK_DRIFT:
        return []
    if drift >= VIRAL_DRIFT:
        length = min(MAX_PICKS, len(scored))
    else:
        length = best_length([p for p, _ in scored])
    return validate_picks([gid for _, gid in scored[:length]], games)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    in_path = None
    case_id = "answer"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            case_id = name[:-3]
            break
    ranked = []
    if in_path is not None:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_games(snapshot)
        except Exception:
            ranked = []
    out_path = os.path.join(out_dir, case_id + ".out")
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
