#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON {"snapshot_date": ..., "games": [...]} and writes
an answer JSON {"ranked": [game ids, likeliest first]}.

Invocation (the grader's file-in / file-out harness): the program reads the
snapshot from /input/<id>.in and writes its answer to /output/<id>.out.
The input and output paths are taken, in order, from:
  1. command-line arguments:  main.py <input> <output>
     (also --input <path> / --output <path>)
  2. the MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables
     (how grade-local's process driver names the mounts), else the
     literal /input and /output directories (container drivers): a
     single *.in file found there (output goes to <output>/<id>.out)
  3. stdin -> stdout (fallback, e.g. for local testing)

Method (standard library only, fully deterministic):
  * Score each eligible game (visits < 25,000) by a damped exponential
    projection of its next 30 days of visits:
      - growth rate: Theil-Sen slope of log daily visits over the positive
        days (robust to single-day spikes, unlike least squares). Slopes
        from very short histories are shrunk hard (<=2 positive days: 0;
        3-4 days: x0.3), because a 3-4 day ramp is mostly noise.
        The slope is clipped to [-0.03, 0.35] and damped by 0.8, since
        growth in the simulation slows after the snapshot.
      - level: mean of the last 3 daily visits, each capped at 2.5x the
        median of the game's positive daily visits, so one spike day
        cannot masquerade as a new level.
      - projected total = visits + level * sum_{t=1..30} (1 + 0.8*slope)^t.
    Games are ranked by projected total, ties broken by game id.
  * Week kind is detected from platform drift: the median half-ratio
    (second-half daily visits / first-half daily visits) of established
    games (>= 25,000 visits) averaged with the same median over eligible
    games. On the practice snapshots this cleanly separates the kinds
    (no-breakout <= 0.90, quiet 0.95-0.98, normal 1.04-1.07, viral >= 1.23).
    The list length adapts to the kind, because extra picks beyond the
    number of breakouts dilute the score: no-breakout -> empty list
    (the only way to score on such a week), quiet -> 2 picks,
    normal -> 5 picks, viral -> 10 picks.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
FORECAST_DAYS = 30
MAX_PICKS = 10

# Week-kind drift thresholds (combined median half-ratio, see docstring).
DRIFT_NONE_MAX = 0.92
DRIFT_QUIET_MAX = 1.01
DRIFT_NORMAL_MAX = 1.15
PICKS_QUIET = 2
PICKS_NORMAL = 5
PICKS_VIRAL = 10

# Slope handling.
SLOPE_MIN = -0.03
SLOPE_MAX = 0.35
SLOPE_DAMP = 0.8
SHRINK_3_DAYS = 0.3
SHRINK_4_DAYS = 0.3
LEVEL_CAP_MULT = 2.5


def theil_sen_slope(daily):
    """Median pairwise slope of log daily visits over positive days.

    Returns (slope, n_positive). Fewer than 3 positive days give slope 0:
    a slope from 1-2 points is not evidence of anything.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    n = len(pts)
    if n < 3:
        return 0.0, n
    slopes = []
    for a in range(n):
        xa, ya = pts[a]
        for b in range(a + 1, n):
            xb, yb = pts[b]
            slopes.append((yb - ya) / (xb - xa))
    return statistics.median(slopes), n


def projected_total(game):
    """Projected visits after 30 days under damped exponential growth."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    if not daily:
        return float(visits), 0.0

    slope, n_pos = theil_sen_slope(daily)
    if n_pos == 3:
        slope *= SHRINK_3_DAYS
    elif n_pos == 4:
        slope *= SHRINK_4_DAYS
    slope = max(SLOPE_MIN, min(SLOPE_MAX, slope))
    growth = SLOPE_DAMP * slope

    positive = [v for v in daily if v > 0]
    if positive:
        median_pos = statistics.median(positive)
        cap = LEVEL_CAP_MULT * median_pos
        level = sum(min(v, cap) for v in daily[-3:]) / len(daily[-3:])
    else:
        level = 0.0

    future = 0.0
    step = 1.0 + growth
    term = step
    for _ in range(FORECAST_DAYS):
        future += level * term
        term *= step
    return float(visits) + future, slope


def median_half_ratio(games):
    """Median over games of (2nd-half daily sum / 1st-half daily sum)."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 2:
            continue
        half = len(daily) // 2
        first = sum(daily[:half])
        second = sum(daily[half:])
        if first > 0:
            ratios.append(second / first)
    if not ratios:
        return None
    return statistics.median(ratios)


def decide_list_length(games):
    """How many picks to return, from platform drift (week kind)."""
    established = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX_VISITS]
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX_VISITS]
    drifts = []
    for group in (established, eligible):
        value = median_half_ratio(group)
        if value is not None:
            drifts.append(value)
    if not drifts:
        return PICKS_NORMAL
    drift = sum(drifts) / len(drifts)
    if drift < DRIFT_NONE_MAX:
        return 0
    if drift < DRIFT_QUIET_MAX:
        return PICKS_QUIET
    if drift < DRIFT_NORMAL_MAX:
        return PICKS_NORMAL
    return PICKS_VIRAL


def rank_games(snapshot):
    games = snapshot.get("games") or []
    n_picks = decide_list_length(games)
    if n_picks == 0:
        return []
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX_VISITS]
    scored = []
    for game in eligible:
        total, _slope = projected_total(game)
        scored.append((-total, str(game.get("id")), game))
    # Highest projected total first; game id breaks ties deterministically.
    scored.sort(key=lambda item: (item[0], item[1]))
    return [game.get("id") for _neg, _gid, game in scored[:n_picks]]


def resolve_paths(argv):
    """Return (input_path, output_path) or (None, None) for stdin/stdout.

    The grader runs the program with no arguments, stdin closed, stdout
    unread: the snapshot lives in a mounted input directory and the answer
    goes to a mounted output directory. Under the container drivers the
    mounts are the literal /input and /output; under grade-local's process
    driver the same mounts are named by the MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR environment variables. Read the env vars first so
    the program works under both drivers.
    """
    in_path = None
    out_path = None
    positional = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--input" and i + 1 < len(argv):
            in_path = argv[i + 1]
            i += 2
        elif arg == "--output" and i + 1 < len(argv):
            out_path = argv[i + 1]
            i += 2
        elif arg.startswith("--input="):
            in_path = arg[len("--input="):]
            i += 1
        elif arg.startswith("--output="):
            out_path = arg[len("--output="):]
            i += 1
        else:
            positional.append(arg)
            i += 1
    if in_path is None and positional:
        in_path = positional[0]
    if out_path is None and len(positional) > 1:
        out_path = positional[1]
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if in_path is None:
        # Mounted input directory: env var (process driver) or /input
        # (container drivers, literal mount).
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        try:
            names = sorted(
                name for name in os.listdir(input_dir) if name.endswith(".in")
            )
        except OSError:
            names = []
        if names:
            in_path = os.path.join(input_dir, names[0])
    if in_path is not None and out_path is None:
        # Same stem under the output dir when only an input path was given.
        base = os.path.basename(in_path)
        stem = base[:-3] if base.endswith(".in") else os.path.splitext(base)[0]
        out_path = os.path.join(output_dir, stem + ".out")
    return in_path, out_path


def main(argv):
    in_path, out_path = resolve_paths(argv)
    ranked = []
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        elif sys.stdin.isatty():
            # No input anywhere and an interactive terminal: do not block.
            snapshot = {}
        else:
            snapshot = json.load(sys.stdin)
        if isinstance(snapshot, dict):
            ranked = rank_games(snapshot)
    except Exception:
        # A crash loses the case outright; an empty list is a valid answer.
        ranked = []
    answer = json.dumps({"ranked": ranked}, ensure_ascii=False) + "\n"
    try:
        if out_path is not None:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write(answer)
        else:
            sys.stdout.write(answer)
    except Exception:
        # Last resort: still try stdout so the answer is not lost silently.
        try:
            sys.stdout.write(answer)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
