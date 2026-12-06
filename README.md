# Undervisited Radar: Rank the Next Roblox Breakout

A Python 3.13 program (standard library only) that reads one snapshot of
Roblox game records and ranks the games under 25,000 total visits most
likely to pass 100,000 visits within the following 30 days.

## Run

```sh
python3 main.py <input> <output>
```

The grader runs it file-in / file-out: it reads the snapshot from
`/input/<id>.in` and the program writes its answer to `/output/<id>.out`.
When run with no arguments it picks up the single `*.in` file in `/input`
and writes the matching `.out` file in `/output`; with no input file at
all it reads the snapshot from stdin and writes the answer to stdout.
The answer is JSON: `{"ranked": ["g123", ...]}` — at most 10 eligible
game ids, likeliest first, or an empty list.

## Method

Each eligible game is scored by a damped exponential projection of its
next 30 days of visits:

- **Growth rate:** Theil–Sen slope of log daily visits over the positive
  days (robust to single-day spikes, unlike least squares). Slopes from
  very short histories are shrunk hard (2 or fewer positive days: 0;
  3 days: ×0.3; 4 days: ×0.5), clipped to [−0.03, 0.35], and damped
  by 0.8, since growth slows after the snapshot.
- **Level:** mean of the last 3 daily visits, each capped at 2.5× the
  median of the game's positive daily visits, so one spike day cannot
  masquerade as a new level.
- **Projection:** `visits + level * Σ (1 + 0.8·slope)^t` for t = 1..30.
  Games rank by projected total; ties break by game id.

The week kind is detected from platform drift — the median half-ratio
(second-half / first-half daily visits) of established games (≥25,000
visits) averaged with the same median over eligible games — and the list
length adapts to it, because extra picks beyond the number of breakouts
dilute the score: drift below 0.92 (a no-breakout week) returns an empty
list, below 1.01 returns 2 picks, below 1.15 returns 5 picks, otherwise
10 picks.

The program is fully deterministic (no randomness, no clock, no network)
and runs in well under the 2-second cap per case.

## Development results

Graded on the 12 practice snapshots plus the tiny example with the
published scoring formula (pass bar 0.4, 1.0 for the tiny example):
**13 of 13 pass** — the tiny example scores 1.0, the 3 no-breakout
weeks score 1.0 each (empty lists), and all 9 breakout weeks pass.
Mean score across the 12 practice snapshots is 0.685; the lowest
breakout-week score is 0.43 (a normal week) and the lowest quiet-week
score is 0.61.

## Files

- `main.py` — the whole program (entry point)
- `LICENSE` — MIT
