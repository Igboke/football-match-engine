# match-engine

A football match prediction system built as an AI-engineering project: a
resumable data pipeline, an Elo rating engine written from scratch, a calibrated
logistic regression model validated walk-forward by season, an LLM research
layer that turns team news into a small structured signal, a prediction
pipeline with confidence tiers, and an honest backtest against historical
bookmaker odds.

> **Status: Phase 3 — logistic regression & calibration complete.** Resumable
> ingestion of 50 league-seasons (17,937 matches), a from-scratch Elo engine
> (`match-engine ratings`, 35,874 chronological snapshots with the exact config
> audited), and walk-forward calibrated training (`match-engine train`,
> `match-engine evaluate`, 9 folds / 16,111 out-of-sample matches) are live.
> Remaining commands exist as stubs until their phase lands.

## What it will do

1. **Ingest** historical results and bookmaker odds from
   [football-data.co.uk](https://www.football-data.co.uk/data.php) into a local
   SQLite database, resumably and idempotently.
2. **Rate** every team with an Elo system computed strictly in chronological
   order, storing pre-match snapshots.
3. **Train** a multinomial logistic regression on leak-free pre-match features
   (Elo gap, home advantage, recent scoring and shots-on-target form, rest
   days), validated walk-forward by season, with calibration measured and
   plotted.
4. **Score context** from recent team news with an LLM that must return a
   schema-validated JSON signal (−3…+3 per side), cached and failure-tolerant.
5. **Predict** upcoming fixtures: calibrated probabilities, a bounded context
   adjustment, a ranked list with HIGH / MEDIUM / LOW confidence tiers.
6. **Backtest** out of sample: reliability, Brier score, log loss, and a
   fixed-stake simulation per league, net of the bookmaker's margin.

## Architecture at a glance

```
cli.py  →  composition.py (the only place concrete adapters are chosen)
                │
                ├── application/   use cases + port interfaces
                │        │
                │        └── domain/    pure Elo, features, calibration, value math
                └── adapters/      SQLite, football-data, LLM, RSS, model store
```

Dependencies point inward only: the domain layer contains pure rules and no
I/O; application use cases depend on interfaces, not implementations; adapters
translate the outside world; `composition.py` wires everything together. Tests
never touch the network.

Running `match-engine ingest` writes raw CSVs under `data/raw/` and a SQLite
database at `data/match_engine.db`. It fetches only what is missing, retries
transient network errors with backoff, caches completed downloads atomically,
and upserts matches with deterministic IDs, so re-running is cheap and safe.

Running `match-engine ratings` replays every stored match in chronological
order (ordered by date, league, match ID) and stores pre- and post-match Elo
snapshots per team plus an audit row with the exact configuration. Defaults:
K=20, 60-point home advantage, 25% seasonal regression toward 1500, and a
goal-margin multiplier; override them with `--k-factor`, `--home-advantage`,
`--season-regression`, and `--mov`/`--no-mov`. Ratings are computed separately
per league so leagues never influence each other.

Running `match-engine train` builds pre-match features strictly from matches
with earlier dates, runs a 9-fold season walk-forward experiment (the first
season is warm-up; each fold trains on all earlier seasons and tests the next),
compares multinomial vs one-vs-rest logistic regression and raw vs sigmoid vs
isotonic calibration on held-out folds, and tests candidate feature groups with
a fixed rule: keep only if pooled log loss improves and more than half of folds
improve. The selected model is refit on all matches and written atomically to
`artifacts/<run_id>/model.joblib` with audit `metadata.json`; reliability table
and diagram go to `reports/reliability.csv` and `reports/reliability.png`.
`match-engine evaluate` loads the latest artifact, verifies it, and prints the
saved out-of-sample report.

### Current model results (Phase 3, walk-forward, 16,111 held-out matches)

| Metric | Selected model (multinomial + sigmoid) | Frequency baseline | Elo-only baseline |
|---|---:|---:|---:|
| Log loss | **0.98940** | 1.07397 | 0.99274 |
| Brier score | **0.58914** | 0.65001 | 0.59135 |
| Accuracy | **52.71%** | 43.52% | 52.32% |

9 folds (2017/18–2025/26), expected calibration error 0.01438 (10 bins).
Feature experiments kept rest days and last-5 shots-on-target form and dropped
recent goals form (it improved pooled log loss slightly but only 4/9 folds).
Metrics are pre-margin probability quality only — no betting edge is claimed
until the Phase 6 backtest.

## Usage

```bash
uv sync                         # create the environment from the lockfile
cp .env.example .env            # optional: add an LLM key (works without one)

uv run match-engine ingest      # ✅ Phase 1: download + load match data
uv run match-engine db-info     # ✅ Phase 1-2: DB counts, ingest log, latest Elo run
uv run match-engine ratings     # ✅ Phase 2: build chronological Elo snapshots
uv run match-engine train       # ✅ Phase 3: walk-forward training + calibration (~24s)
uv run match-engine evaluate    # ✅ Phase 3: verify + show latest model report
uv run match-engine backtest    # ⏳ Phase 6: out-of-sample report per league (stub)
uv run match-engine predict --fixtures fixtures.csv   # ⏳ Phase 5: ranked sheet (stub)

uv run pytest                   # offline test suite
make check                      # lint + typecheck + tests
```

## Project layout

```
config/               league/season definitions and source settings
src/match_engine/
  domain/             pure business rules (no I/O)
  application/        use cases and port protocols
  adapters/           external implementations (data, DB, LLM, models)
  config/             typed settings
  composition.py      composition root
  cli.py              command-line entry point
tests/                unit, integration, and fixture-based tests
data/ · artifacts/ · reports/   generated and ignored
```

## Development

```bash
make sync      # install dependencies from uv.lock
make hooks     # enable pre-commit hooks (ruff, mypy)
make check     # lint, typecheck, test
```

Code quality gates: `ruff` (lint + format), `mypy` (typed domain and
application layers), `pytest`, and an architecture test that fails if the
domain or application layers import anything they shouldn't.

## Roadmap

- [x] Phase 0 — foundations and skeleton
- [x] Phase 1 — data pipeline
- [x] Phase 2 — Elo ratings
- [x] Phase 3 — logistic regression and calibration
- [ ] Phase 4 — LLM research layer
- [ ] Phase 5 — prediction pipeline
- [ ] Phase 6 — backtest and evaluation
- [ ] Phase 7 — `TRADEOFFS.md` and write-up

The analysis of whether the system has an edge after bookmaker margin, and how
we know, will live in [`TRADEOFFS.md`](TRADEOFFS.md) (added in Phase 7).
