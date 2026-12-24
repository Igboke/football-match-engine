# match-engine

A football match prediction system built as an end-to-end AI-engineering
project: resumable data ingestion, a from-scratch Elo rating engine, a
walk-forward calibrated logistic regression model, a swappable LLM research
layer for team news, a ranked prediction pipeline with fixed confidence tiers,
and an honest out-of-sample backtest against historical bookmaker odds.

The central question is fixed in [`TRADEOFFS.md`](TRADEOFFS.md): **does the
system have a genuine edge after the bookmaker's margin, and how do we know?**
The answer from the 2026-12-24 snapshot is **no** — the model is reasonably
calibrated and beats naive baselines on probability quality, but fixed-stake
betting loses after offered odds under both policies and in every league. The
reasoning, tables, and limitations are in `TRADEOFFS.md`; the technical design
is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

> All six components are implemented and live-verified: ingestion of 50
> league-seasons (17,937 matches), 35,874 chronological Elo snapshots,
> 9-fold calibrated walk-forward training over 16,111 out-of-sample matches,
> cached schema-validated LLM context (schema v4), ranked prediction sheets,
> and a full backtest with markdown/CSV/PNG reports. 382 offline tests pass via
> `make check`.

## What it does

1. **Ingest** historical results and B365 odds from
   [football-data.co.uk](https://www.football-data.co.uk/data.php) into a local
   SQLite database, resumably and idempotently.
2. **Rate** teams with Elo computed strictly chronologically (K=20, 60-point
   home advantage, 25% seasonal regression, goal-margin multiplier), storing
   pre- and post-match snapshots per team.
3. **Train** a multinomial logistic regression on leak-free pre-match features
   (Elo gap, home advantage, rest days, last-5 shots-on-target form), validated
   walk-forward by season with calibration selected only on held-out folds.
4. **Score context** from recent team news through a swappable LLM adapter that
   must return schema-validated JSON (−3…+3 per side), cached by fixture + news
   content and failure-tolerant; a bounded log-odds shift nudges home/away
   probabilities without overriding the model.
5. **Predict** upcoming fixtures into a ranked decision-support sheet with fixed
   HIGH / MEDIUM / LOW confidence tiers, context provenance, "what would change
   this" notes, and append-only audit rows. No bets are placed automatically.
6. **Backtest** out of sample against historical B365 odds: calibration/Brier/
   log loss, fixed-stake all-predictions and value-bet policies, offered vs
   fair-odds EV/ROI, margin sensitivity, drawdown, losing runs, and
   per-league/season/tier breakdowns.

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync                                      # create env from uv.lock
cp .env.example .env                         # optional: add an LLM key later

uv run match-engine ingest                   # download + load 50 league-seasons (~2m35s)
uv run match-engine db-info                  # counts, missing odds, latest Elo run
uv run match-engine ratings                  # chronological Elo snapshots (~1.6s)
uv run match-engine train                    # walk-forward train/calibrate/save (~24s)
uv run match-engine evaluate                 # print latest saved out-of-sample metrics
uv run match-engine backtest                 # full reports in reports/ (~12s)
```

`match-engine backtest` writes `reports/backtest_summary.md`, 12 CSV tables,
and 3 PNG charts (reliability, ROI by league with bet counts, cumulative P&L).
Useful filters:

```bash
uv run match-engine backtest --policy value
uv run match-engine backtest --policy all
uv run match-engine backtest --leagues E0 --seasons 2024/25 --policy both
```

### Predict upcoming fixtures

Create a fixture list (`fixtures.csv` or `.json`) with canonical fields
`date,league,home_team,away_team` (extra columns are ignored):

```csv
date,league,home_team,away_team
2026-12-26,E0,Arsenal,Chelsea
2026-12-27,E0,Liverpool,Everton
```

Then:

```bash
uv run match-engine predict --fixtures fixtures.csv
uv run match-engine predict --fixtures fixtures.csv --missing-elo skip
```

The command prints a ranked sheet with base and final H/D/A probabilities,
confidence tier, context scores/source/model/cache status, reasoning, and a
"what would change this" note; it appends rows to the SQLite `predictions` table
and writes `reports/predictions.json` and `reports/predictions.csv`. Missing
Elo defaults to visibly provisional (1500 + reason); `--missing-elo skip` omits
those fixtures without model/news/LLM calls.

### Context signal (LLM layer)

```bash
uv run match-engine context --fixture '2026-12-26|E0|Arsenal|Chelsea'
MATCH_ENGINE_LLM_PROVIDER=none uv run match-engine context --fixture '2026-12-26|E0|Arsenal|Chelsea'
```

Without a key (or with `MATCH_ENGINE_LLM_PROVIDER=none`) the null scorer returns
a neutral `(0,0)` signal and everything still works. Gemini is the default
provider; swapping vendors means adding one `LlmClient` adapter file plus a
branch in `composition.build_context_scorer` — prompt, schema, retry once,
fallback, cache, and bounded adjustment stay shared. Invalid output or provider
failures degrade to neutral with a logged warning and are never cached.

## Results snapshot (2026-12-24)

**Model (Phase 3, 9 folds, 16,111 held-out matches):**

| Metric | Selected model (multinomial + sigmoid) | Frequency baseline | Elo-only baseline |
|---|---:|---:|---:|
| Log loss | **0.98940** | 1.07397 | 0.99274 |
| Brier score | **0.58914** | 0.65001 | 0.59135 |
| Accuracy | **52.71%** | 43.52% | 52.32% |

Expected calibration error 0.01438 (10 bins). Features kept: Elo gap, home
advantage, rest days, four shots-on-target form features. Recent goals form
was tested and dropped (improved only 4/9 folds); isotonic calibration overfit
on held-out log loss.

**Backtest (Phase 6, reproduced Phase 3 metrics exactly, 5 missing odds,
average B365 margin 5.31%):**

| Policy | Bets | Hit rate | Avg odds | ROI (offered) | Fair-odds ROI | Max DD | Longest losing run |
|---|---:|---:|---:|---:|---:|---:|---:|
| All predictions (argmax) | 16,106 | 52.72% | 1.9633 | **−4.16%** | +0.94% | 675.76 | 13 |
| Value θ = 0.05 | 10,142 | 31.27% | 3.8341 | **−10.19%** | −5.49% | 1,055.93 | 27 |

Every league has negative offered-odds ROI under both policies; threshold
sensitivity θ = 0/0.02/0.05/0.10 gives ROI −9.22/−9.56/−10.19/−10.51%, and
hypothetical margin 0%→15% gives −4.07%→−17.22%. **No genuine edge after
bookmaker margin.** See [`TRADEOFFS.md`](TRADEOFFS.md) for all seven questions
and full per-league/season/tier evidence.

## Configuration

Environment variables use the `MATCH_ENGINE_` prefix and can live in a
gitignored `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `MATCH_ENGINE_DATA_DIR` | `data` | raw cache + SQLite DB directory |
| `MATCH_ENGINE_ARTIFACTS_DIR` | `artifacts` | model runs (`<run_id>/model.joblib` + `metadata.json`) |
| `MATCH_ENGINE_REPORTS_DIR` | `reports` | prediction/backtest/reliability reports |
| `MATCH_ENGINE_CONFIG_DIR` | `config` | directory containing `leagues.yaml` |
| `MATCH_ENGINE_LOG_LEVEL` | `INFO` | log level |
| `MATCH_ENGINE_LOG_JSON` | `false` | one JSON log object per line |
| `MATCH_ENGINE_LLM_PROVIDER` | `gemini` | `gemini`, `none`/`null` |
| `MATCH_ENGINE_LLM_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `MATCH_ENGINE_GEMINI_API_KEY` | unset | optional API key; key is never logged or put in URLs |

League/season definitions, source URL pattern, timeouts/retries, and odds
column names (`B365` primary, `Avg` reference) live in
[`config/leagues.yaml`](config/leagues.yaml). Key methodological settings are
fixed in code/decisions rather than CLI knobs: confidence tiers (HIGH ≥ 0.60,
MEDIUM ≥ 0.45, LOW below), Elo defaults, value threshold θ = 0.05, and
walk-forward season folds. `train --seed N` and `ratings --k-factor ...` allow
explicit overrides.

No `.env`, API key, dataset, model artifact, report, or internal development
notes are committed. Generated data/artifacts/reports are gitignored.

## Project layout

```
config/                     league/season definitions and source settings
docs/ARCHITECTURE.md        public technical overview
docs/decisions/README.md    concise decision log (fixed-before-results choices)
TRADEOFFS.md                data limitations, features, backtest, calibration,
                            LLM contribution, edge verdict, what's next
src/match_engine/
  domain/                   pure rules and math (no I/O)
  application/              use cases, ports, DTOs, errors
  adapters/                 SQLite, football-data, RSS/LLM, models, reporting
  config/                   typed settings and YAML loader
  composition.py            composition root (the only adapter wiring)
  cli.py                    Typer command-line entry point
tests/                      offline unit, integration, and fixture tests
data/ · artifacts/ · reports/   generated and gitignored
```

Design summary: layers depend inward only (enforced by
`tests/unit/test_architecture.py`); concrete adapters are chosen in one
composition root; domain/application code is typed and tested without network
or third-party imports. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for
ports, storage schema, component flows, backtest methodology, and provenance.

## Testing and quality gates

```bash
uv run pytest        # all 382 tests, offline (no network needed)
make check           # ruff check + ruff format --check + mypy src + pytest
make sync            # install/update environment from uv.lock
make hooks           # enable pre-commit hooks
```

Coverage includes leakage/future-match invariants, season fold disjointness,
Elo math from scratch, schema migrations and transactional repositories,
calibrated trainer/replay, LLM schema/retry/fallback/cache and recorded edge
cases, prediction invariants/ranking/persistence, backtest fold reconstruction
and reproduction guard, value math/sensitivity, report writer determinism, CLI
end-to-end on isolated temp data, and the layered-architecture import guard.

## Roadmap

- [x] Phase 0 — foundations and skeleton
- [x] Phase 1 — data pipeline
- [x] Phase 2 — Elo ratings
- [x] Phase 3 — logistic regression and calibration
- [x] Phase 4 — LLM research layer
- [x] Phase 5 — prediction pipeline
- [x] Phase 6 — backtest and evaluation
- [x] Phase 7 — `TRADEOFFS.md`, architecture overview, and final write-up
- [ ] Phase 8 (proposed) — settle stored predictions against results and
  measure base-vs-context delta; see
  [`docs/designs/prediction-settlement.md`](docs/designs/prediction-settlement.md)
