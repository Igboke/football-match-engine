# Architecture — match-engine

This is the public technical overview of the system: how the pieces fit
together, how data flows through each command, and why the boundaries are drawn
where they are. For the results and trade-offs, see
[`../TRADEOFFS.md`](../TRADEOFFS.md); for quickstart commands, see
[`../README.md`](../README.md). A concise summary of fixed-before-results
choices is in [`decisions/README.md`](decisions/README.md).

## 1. What the system does

`match-engine` is a batch CLI for football match prediction and honest
evaluation:

1. **Ingest** historical results and bookmaker odds from football-data.co.uk
   into a resumable local cache + SQLite database.
2. **Rate** teams with an Elo system implemented from scratch, storing
   chronological pre/post-match snapshots.
3. **Train** a calibrated three-way logistic regression using leak-free
   features and season walk-forward validation.
4. **Research context** for upcoming fixtures with recent RSS team news and a
   swappable structured-output LLM adapter, cached and failure-tolerant.
5. **Predict** upcoming fixtures into a ranked decision-support sheet with
   fixed confidence tiers and append-only audit rows.
6. **Backtest** out of sample against historical bookmaker odds, reporting
   probability metrics, offered vs fair-odds returns, margin drag, drawdown,
   and per-league/per-season/per-tier breakdowns.

It is not a betting bot, a web service, or a promise of profit. It is a
reproducible evaluation pipeline whose central question is whether the model
has a genuine edge after the bookmaker's margin.

## 2. Layered design

Dependencies point inward; concrete I/O is chosen in one composition root.

```
        cli.py  — parse arguments, invoke one use case, render output
                             │
                  composition.py  — reads settings/config, builds adapters,
                             │      injects ports into use cases
             ┌───────────────┴────────────────┐
             ▼                                ▼
   application/                       adapters/
   use cases + ports                  SQLite, football-data, RSS/LLM,
   (orchestration only)               joblib/sklearn, reports, system
             │
             ▼
   domain/
   pure rules + value objects + math (no I/O, no third-party imports)
```

### Rules enforced by tests

- `domain/` imports only the standard library and `match_engine.domain`.
- `application/` imports only stdlib, `domain`, and `application`.
- Only `composition.py` and adapters may import concrete adapters.
- `tests/unit/test_architecture.py` fails on violations.

### Ports and adapters

| Port | Purpose | Current adapter(s) |
|---|---|---|
| `Clock` | injectable UTC time | `SystemClock`, fake clock in tests |
| `RawDataSource` | list/fetch season files | `FootballDataSource` (HTTP + atomic raw cache/retry) |
| `SeasonFileParser` | parse raw bytes into matches | `FootballDataCsvParser` |
| `MatchRepository` | matches, ingest log, schema migration | `SqliteMatchRepository` |
| `RatingsRepository` | Elo snapshots + audit runs | `SqliteRatingsRepository` |
| `ModelTrainer` | fit a model/calibration on training rows | `SklearnModelTrainer` |
| `ModelStore` | save/load model + metadata | `JoblibModelStore` (`artifacts/<run_id>/`) |
| `ReportWriter` | reliability CSV/PNG | `FileReportWriter` |
| `EnvironmentInfo` | git SHA provenance | `SystemInfo` |
| `NewsProvider` | recent team news | `RssNewsProvider` (Google News RSS + raw cache) |
| `LlmClient` | provider structured JSON | `GeminiLlmClient` (REST, `x-goog-api-key` only) |
| `ContextScorer` | fixture + news → validated signal | `LlmContextScorer`, `FallbackContextScorer`, `NullContextScorer` |
| `ContextSignalRepository` | cache validated signals by content hash | `SqliteContextSignalRepository` |
| `FixtureSource` | user-supplied upcoming fixtures | `FileFixtureSource` (CSV/JSON) |
| `PredictionRepository` | append-only predictions | `SqlitePredictionRepository` |
| `PredictionReportWriter` | latest sheet JSON/CSV | `FilePredictionReportWriter` |
| `OperationalLogger` | structured warnings | `StructlogLogger` |
| `BacktestReportWriter` | markdown/CSV/PNG backtest reports | `FileBacktestReportWriter` |

Swapping a data provider, model library, LLM vendor, storage engine, or report
format means adding an adapter and changing `composition.py`; domain rules,
schemas, caching, retries, and use-case sequencing stay unchanged.

## 3. Data and storage

**Raw cache:** `data/raw/<league>/<season>.csv` keeps downloaded source files
byte-for-byte; downloads write to `.part` then atomically rename. A short-TTL
news cache lives under `data/raw/news/`.

**SQLite:** `data/match_engine.db` (schema v4, no WAL, `foreign_keys=ON`,
write transactions use `BEGIN IMMEDIATE`). Tables:

- `leagues`, `seasons`, `matches` — canonical data; `match_id` is a
  deterministic SHA-1 of league/season/date/home/away so re-ingest upserts.
- `ingest_log` — audit/resumability state per league-season file
  (status, row counts, missing odds, content hash, fetched time).
- `ratings` — one pre- and one post-match Elo snapshot per team per match.
- `elo_runs` — audit row per ratings run with exact config JSON.
- `context_signals` — cached validated LLM signals keyed by SHA-256 of fixture
  + ordered news; fallback/null signals are never stored.
- `predictions` — append-only ranked prediction records with model run/SHA,
  base/final probabilities, full context provenance, log-odds shift,
  provisional flags/reasons, data freshness, and "what would change this".
- `schema_migrations` — applied migration versions.

**Resumability:** `ingest` checks the ingest log/content hashes before
downloading or parsing; a completed league-season is skipped unless `--force`.
Failures are logged per file and do not abort other files. Ratings training,
model artifacts, predictions, and reports are all regenerable from the source
files + database.

## 4. Components

### 4.1 Ingestion (Phase 1)

`match-engine ingest [--league CODE]... [--season LABEL|CODE]... [--force]`
reads `config/leagues.yaml` (5 leagues, 10 seasons, source URL template, odds
columns), downloads missing files with retries/backoff, parses per
football-data CSV conventions (date formats, BOM/latin-1 fallback, missing
optional columns), validates rows into domain `Match`/`Odds` objects, stores
missing odds as `NULL` (never imputed), and upserts each league-season in one
transaction. `match-engine db-info` shows schema version, counts, missing
odds, recent ingest log, and latest Elo run.

### 4.2 Elo ratings (Phase 2)

Pure `domain/elo.py` replays stored matches strictly chronologically, ordered by
`(match_date, league_code, match_id)`, separately per league. Defaults (fixed
before results, D-005): initial 1500, `K=20`, home advantage 60 points,
season regression 0.25 at season boundaries, margin-of-victory multiplier
enabled, scale 400. Each match produces immutable `rating_before` snapshots for
both sides; a rerun atomically replaces snapshots and appends a config audit
row. CLI flags can override defaults and the exact config is printed/recorded.
`match-engine ratings [--top N] [--k-factor ...] [--home-advantage ...]
[--season-regression ...] [--mov/--no-mov]`.

### 4.3 Features, model, calibration (Phase 3)

**Features (`domain/features.py`):** all features are point-in-time as of
kickoff. Rows are sorted by `(match_date, league_code, match_id)`; matches on
the same date are featurized together before any of that day's results update
histories. Missing Elo snapshots raise an actionable error. Defaults: form
window 5, rest cap 14 days, default rest 14. Final 8 features: `elo_diff`,
`home_advantage` (constant), `home_rest_days`, `away_rest_days`, and four
last-5 shots-on-target for/against form features. Candidate groups were
accepted/rejected by a fixed walk-forward rule (see `TRADEOFFS.md`).

**Validation (`domain/validation.py`):** seasons ordered by earliest fixture
date; fold `k` trains on all earlier seasons and tests only the next; first
season is warm-up. No row from a test season ever enters its fold training.

**Training (`application/use_cases/train_model.py` + sklearn adapter):** per
fold, a `StandardScaler → LogisticRegression` pipeline is fit on training rows
only; multinomial vs one-vs-rest and raw vs sigmoid vs isotonic calibration are
compared; calibration CV is stratified and happens inside the training fold.
Selection rules are fixed: kind by lowest pooled raw walk-forward log loss;
calibration by lowest pooled held-out Brier; feature groups added in fixed order
only if pooled log loss improves and a majority of folds improve. The selected
config is refit on all matches only for the saved artifact; reported metrics are
always out-of-sample. Artifacts are written atomically to
`artifacts/<run_id>/{model.joblib,metadata.json}` with run id, timestamp, git
SHA, config hash, seed, features, folds, experiments, decisions, baselines, and
ECE. `match-engine train [--seed N]`, `match-engine evaluate`.

**Metrics (`domain/calibration.py`):** multiclass log loss, Brier score,
accuracy (deterministic HOME > DRAW > AWAY tie-break), one-vs-rest reliability
bins, and count-weighted expected calibration error. The training command
writes `reports/reliability.csv` and `.png`.

### 4.4 LLM research context (Phase 4)

`match-engine context --fixture 'YYYY-MM-DD|LEAGUE|HOME|AWAY'` (repeatable)
fetches recent Google News RSS items per team, builds a canonical content hash,
and checks `context_signals` for a cached validated signal. On a miss it asks
the configured LLM provider for strict JSON matching a Pydantic schema
(`home_score`/`away_score` integers −3…+3, non-empty reasoning, extra keys
forbidden). Invalid JSON/schema retries once; any malformed output or provider
failure degrades to a neutral `(0,0)` signal with a logged warning. Only
validated provider signals are cached.

The signal maps to a bounded symmetric log-odds tilt:
`shift = clip(0.08 · (home_score − away_score), −0.30, +0.30)`, applied as
`p'_home ∝ p_home·exp(+shift/2)`, `p'_away ∝ p_away·exp(−shift/2)`, draw
unchanged, then renormalized. Neutral is exact identity; the maximum home:away
odds-ratio tilt is `e^0.30 ≈ 1.35`.

Providers sit behind `LlmClient`/`ContextScorer`: Gemini is the default
(`MATCH_ENGINE_LLM_PROVIDER=gemini`, optional
`MATCH_ENGINE_GEMINI_API_KEY`, `MATCH_ENGINE_LLM_MODEL` default
`gemini-2.5-flash`); `none`/`null` or a missing key selects
`NullContextScorer`; swapping vendors means adding one adapter file and a
composition branch.

### 4.5 Prediction pipeline (Phase 5)

`match-engine predict --fixtures fixtures.csv [--missing-elo provisional|skip]`
(or `.json`; canonical fields `date,league,home_team,away_team`, extras ignored;
malformed input raises row/item context). Before any news/LLM work it checks:
fixtures non-empty → latest model artifact loads and matches metadata features
→ stored matches non-empty and every fixture league known → Elo run exists.

Per fixture it looks up each team's latest Elo strictly before kickoff, builds
the same leak-free feature vector (the model's 8 kept features within the
12-slot feature schema) with `build_fixture_feature_row`
(strictly earlier same-league matches; `data_as_of` records latest replayed
match date), gets base H/D/A probabilities from the calibrated model, runs the
cached research-context path, applies the bounded adjustment, assigns a fixed
tier, and ranks deterministically.

**Fixed confidence tiers (domain constants, not CLI knobs):**
HIGH `max(final) ≥ 0.60`; MEDIUM `0.45 ≤ max < 0.60`; LOW `< 0.45`; predicted
outcome argmax tie-break HOME > DRAW > AWAY. Missing Elo defaults to
`provisional` (initial 1500, explicit flag/reason/warning, noted in the sheet)
or `skip` (`--missing-elo skip`; omitted fixtures perform no model/news/LLM call
and are not persisted).

Every prediction is appended in one transaction to `predictions`, and the latest
sheet is written atomically to `reports/predictions.json` (schema version 1) and
`reports/predictions.csv` with base/final probabilities, context provenance,
shift, provisional details, data freshness, and "what would change this". The
CLI prints the ranked sheet, skipped fixtures, reasoning, and paths. No bets are
placed.

### 4.6 Backtest and evaluation (Phase 6)

`match-engine backtest [--league/--leagues CODE]... [--season/--seasons LABEL|CODE]...
[--policy all|value|both]` (default `both`). Season codes from YAML are
resolved to labels in composition.

- **Fold reconstruction:** loads the latest saved model metadata/artifact,
  validates it, rebuilds feature rows and season folds, and for each selected
  fold fits a fresh model on earlier seasons only with the saved config/seed.
  It never uses the refit-on-all-seasons final model. When no league filter is
  active, computed fold/pooled metrics are verified against saved Phase 3
  metadata (`1e-9` tolerance); mismatch raises an actionable retrain error.
  Filters change only evaluated test rows, never fold training.
- **Policy A (always):** all evaluated matches — log loss, multiclass Brier,
  accuracy, 10-bin ECE, reliability bins, missing odds, average margin, grouped
  by fold, league, season, and confidence tier.
- **Odds/margin math (`domain/value.py`):** overround `M = Σ 1/o_i`, margin
  `M − 1`, fair implied probabilities `(1/o_i)/M`, fair odds `o_i·M`, EV
  `p·odds − 1`. Missing odds are counted and skipped in betting simulations.
- **Policy `all`:** one 1-unit bet per match on the argmax side at offered odds.
- **Policy `value`:** compute offered EV for all three sides, select the single
  best-EV side (tie-break HOME > DRAW > AWAY), place one 1-unit bet only when
  EV strictly exceeds `θ = 0.05` (fixed; not a CLI option). Sensitivity grids:
  `θ ∈ {0, 0.02, 0.05, 0.10}` and hypothetical margins
  `{0, 2.5%, 5%, 7.5%, 10%, 15%}` using an equal-probability mark-up
  `q_i = p_fair,i + m/3`, `o_i = 1/q_i` (exact overround, valid odds >1).
- **Simulation:** flat 1-unit stakes, chronological order, offered profit
  `odds−1`/`−1`, fair comparison uses fair odds; reports ROI, hit rate,
  average odds/margin, EV per bet, fair profit/ROI, max drawdown (from peak
  cumulative profit), and longest losing run. Called out with bet counts because
  small samples can mislead.

Reports are written atomically under `reports/`: `backtest_summary.md`, 12 CSV
tables (folds, Policy A group tables, calibration, Policy all/value betting
groups, threshold/margin sensitivity, per-bet ledger), and 3 PNG charts
(`backtest_reliability.png`, `backtest_roi_by_league.png`,
`backtest_cumulative_pnl.png`). The LLM layer is excluded from historical
simulation due to no historical news archive; Phase 5 predictions are logged for
prospective evaluation. No schema migration is added by the backtest.

## 5. Provenance, determinism, and testing

- **Provenance:** model metadata includes git SHA, timestamp, config hash, seed,
  feature list, folds, experiments, feature decisions, baselines, and ECE;
  predictions and reports reference model run/SHA; context signals store
  source/model/created_at/content_hash; backtest reports state model run/SHA and
  whether Phase 3 reproduction was checked.
- **Determinism:** fixed seeds, sorted replay/fold ordering, deterministic
  `match_id`, atomic writes; repeated training runs give identical config hash
  and metrics; repeated backtests give identical tables for the same data and
  metadata.
- **Offline tests:** 382 tests (ruff + mypy + pytest via `make check`), no
  network needed. Coverage includes domain math, leakage/future-match tests,
  fold disjointness, schema migrations/repositories, LLM schema/retry/fallback/
  cache, prediction invariants/ranking/persistence, backtest reproduction/
  sensitivity/report determinism, CLI end-to-end with isolated temp data, and
  the architecture import guard. Recorded fixtures cover LLM edge cases.
- **Logging/errors:** structlog; expected operational failures raise typed,
  actionable errors rendered by the CLI; unexpected errors bubble with stack
  traces in logs only. API keys are read from environment/.env only, never
  logged or placed in URLs, and `.env` is gitignored.

## 6. Verified results (2026-12-24 snapshot)

- **Data:** 17,937 matches, 50 league-seasons (5 leagues × 10 seasons), 35,874
  Elo snapshots; 5 matches with incomplete primary B365 odds.
- **Model:** 9 folds / 16,111 held-out matches; multinomial + sigmoid, 8
  features; pooled log loss 0.98940, Brier 0.58914, accuracy 52.71%, ECE
  0.01438 (frequency baseline 1.07397 / 0.65001 / 43.52%; Elo-only 0.99274 /
  0.59135 / 52.32%).
- **Backtest:** Phase 3 metrics reproduced exactly. Policy all: 16,106 bets,
  52.72% hit rate, average odds 1.9633, ROI −4.16% (fair +0.94%), max drawdown
  675.76, longest losing run 13. Policy value θ=0.05: 10,142 bets, 31.27% hit
  rate, average odds 3.8341, ROI −10.19% (fair −5.49%), max drawdown 1,055.93,
  longest losing run 27. Every league has negative offered ROI under both
  policies; average B365 margin 5.31%. **No demonstrated edge after margin.**
  See [`../TRADEOFFS.md`](../TRADEOFFS.md).

## 7. Non-goals and future production concerns

Intentionally excluded: live betting execution, web UI/API, Docker/cloud
deployment, database servers/ORMs, and hyperparameter/θ tuning on evaluation
data. Productionizing would prioritize timestamped closing-line odds, a
historical news archive for an LLM ablation, tail-calibration/model improvements
with pre-registered prospective tests, drift monitoring, scheduled
retrain/evaluation jobs, and only then staking/bankroll policy. Closing the
loop on stored predictions (settling them against results and measuring the
base-vs-context delta) is designed but not implemented; see
[`designs/prediction-settlement.md`](designs/prediction-settlement.md).
Details and evidence are in [`../TRADEOFFS.md`](../TRADEOFFS.md).
