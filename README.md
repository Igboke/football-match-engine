# match-engine

A football match prediction system built as an AI-engineering project: a
resumable data pipeline, an Elo rating engine written from scratch, a calibrated
logistic regression model validated walk-forward by season, an LLM research
layer that turns team news into a small structured signal, a prediction
pipeline with confidence tiers, and an honest backtest against historical
bookmaker odds.

> **Status: Phase 6 — backtest & evaluation complete.** Resumable ingestion of
> 50 league-seasons (17,937 matches), a from-scratch Elo engine
> (`match-engine ratings`, 35,874 chronological snapshots with the exact config
> audited), walk-forward calibrated training (`match-engine train`,
> `match-engine evaluate`, 9 folds / 16,111 out-of-sample matches), a cached,
> provider-swappable news + LLM context layer (`match-engine context`), a
> ranked prediction pipeline (`match-engine predict --fixtures fixtures.csv`,
> schema v4), and an honest out-of-sample backtest (`match-engine backtest`)
> are live. All six components are implemented; the remaining Phase 7 is the
> `TRADEOFFS.md` write-up.

## What it does

1. **Ingest** historical results and bookmaker odds from
   [football-data.co.uk](https://www.football-data.co.uk/data.php) into a local
   SQLite database, resumably and idempotently.
2. **Rate** every team with an Elo system computed strictly in chronological
   order, storing pre-match snapshots.
3. **Train** a multinomial logistic regression on leak-free pre-match features
   (Elo gap, home advantage, recent scoring and shots-on-target form, rest
   days), validated walk-forward by season, with calibration measured and
   plotted.
4. **Score context** from recent team news through a swappable LLM adapter
   that must return a schema-validated JSON signal (−3…+3 per side), cached
   by fixture + news content and failure-tolerant.
5. **Predict** upcoming fixtures (Phase 5): calibrated probabilities, a bounded
   context adjustment, a ranked list with HIGH / MEDIUM / LOW confidence tiers.
6. **Backtest** out of sample (Phase 6): reliability, Brier score, log loss,
   and a fixed-stake simulation per league, net of the bookmaker's margin.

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

### Phase 4 research layer (live)

`match-engine context --fixture 'YYYY-MM-DD|LEAGUE|HOME|AWAY'` (repeatable)
fetches recent Google News RSS search results per team (`httpx` +
`feedparser`, 7-day window, short-TTL atomic raw cache, retries/backoff), then
asks the configured LLM provider for a strict JSON context signal
(`home_score` and `away_score` integers in −3…+3, one-sentence `reasoning`).
The Pydantic schema is enforced at the adapter boundary and re-validated in
the domain; invalid JSON retries once, and any malformed response or provider
failure degrades to a neutral `(0, 0)` signal with a logged warning. LLM
providers sit behind `LlmClient` + `ContextScorer` ports: `GeminiLlmClient`
is the default (`MATCH_ENGINE_LLM_PROVIDER=gemini`, optional
`MATCH_ENGINE_GEMINI_API_KEY`; model selectable with
`MATCH_ENGINE_LLM_MODEL`, default `gemini-2.5-flash`), `none`/`null` or a
missing key selects the keyless `NullContextScorer`, and swapping vendors
means adding one adapter file plus a branch in `composition.py` — prompt,
schema, retry, fallback, cache, and mapping stay shared.

Signals are cached in schema v4 (`context_signals`, introduced in v3) keyed by SHA-256 of the
fixture plus ordered news items, so an identical fixture + news set is served
from cache without a second LLM call. Only validated provider signals are
cached; neutral fallback/null signals are never cached, so a transient outage
cannot poison the cache. The signal becomes a small symmetric tilt in
home-vs-away log odds: `shift = clip(0.08·(home_score − away_score), −0.30,
+0.30)`, applied as `exp(±shift/2)` to home/away with draw kept, then
renormalized — even an extreme or wrong signal can tilt the home:away odds
ratio by at most `e^0.30 ≈ 1.35`, never override the model.

Live-verified: an Arsenal vs Chelsea fixture returned a valid zero signal on
the first call (`cache=miss`) and the identical result on the second
(`cache=hit`, no LLM call); a no-news fixture and a Spanish-language news
fixture both produced valid, sensible signals; a missing key and a forced
provider error both yielded neutral zero adjustment without caching. Recorded
offline fixtures cover valid, out-of-range, malformed, extra-key, no-news,
contradictory-news, foreign-language, timeout, and retry cases — all 276
tests run offline (`make check` green).

### Phase 5 prediction pipeline (live)

`match-engine predict --fixtures fixtures.csv` (or `.json`) reads a user-supplied
upcoming fixture list with fields `date,league,home_team,away_team` (extra
columns/keys ignored; malformed rows fail with row context). Before any news or
LLM work it verifies the fixture list is non-empty, a trained model exists and
matches its metadata feature list, all fixture leagues are known, and Elo
ratings exist. Per fixture it looks up each team's latest Elo strictly before
kickoff, builds the same leak-free 12-value feature vector used in training
from strictly earlier same-league matches (`data_as_of` records the latest
replayed match date), predicts base H/D/A probabilities with the calibrated
model, and reuses the cached research-context layer above. Final probabilities
apply the same bounded log-odds tilt (neutral context leaves base exactly
unchanged).

Confidence tiers are fixed in domain constants (decision D-007, recorded before
the first live sheet, not CLI knobs): **HIGH** max final probability ≥ 0.60,
**MEDIUM** 0.45 ≤ max < 0.60, **LOW** < 0.45; predicted outcome is the argmax with
HOME > DRAW > AWAY tie-break. Results are ranked by descending final max
probability with deterministic tie-breaks (fixture date, league, teams). A
missing Elo is handled explicitly: by default the fixture is marked
**PROVISIONAL** (1500.0 default, reason recorded and warning logged) with a
note in its "what would change this" field; `--missing-elo skip` omits it into
the skipped list without model/news/LLM calls or persistence. The sheet includes
base and final probabilities, tier, context source/model/scores/cache status,
reasoning, and data freshness (`what_would_change_this`) so a human can sanity
check it — no bets are placed.

Every prediction is appended in one transaction to the schema v4 `predictions`
table (append-only, with model run/SHA, base and final probabilities, full
context provenance, provisional flag/reasons, `data_as_of`) for later
prospective scoring. The latest sheet is written atomically to
`reports/predictions.json` (schema version 1) and `reports/predictions.csv` and
printed in ranked form. Live-verified on the real database (migrated in place
v3 → v4 without re-ingest): Arsenal vs Chelsea returned HIGH 0.726 HOME and
Liverpool vs Everton returned MEDIUM 0.538 HOME with neutral Gemini context
from `/gemini-3.5-flash-lite`, first run cache miss, rerun cache hit, rows
appended 2 + 2; 352 offline tests green (`make check`).

### Phase 6 backtest & evaluation (live)

`match-engine backtest [--leagues ...] [--seasons ...] [--policy all|value|both]`
reproduces the Phase 3 walk-forward fold models from the latest model artifact's
metadata config and seed — never the refit-on-all-seasons final model — trains
each fold on earlier seasons only, and verifies its fold/pooled metrics match
the saved Phase 3 evaluation (mismatch raises an error telling you to retrain).
Filters restrict only the evaluated test rows; training still uses all earlier
seasons/leagues. Reports show model metrics (log loss, Brier, accuracy,
calibration/reliability) and simulate fixed 1-unit stakes at the historical
B365 offered odds under two policies: **all** (argmax outcome every match) and
**value** (single best-EV side per match only when `p_model × odds − 1 > θ`,
with primary `θ = 0.05` fixed in advance plus sensitivity grids over θ and
hypothetical margins). Missing odds are counted and skipped, never imputed.
Offered odds already include the bookmaker margin; fair-odds comparison
normalizes implied probabilities by `Σ(1/odds)` and reports EV/ROI with the
margin removed. Breakdowns cover league, season, confidence tier, missing
odds, bet counts, hit rate, average odds, average margin, EV/bet, max drawdown
and longest losing run. The LLM layer is excluded from historical simulation
because there is no honest historical news archive; Phase 5 predictions are
logged for prospective evaluation.

Live real-data result (`match-engine backtest`, 9 folds / 16,111 held-out
matches, 5 missing odds, average bookmaker margin 5.31%; Phase 3 metrics
reproduced exactly):

| Policy | Bets | Hit rate | Avg odds | ROI (offered) | Fair-odds ROI | Max drawdown | Longest losing run |
|---|---:|---:|---:|---:|---:|---:|---:|
| All predictions (argmax) | 16,106 | 52.72% | 1.9633 | **−4.16%** | +0.94% | 675.76 | 13 |
| Value θ = 0.05 | 10,142 | 31.27% | 3.8341 | **−10.19%** | −5.49% | 1,055.93 | 27 |

Every league has negative offered-odds ROI under both policies (Policy value
−4.06% to −18.82%); threshold sensitivity θ = 0/0.02/0.05/0.10 gives ROI
−9.22/−9.56/−10.19/−10.51%, and hypothetical margin sensitivity 0%→15% gives
−4.07%→−17.22% while bets fall from 14,085 to 4,916. **Conclusion: no genuine
edge after bookmaker margin.** Calibration is decent (ECE 0.01438, HIGH tier
67.29% accuracy vs LOW 40.47%), but good calibration is not betting edge: value
selection targets longshot tails where the model is overconfident, and the
margin removes even the small fair-odds positives. Outputs are a Markdown
summary, 12 CSV tables, and 3 PNG charts (reliability, ROI by league with bet
counts, cumulative P&L) under `reports/`; nothing is bet automatically. See
`dev_files/thinking/0008-backtest-methodology.md` for the methodology fixed
before the real run. All 382 offline tests pass via `make check`.

## Usage

```bash
uv sync                         # create the environment from the lockfile
cp .env.example .env            # optional: add an LLM key (works without one)

uv run match-engine ingest      # ✅ Phase 1: download + load match data
uv run match-engine db-info     # ✅ Phase 1-2: DB counts, ingest log, latest Elo run
uv run match-engine ratings     # ✅ Phase 2: build chronological Elo snapshots
uv run match-engine train       # ✅ Phase 3: walk-forward training + calibration (~24s)
uv run match-engine evaluate    # ✅ Phase 3: verify + show latest model report
uv run match-engine context --fixture '2026-12-26|E0|Arsenal|Chelsea'
                                # ✅ Phase 4: RSS news + schema-validated context signal
MATCH_ENGINE_LLM_PROVIDER=none uv run match-engine context --fixture '...'
                                # ✅ Phase 4: keyless neutral (no LLM call)
uv run match-engine predict --fixtures fixtures.csv   # ✅ Phase 5: ranked sheet + reports + persisted rows
uv run match-engine predict --fixtures fixtures.csv --missing-elo skip  # omit fixtures with missing Elo
uv run match-engine backtest    # ✅ Phase 6: out-of-sample report, CSVs, charts
uv run match-engine backtest --policy value --leagues E0 --seasons 2024/25
                                # filter scope; policy all|value|both (default both)

uv run pytest                   # offline test suite
make check                      # lint + typecheck + tests
```

## Project layout

```
config/               league/season definitions and source settings
src/match_engine/
  domain/             pure business rules (no I/O)
  application/        use cases and port protocols
  adapters/           external implementations (data, DB, LLM, news, models, reports)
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
- [x] Phase 4 — LLM research layer
- [x] Phase 5 — prediction pipeline
- [x] Phase 6 — backtest and evaluation
- [ ] Phase 7 — `TRADEOFFS.md` and write-up

The analysis of whether the system has an edge after bookmaker margin, and how
we know, will live in [`TRADEOFFS.md`](TRADEOFFS.md) (added in Phase 7).
