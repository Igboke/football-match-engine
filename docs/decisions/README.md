# Decision summary

The project records the non-obvious choices made along the way, especially
choices that had to be fixed **before** looking at evaluation results so
results could not redefine success. This public summary lists the decisions
that shape the code; the full working notes are kept in the private
development workspace.

| ID | Decision | Status |
|---|---|---|
| D-001 | Technology stack: Python 3.12 + uv, httpx, SQLite + raw CSV cache, pandas/scikit-learn, pydantic, typer, structlog, matplotlib, joblib; no web server/Docker/ORM | accepted |
| D-002 | Layered hexagonal architecture with manual constructor injection in one composition root, enforced by an architecture test | accepted |
| D-003 | Storage: atomic raw cache, ingest audit log, deterministic match IDs/upserts, one transaction per league-season; schema is v4 after adding predictions | accepted |
| D-004 | Modeling protocol: leak-free as-of features, season walk-forward validation, calibration metrics, fixed-stake backtest policies and a narrow definition of edge | accepted |
| D-005 | Elo design: initial 1500, K=20, home advantage 60, 25% season regression, margin-of-victory multiplier, per-league ratings | accepted |
| D-006 | LLM boundary: swappable `LlmClient`/`ContextScorer`, strict Pydantic JSON, retry once, neutral fallback/null, cache only validated signals, bounded log-odds shift | accepted |
| D-007 | Prediction pipeline: user CSV/JSON fixtures, as-of feature replay, fixed tiers HIGH ≥0.60 / MEDIUM ≥0.45 / LOW, HOME>DRAW>AWAY tie-break, append-only predictions, schema v4 | accepted |
| D-008 | Backtest: reconstruct Phase 3 fold models from metadata (never refit-on-all), reproduce saved metrics, fixed θ=0.05 value policy, offered vs fair odds, sensitivity grids, one best-EV side per match | accepted |

## Why these choices

- **Simple, inspectable stack (D-001/D-002/D-003):** a solo learning project
  needs a resumable pipeline that is easy to audit and runs offline in tests.
  Raw files + SQLite avoid server operations; one composition root keeps port
  and adapter choices explicit; dependency-direction tests keep business math
  pure and testable.
- **Probability quality over accuracy (D-004):** time-ordered data forbids
  random splits. Features use only strictly earlier dates, folds test the next
  season, and scalers/calibrators fit inside each training fold. Log loss,
  multiclass Brier, accuracy, and reliability curves are all reported; feature
  and calibration choices are made by pre-fixed walk-forward rules, not by
  peeking at the final evaluation.
- **Elo from scratch (D-005):** chronological, per-league replay produces a
  transparent strength prior with stored pre/post snapshots and an exact config
  audit row. Defaults were fixed before model evaluation and not tuned on the
  test seasons.
- **LLM as a bounded, optional signal (D-006):** team news is the only source
  of very recent information, but unstructured output must not break or
  dominate the statistical model. The schema is enforced at the adapter and
  re-validated in the domain, failures degrade to neutral `(0,0)`, cache keys
  include fixture + news content, and the adjustment is capped at ±0.30
  log-odds (odds-ratio tilt ≤ `e^0.30 ≈ 1.35`). Providers are one adapter file
  plus a composition branch.
- **Decision-support predictions (D-007):** confidence tiers and the default
  missing-Elo policy were fixed before the first live sheet and live as domain
  constants, not tunable CLI flags. Every prediction records model version,
  base and adjusted probabilities, context provenance, freshness, and a
  "what would change this" note. No automatic bets.
- **Honest backtest (D-008):** the saved final model has seen every season, so
  the backtest instead reconstructs each earlier-season fold model from saved
  metadata config/seed and verifies fold/pooled metrics match the Phase 3
  evaluation. It uses the primary B365 price, never imputes missing odds,
  reports offered and margin-normalized fair odds, caps at one best-EV side per
  match, and shows threshold and hypothetical-margin sensitivity. Any mismatch
  or stale artifact fails loudly with a retrain instruction.

## Rejected alternatives worth remembering

- Random train/test splits (leaks future seasons).
- Selecting calibration or features on the evaluation seasons (overfits the
  reported result).
- Using the final refit model for the backtest (leaks all test seasons).
- Letting the LLM output probabilities directly or using unbounded adjustments
  (hard to validate, can override the model).
- Caching fallback/null LLM signals (an outage would poison the cache).
- Multiple correlated value bets per match, Kelly staking, or a CLI θ knob
  (post-hoc tuning and compounding risk before any demonstrated edge).
- Postgres/Docker/web framework for a batch CLI whose main output is an honest
  evaluation.
