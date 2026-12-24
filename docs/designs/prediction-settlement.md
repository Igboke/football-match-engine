# Design note: settling predictions (Phase 8 proposal)

Status: proposed, not implemented. This note captures what it would take to
close the loop opened by Phase 5: predictions are append-only and audited, but
nothing yet checks them against played results or measures whether the bounded
context adjustment helped.

## Why this matters

The backtest answers "how would the model have done on historical seasons?"
The `predictions` table answers a different and more valuable question: "what
did the system actually say before kickoff, and what happened?" That is the
foundation for a credible prospective track record and for an honest
base-vs-context ablation.

## What already exists

- `predictions` (schema v4) stores one row per fixture per run with
  `predicted_at`, `fixture_date`, `league_code`, `home_team`, `away_team`,
  base and final H/D/A probabilities, predicted outcome, tier, context
  provenance, log-odds shift, provisional flags, and model run metadata.
- `matches` stores final scores and B365/average odds keyed by deterministic
  `match_id` and natural key `(league_code, match_date, home_team, away_team)`.
- `PredictionRepository` only has `save(...)`; there is no read/list method.
- `MatchRepository` only exposes `all_matches()`; there is no date-range query.
- Metrics helpers (`accuracy`, `log_loss`, `brier_score`,
  `expected_calibration_error`) already live in `domain/calibration.py`, and
  outcome conversion lives on `Match.outcome`.

## Core design problem: identity and duplication

Predictions are append-only, so running `predict` twice for the same fixture
creates two rows. Settlement therefore needs two explicit rules:

1. **Match link.** Fixtures are user-supplied text; results are ingested from
   football-data.co.uk. The same fixture is linked by
   `(league_code, fixture_date, home_team, away_team)`, with a strict exact
   match first and an optional alias/normalization layer later. A prediction
   with zero matches is **pending** (not yet played or not ingested); a
   prediction matching more than one stored match is **ambiguous** and must be
   reported, never silently settled.
2. **Which prediction counts.** Default to the **latest prediction made before
   kickoff** per fixture (latest `predicted_at` on or before the fixture date;
   timetable/timezone caveat below), and report the number of superseded rows
   separately. Offer `--all-runs` for research views, but the headline track
   record should use one prediction per fixture to avoid counting a fixture
   twice after a rerun.

Open detail: `fixture_date` has no kickoff timestamp. For a first version,
prefer rows where `predicted_at.date() <= fixture_date` and report any
same-day predictions separately; do not use `predicted_at` after the match
date.

## Proposed flow

```
predictions --join--> matches --grade--> settlement metrics + report
```

1. **Read** prediction rows (filtered by date range, league, tier, model run)
   and completed match rows, via explicit repository methods.
2. **Resolve** each prediction to one match or mark it pending/ambiguous.
3. **Grade** in pure domain code: predicted outcome vs `Match.outcome`, final
   probabilities score (`log_loss`, `brier_score`, top-pick correctness),
   calibration by probability/tier bucket.
4. **Measure base vs context delta** on the same settled set: mean log loss of
   base vs final, number of outcome flips, flips that helped/hurt, mean
   log-odds shift, accuracy by `context_source` (validated LLM, fallback,
   null/cache).
5. **Report** atomically to `reports/settlement.json` and
   `reports/settlement.csv` (plus a per-prediction CSV if useful), and print a
   concise CLI summary.

## Should settlements be persisted?

Two options:

- **Derived only (recommended first).** Settlement is a pure join of immutable
  predictions and ingested match results; recomputing is deterministic and
  avoids a second source of truth if a score is corrected. Store no new table;
  write reports only.
- **Persisted audit table.** Add `prediction_settlements` keyed by
  `prediction_id` (`UNIQUE`) with `settled_at`, `match_id`, goals and actual
  outcome. Better for an immutable public track record, but needs a rule for
  corrected results. Defer unless reports need to be frozen independently of
  the database.

## Prediction-time odds gap

To measure ROI or CLV on predictions, the price available when the prediction
was made must be stored; the historical B365 odds on `matches` are not
necessarily the price at prediction time. Recommended schema v5 addition (as a
separate step from settlement):

- nullable `odds_home`, `odds_draw`, `odds_away`, `odds_source`,
  `odds_captured_at` on `predictions`, populated from the fixture input or an
  odds snapshot at predict time; and/or
- capture closing odds later for CLV.

Until then, `settle` should report **probability quality and accuracy only**,
never ROI. Mixed rows without odds must not be silently treated as zero edge.

## CLI sketch

```
match-engine settle [--from 2026-01-01] [--to 2026-12-31]
                    [--league E0] [--tier HIGH] [--model-run-id <id>]
                    [--all-runs]
```

Exit success writes reports and prints settled/pending/ambiguous counts,
accuracy, log loss/Brier, base-vs-context delta, and slices by tier/league.
No network calls, no result ingestion inside `settle`, and no mutation of
predictions.

## Where it lives (hexagonal boundaries)

- `domain/settlement.py`: pure dataclasses and grading/metric aggregation
  (no SQL, clock, or I/O).
- `application/use_cases/settle_predictions.py`: read, resolve, filter,
  grade, hand one report to a writer.
- `application/ports.py`: extend `PredictionRepository` with listing/read
  methods and add `SettlementReportWriter`; add date-range match query to
  `MatchRepository` only if `all_matches()` is inadequate.
- `adapters/persistence/sqlite.py`: row-to-domain mapping for prediction rows
  (currently only write-side exists).
- `adapters/reporting/settlement.py`: atomic JSON/CSV writers.
- `composition.py`: wire with the shared `AppContext.match_repository()`.
- `cli.py`: thin `settle` command.
- Tests: domain grading/delta math, latest-before-kickoff selection,
  pending/ambiguous resolution, base-vs-context flips, atomic report writer,
  SQLite read mapping, CLI end-to-end with isolated temp DB. All offline.

## Open decisions

1. Exact team-name normalization/alias policy for user fixtures vs ingested
   results (string mismatch would otherwise show as "pending").
2. Whether same-day predictions need a kickoff timestamp in the fixture input.
3. Persist settlements or keep them derived.
4. Whether odds capture (schema v5) ships with settlement or as its own phase.
5. Minimum settled sample before showing headline slice claims; include
   bootstrap confidence intervals and avoid p-hacking league/tier slices.
