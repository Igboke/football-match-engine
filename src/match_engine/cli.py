"""Command-line entry point.

Thin delivery layer: parse arguments, invoke one wired use case, render the
result. Business logic, SQL, and HTTP belong in the layers below.
"""

from dataclasses import replace
from datetime import date
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer

from match_engine.application.dtos import ExperimentSummary, FoldSummary, ModelRunMetadata
from match_engine.application.errors import ApplicationError
from match_engine.application.use_cases.compute_ratings import ComputeRatingsReport
from match_engine.application.use_cases.ingest import IngestReport, OutcomeStatus
from match_engine.application.use_cases.predict import (
    MissingEloPolicy,
    PredictConfig,
    PredictReport,
)
from match_engine.application.use_cases.research_context import ResearchContextReport
from match_engine.application.use_cases.train_model import TrainModelConfig
from match_engine.composition import (
    AppContext,
    build_context,
    build_db_info_use_case,
    build_evaluate_model_use_case,
    build_ingest_use_case,
    build_predict_use_case,
    build_ratings_use_case,
    build_research_context_use_case,
    build_train_model_use_case,
)
from match_engine.config.settings import get_settings
from match_engine.domain.elo import EloConfig, TeamRating
from match_engine.domain.errors import DomainError
from match_engine.domain.models import Fixture
from match_engine.logging_setup import configure_logging

app = typer.Typer(
    name="match-engine",
    help="Football match prediction system: ingest, rate, model, predict, backtest.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

_NOT_IMPLEMENTED_EXIT_CODE = 2
_COMMAND_FAILED_EXIT_CODE = 1


def _context(ctx: typer.Context) -> AppContext:
    context: AppContext = ctx.obj
    return context


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=_COMMAND_FAILED_EXIT_CODE)


def _not_implemented(command: str, phase: int) -> typer.Exit:
    typer.echo(f"'{command}' is not implemented yet (planned for Phase {phase}).")
    return typer.Exit(code=_NOT_IMPLEMENTED_EXIT_CODE)


@app.callback()
def main(
    ctx: typer.Context,
    log_level: Annotated[
        str | None, typer.Option(help="Override MATCH_ENGINE_LOG_LEVEL for this run.")
    ] = None,
    log_json: Annotated[
        bool | None, typer.Option(help="Emit one JSON log object per line.")
    ] = None,
) -> None:
    """Load settings, configure logging, and wire the application context."""
    settings = get_settings()
    updates: dict[str, object] = {}
    if log_level is not None:
        updates["log_level"] = log_level
    if log_json is not None:
        updates["log_json"] = log_json
    if updates:
        settings = settings.model_copy(update=updates)
    configure_logging(level=settings.log_level, json_output=settings.log_json)
    ctx.obj = build_context(settings)


@app.command()
def ingest(
    ctx: typer.Context,
    league: Annotated[
        list[str] | None,
        typer.Option(
            "--league",
            help="League code to ingest (repeatable), e.g. E0. Default: all configured.",
        ),
    ] = None,
    season: Annotated[
        list[str] | None,
        typer.Option(
            "--season",
            help="Season label or code (repeatable), e.g. 2024/25 or 2425. Default: all.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download and re-ingest completed season files."),
    ] = False,
) -> None:
    """Download source files and load matches into SQLite."""
    context = _context(ctx)
    try:
        report = build_ingest_use_case(context).run(
            league_codes=league, season_codes=season, force=force
        )
    except (ApplicationError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_ingest_report(report)
    if report.has_failures:
        raise typer.Exit(code=_COMMAND_FAILED_EXIT_CODE)


def _render_ingest_report(report: IngestReport) -> None:
    for outcome in report.outcomes:
        label = f"{outcome.league_code} {outcome.season}"
        if outcome.status is OutcomeStatus.INGESTED:
            detail = f"{outcome.row_count} matches"
            if outcome.missing_odds_rows:
                detail += f" ({outcome.missing_odds_rows} with incomplete odds)"
            if outcome.message:
                detail += f"; {outcome.message}"
            typer.echo(f"ingested  {label}: {detail}")
        elif outcome.status is OutcomeStatus.SKIPPED:
            typer.echo(f"skipped   {label}: already ingested ({outcome.row_count} matches)")
        else:
            typer.echo(f"failed    {label}: {outcome.message}")
    typer.echo(
        "Summary: "
        f"{report.count(OutcomeStatus.INGESTED)} ingested, "
        f"{report.count(OutcomeStatus.SKIPPED)} skipped, "
        f"{report.count(OutcomeStatus.FAILED)} failed "
        f"({report.ingested_rows} rows written)"
    )


@app.command(name="db-info")
def db_info(ctx: typer.Context) -> None:
    """Show database location, schema version, and row counts."""
    context = _context(ctx)
    try:
        info = build_db_info_use_case(context).run()
    except (ApplicationError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    typer.echo(f"Database: {info.db_path}")
    typer.echo(f"Schema version: {info.schema_version}")
    typer.echo(f"Matches: {info.total_matches}")
    if info.counts:
        typer.echo("")
        typer.echo(f"{'league':<8}{'season':<10}{'matches':>9}{'missing_odds':>14}")
        for count in info.counts:
            typer.echo(
                f"{count.league_code:<8}{count.season:<10}"
                f"{count.matches:>9}{count.missing_odds:>14}"
            )
    else:
        typer.echo("No matches ingested yet.")
    if info.recent_ingests:
        typer.echo("")
        typer.echo("Recent ingests:")
        for record in info.recent_ingests:
            when = record.fetched_at.strftime("%Y-%m-%d %H:%M:%S UTC")
            line = (
                f"  {when}  {record.league_code:<4} {record.season:<8} "
                f"{record.status.value:<10} rows={record.row_count}"
            )
            if record.error:
                line += f"  error={record.error}"
            typer.echo(line)
    if info.latest_elo_run is None:
        typer.echo("Latest Elo run: none (run 'match-engine ratings').")
    else:
        run = info.latest_elo_run
        when = run.computed_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        typer.echo("")
        typer.echo(
            f"Latest Elo run: {when} — {run.match_count} matches, {run.snapshot_count} snapshots"
        )
        typer.echo(f"  config: {run.config_json}")


@app.command()
def ratings(
    ctx: typer.Context,
    top: Annotated[
        int,
        typer.Option("--top", min=1, help="How many teams to show per league."),
    ] = 5,
    k_factor: Annotated[
        float | None,
        typer.Option("--k-factor", help="Elo K-factor (default 20.0)."),
    ] = None,
    home_advantage: Annotated[
        float | None,
        typer.Option("--home-advantage", help="Home advantage in Elo points (default 60.0)."),
    ] = None,
    season_regression: Annotated[
        float | None,
        typer.Option(
            "--season-regression",
            help="Fraction pulled toward the initial mean at each season boundary (default 0.25).",
        ),
    ] = None,
    margin_of_victory: Annotated[
        bool | None,
        typer.Option("--mov/--no-mov", help="Scale K by goal margin (default: on)."),
    ] = None,
) -> None:
    """Compute Elo ratings from stored matches and save pre-match snapshots."""
    context = _context(ctx)
    default = EloConfig()
    try:
        config = replace(
            default,
            k_factor=default.k_factor if k_factor is None else k_factor,
            home_advantage=default.home_advantage if home_advantage is None else home_advantage,
            season_regression=(
                default.season_regression if season_regression is None else season_regression
            ),
            margin_of_victory=(
                default.margin_of_victory if margin_of_victory is None else margin_of_victory
            ),
        )
        report = build_ratings_use_case(context).run(config)
    except (ApplicationError, DomainError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_ratings_report(report, top=top)


def _render_ratings_report(report: ComputeRatingsReport, *, top: int) -> None:
    cfg = report.config
    typer.echo(
        f"Computed Elo ratings: {report.match_count} matches -> "
        f"{report.snapshot_count} snapshots, {report.team_count} teams, "
        f"{report.seasons_regressed} season regressions"
    )
    typer.echo(
        f"Config: K={cfg.k_factor:g}, home_advantage={cfg.home_advantage:g}, "
        f"season_regression={cfg.season_regression:g}, "
        f"margin_of_victory={cfg.margin_of_victory}, initial_rating={cfg.initial_rating:g}"
    )
    if report.highest is not None:
        peak = report.highest
        typer.echo(
            f"Highest: {peak.rating_after:.2f} {peak.team} "
            f"({peak.league_code}, {peak.match_date.isoformat()})"
        )
    if report.lowest is not None:
        trough = report.lowest
        typer.echo(
            f"Lowest: {trough.rating_after:.2f} {trough.team} "
            f"({trough.league_code}, {trough.match_date.isoformat()})"
        )
    by_league: dict[str, list[TeamRating]] = {}
    for rating in report.final_ratings:
        by_league.setdefault(rating.league_code, []).append(rating)
    for league_code in sorted(by_league):
        rows = sorted(by_league[league_code], key=lambda row: (-row.rating, row.team))
        typer.echo("")
        typer.echo(f"{league_code} top {min(top, len(rows))} of {len(rows)} teams (final rating):")
        for rank, row in enumerate(rows[:top], start=1):
            typer.echo(
                f"  {rank:>2}. {row.team:<26} {row.rating:8.2f}  ({row.matches_played} matches)"
            )


@app.command()
def train(
    ctx: typer.Context,
    seed: Annotated[
        int,
        typer.Option("--seed", min=0, help="Random seed for deterministic training (default 42)."),
    ] = 42,
) -> None:
    """Train walk-forward logistic models, compare calibration/features, save best."""
    context = _context(ctx)
    try:
        report = build_train_model_use_case(context).run(TrainModelConfig(seed=seed))
    except (ApplicationError, DomainError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_model_report(
        report.metadata,
        heading=f"Trained model run: {report.metadata.run_id}",
        artifact_dir=report.artifact_dir,
        model_path=report.model_path,
    )


@app.command()
def evaluate(ctx: typer.Context) -> None:
    """Show the latest saved model's walk-forward evaluation report."""
    context = _context(ctx)
    try:
        stored = build_evaluate_model_use_case(context).run()
    except (ApplicationError, DomainError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_model_report(
        stored.metadata,
        heading=f"Evaluation for model run: {stored.metadata.run_id}",
        artifact_dir=stored.artifact_dir,
        model_path=stored.model_path,
    )


def _render_model_report(
    metadata: ModelRunMetadata,
    *,
    heading: str,
    artifact_dir: str,
    model_path: str,
) -> None:
    typer.echo(heading)
    typer.echo(
        f"Config: model={metadata.model_kind}, calibration={metadata.calibration}, "
        f"seed={metadata.seed}, folds={metadata.fold_count}"
    )
    typer.echo(f"Features ({len(metadata.feature_names)}): {', '.join(metadata.feature_names)}")
    seasons = metadata.training_seasons
    season_span = f"{seasons[0]} .. {seasons[-1]}" if seasons else "none"
    typer.echo(
        f"Training data: {metadata.training_matches} matches, "
        f"{len(seasons)} seasons ({season_span})"
    )
    typer.echo(f"Git SHA: {metadata.git_sha}")
    typer.echo(f"Config hash: {metadata.config_hash}")
    typer.echo("")
    selected = metadata.selected_metrics
    typer.echo(
        "Selected model (pooled out-of-sample): "
        f"log_loss={selected.log_loss:.5f}, brier={selected.brier:.5f}, "
        f"accuracy={selected.accuracy:.4f}, matches={selected.matches}"
    )
    baseline = metadata.baseline_frequency
    typer.echo(
        "Frequency baseline (pooled): "
        f"log_loss={baseline.log_loss:.5f}, brier={baseline.brier:.5f}, "
        f"accuracy={baseline.accuracy:.4f}"
    )
    typer.echo(f"Always-home accuracy: {metadata.always_home_accuracy:.4f}")
    typer.echo(f"Expected calibration error (10 bins): {metadata.expected_calibration_error:.5f}")
    typer.echo("")
    typer.echo("Walk-forward folds (selected config):")
    typer.echo(
        f"  {'fold':>4}  {'test season':<10} {'train':>6} {'test':>5} "
        f"{'logloss':>9} {'brier':>8} {'acc':>7} {'freq_ll':>9} {'home_acc':>8}"
    )
    for fold in metadata.selected_folds:
        _render_fold_row(fold)
    typer.echo("")
    typer.echo("Model & calibration experiments (pooled):")
    typer.echo(f"  {'experiment':<44} {'logloss':>9} {'brier':>8} {'acc':>7}")
    for experiment in metadata.experiments:
        _render_experiment_row(experiment)
    typer.echo("")
    typer.echo("Feature experiments:")
    if not metadata.feature_decisions:
        typer.echo("  (none)")
    for decision in metadata.feature_decisions:
        status = "KEPT" if decision.kept else "DROPPED"
        typer.echo(
            f"  {decision.candidate:<22} {status:<7} delta_logloss={decision.delta_log_loss:+.5f} "
            f"folds_improved={decision.folds_improved}/{decision.folds_total} "
            f"({decision.previous_log_loss:.5f} -> {decision.candidate_log_loss:.5f})"
        )
        typer.echo(f"    {decision.reason}")
    typer.echo("")
    typer.echo(f"Model artifact: {model_path}")
    typer.echo(f"Metadata: {artifact_dir}/metadata.json")
    typer.echo(f"Reliability: {metadata.reliability_csv}, {metadata.reliability_png}")


def _render_fold_row(fold: FoldSummary) -> None:
    typer.echo(
        f"  {fold.fold:>4}  {fold.test_season:<10} {fold.train_matches:>6} "
        f"{fold.test_matches:>5} {fold.log_loss:>9.5f} {fold.brier:>8.5f} "
        f"{fold.accuracy:>7.4f} {fold.frequency_log_loss:>9.5f} "
        f"{fold.home_baseline_accuracy:>8.4f}"
    )


def _render_experiment_row(experiment: ExperimentSummary) -> None:
    pooled = experiment.pooled
    typer.echo(
        f"  {experiment.name:<44} {pooled.log_loss:>9.5f} {pooled.brier:>8.5f} "
        f"{pooled.accuracy:>7.4f}"
    )


@app.command()
def context(
    ctx: typer.Context,
    fixture: Annotated[
        list[str] | None,
        typer.Option(
            "--fixture",
            help=(
                "Fixture as 'YYYY-MM-DD|LEAGUE|HOME|AWAY' (repeatable), "
                "e.g. '2026-12-26|E0|Arsenal|Chelsea'."
            ),
        ),
    ] = None,
) -> None:
    """Fetch recent news and produce a schema-validated context signal."""
    app_context = _context(ctx)
    if not fixture:
        raise _fail("provide at least one --fixture 'YYYY-MM-DD|LEAGUE|HOME|AWAY'")
    try:
        fixtures = tuple(_parse_fixture(raw) for raw in fixture)
        report = build_research_context_use_case(app_context).run(fixtures)
    except (ApplicationError, DomainError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_context_report(report)


def _parse_fixture(raw: str) -> Fixture:
    parts = [part.strip() for part in raw.split("|")]
    if len(parts) != 4 or not all(parts):
        raise ValueError(f"invalid fixture {raw!r}; expected 'YYYY-MM-DD|LEAGUE|HOME|AWAY'")
    try:
        fixture_date = date.fromisoformat(parts[0])
    except ValueError as exc:
        raise ValueError(f"invalid fixture date {parts[0]!r}; expected YYYY-MM-DD") from exc
    return Fixture(
        fixture_date=fixture_date,
        league_code=parts[1],
        home_team=parts[2],
        away_team=parts[3],
    )


def _render_context_report(report: ResearchContextReport) -> None:
    for index, result in enumerate(report.results):
        fixture = result.fixture
        signal = result.signal
        cache_status = "hit" if result.cache_hit else "miss"
        typer.echo(
            f"Fixture: {fixture.fixture_date.isoformat()} {fixture.league_code} "
            f"{fixture.home_team} vs {fixture.away_team}"
        )
        typer.echo(
            f"News: home={result.home_news_count} items, away={result.away_news_count} items"
        )
        typer.echo(
            f"Context signal: home={signal.home_score:+d}, away={signal.away_score:+d} "
            f"(source={signal.source}, model={signal.model}, cache={cache_status})"
        )
        typer.echo(f"Reasoning: {signal.reasoning}")
        typer.echo(f"Log-odds shift: {result.log_odds_shift:+.3f}")
        typer.echo(f"Content hash: {signal.content_hash}")
        if index < len(report.results) - 1:
            typer.echo("")


@app.command()
def predict(
    ctx: typer.Context,
    fixtures: Annotated[
        Path | None,
        typer.Option(
            "--fixtures",
            help="CSV or JSON fixture list with date,league,home_team,away_team.",
        ),
    ] = None,
    missing_elo: Annotated[
        str,
        typer.Option(
            "--missing-elo",
            help="Missing-rating policy: provisional (default) or skip.",
        ),
    ] = "provisional",
) -> None:
    """Produce a ranked, persisted prediction sheet for upcoming fixtures."""
    context = _context(ctx)
    if fixtures is None:
        raise _fail("provide --fixtures PATH to a .csv or .json fixture list")
    try:
        policy = MissingEloPolicy(missing_elo.strip().lower())
    except ValueError as exc:
        raise _fail(
            f"invalid --missing-elo {missing_elo!r}; choose 'provisional' or 'skip'"
        ) from exc
    try:
        report = build_predict_use_case(context, fixtures_path=fixtures).run(
            PredictConfig(missing_elo=policy)
        )
    except (ApplicationError, DomainError, OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _render_predict_report(report)


def _render_predict_report(report: PredictReport) -> None:
    sheet = report.sheet
    typer.echo(
        f"Prediction sheet: {len(sheet.predictions)} prediction(s), {len(sheet.skipped)} skipped"
    )
    typer.echo(
        f"Model: run={sheet.model_run_id}, kind={sheet.model_kind}, "
        f"calibration={sheet.model_calibration}, git={sheet.model_git_sha}"
    )
    typer.echo(
        f"Tier thresholds: HIGH >= {sheet.tier_high_min:.2f}, "
        f"MEDIUM >= {sheet.tier_medium_min:.2f}, LOW below"
    )
    typer.echo(
        f"Adjustment: shift = clip({sheet.log_odds_per_point:g} * "
        f"(home_score - away_score), +/-{sheet.max_log_odds_shift:g}) log-odds"
    )
    if sheet.predictions:
        typer.echo("")
        typer.echo("Ranked predictions:")
        for prediction in sheet.predictions:
            fixture = prediction.fixture
            base = prediction.base_probabilities
            final = prediction.final_probabilities
            signal = prediction.context_signal
            top = max(final.as_tuple())
            provisional = " PROVISIONAL" if prediction.provisional else ""
            typer.echo(
                f"  {prediction.rank:>2}. {fixture.fixture_date.isoformat()} "
                f"{fixture.league_code:<4} {fixture.home_team} vs {fixture.away_team} "
                f"-> {prediction.predicted_outcome.value.upper()} "
                f"[{prediction.confidence_tier.value}] max={top:.3f}{provisional}"
            )
            typer.echo(f"      base H/D/A: {base.home:.3f} / {base.draw:.3f} / {base.away:.3f}")
            typer.echo(f"      final H/D/A: {final.home:.3f} / {final.draw:.3f} / {final.away:.3f}")
            cache_status = "hit" if prediction.context_cache_hit else "miss"
            typer.echo(
                f"      context: home={signal.home_score:+d}, away={signal.away_score:+d}, "
                f"shift={prediction.log_odds_shift:+.3f}, source={signal.source}, "
                f"model={signal.model}, cache={cache_status}"
            )
            if prediction.provisional:
                typer.echo(
                    f"      provisional reasons: {', '.join(prediction.provisional_reasons)}"
                )
            typer.echo(f"      Reasoning: {signal.reasoning}")
            typer.echo(f"      What would change this: {prediction.what_would_change_this}")
    else:
        typer.echo("")
        typer.echo("No predictions produced.")
    if sheet.skipped:
        typer.echo("")
        typer.echo("Skipped fixtures:")
        for skipped in sheet.skipped:
            fixture = skipped.fixture
            typer.echo(
                f"  {fixture.fixture_date.isoformat()} {fixture.league_code} "
                f"{fixture.home_team} vs {fixture.away_team}: {skipped.reason}"
            )
    typer.echo("")
    typer.echo(f"JSON report: {report.json_path}")
    typer.echo(f"CSV report: {report.csv_path}")
    typer.echo(f"Persisted {len(sheet.predictions)} prediction(s) in predictions table.")


@app.command()
def backtest(ctx: typer.Context) -> None:
    """Run the out-of-sample backtest and write reports (Phase 6)."""
    _context(ctx)
    raise _not_implemented("backtest", phase=6)


@app.command()
def version() -> None:
    """Print the installed match-engine version."""
    typer.echo(f"match-engine {package_version('match-engine')}")
