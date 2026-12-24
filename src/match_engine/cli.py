"""Command-line entry point.

Thin delivery layer: parse arguments, invoke one wired use case, render the
result. Business logic, SQL, and HTTP belong in the layers below.
"""

from dataclasses import replace
from importlib.metadata import version as package_version
from typing import Annotated

import typer

from match_engine.application.errors import ApplicationError
from match_engine.application.use_cases.compute_ratings import ComputeRatingsReport
from match_engine.application.use_cases.ingest import IngestReport, OutcomeStatus
from match_engine.composition import (
    AppContext,
    build_context,
    build_db_info_use_case,
    build_ingest_use_case,
    build_ratings_use_case,
)
from match_engine.config.settings import get_settings
from match_engine.domain.elo import EloConfig, TeamRating
from match_engine.domain.errors import DomainError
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
def train(ctx: typer.Context) -> None:
    """Train walk-forward models and report calibration (Phase 3)."""
    _context(ctx)
    raise _not_implemented("train", phase=3)


@app.command()
def context(ctx: typer.Context) -> None:
    """Fetch news and produce a context signal for fixtures (Phase 4)."""
    _context(ctx)
    raise _not_implemented("context", phase=4)


@app.command()
def predict(ctx: typer.Context) -> None:
    """Produce a ranked prediction sheet for upcoming fixtures (Phase 5)."""
    _context(ctx)
    raise _not_implemented("predict", phase=5)


@app.command()
def backtest(ctx: typer.Context) -> None:
    """Run the out-of-sample backtest and write reports (Phase 6)."""
    _context(ctx)
    raise _not_implemented("backtest", phase=6)


@app.command()
def version() -> None:
    """Print the installed match-engine version."""
    typer.echo(f"match-engine {package_version('match-engine')}")
