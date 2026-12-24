"""Command-line entry point.

Thin delivery layer: parse arguments, invoke one wired use case, render the
result. Business logic, SQL, and HTTP belong in the layers below.
"""

from importlib.metadata import version as package_version
from typing import Annotated

import typer

from match_engine.composition import AppContext, build_context
from match_engine.config.settings import get_settings
from match_engine.logging_setup import configure_logging

app = typer.Typer(
    name="match-engine",
    help="Football match prediction system: ingest, rate, model, predict, backtest.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

_NOT_IMPLEMENTED_EXIT_CODE = 2


def _context(ctx: typer.Context) -> AppContext:
    context: AppContext = ctx.obj
    return context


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
def ingest(ctx: typer.Context) -> None:
    """Download source files and load matches into SQLite (Phase 1)."""
    _context(ctx)
    raise _not_implemented("ingest", phase=1)


@app.command(name="db-info")
def db_info(ctx: typer.Context) -> None:
    """Show database location, schema version, and row counts (Phase 1)."""
    _context(ctx)
    raise _not_implemented("db-info", phase=1)


@app.command()
def ratings(ctx: typer.Context) -> None:
    """Compute Elo ratings and store pre-match snapshots (Phase 2)."""
    _context(ctx)
    raise _not_implemented("ratings", phase=2)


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
