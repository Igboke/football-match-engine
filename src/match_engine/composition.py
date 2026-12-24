"""Composition root: the only module that chooses concrete adapters.

``cli.py`` calls builders defined here; builders read typed settings and inject
adapters into use cases. Adapters and use-case builders are added as their
phases land (Phase 1 onward).
"""

from dataclasses import dataclass

from match_engine.config.settings import Settings, get_settings


@dataclass(frozen=True, slots=True)
class AppContext:
    """Everything a CLI command needs, wired and ready."""

    settings: Settings


def build_context(settings: Settings | None = None) -> AppContext:
    """Build the application context from settings."""
    return AppContext(settings=settings or get_settings())
