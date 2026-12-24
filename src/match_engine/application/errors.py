"""Expected, user-actionable failures raised by the application layer."""


class ApplicationError(Exception):
    """Base class for errors a CLI user can act on."""


class SourceError(ApplicationError):
    """The external data source could not be fetched."""


class ParseError(ApplicationError):
    """A source file could not be parsed into domain objects."""


class SelectionError(ApplicationError):
    """The requested leagues or seasons are not present in the configuration."""


class DataNotIngestedError(ApplicationError):
    """An operation needs stored matches, but the database has none yet."""


class RatingsNotComputedError(ApplicationError):
    """An operation needs Elo snapshots that have not been computed for all matches."""


class TrainingDataError(ApplicationError):
    """Stored data cannot support walk-forward training (e.g. too few seasons)."""


class ModelNotTrainedError(ApplicationError):
    """No saved model run exists yet for evaluation or prediction."""


class ModelArtifactError(ApplicationError):
    """A saved model run's artifact is missing, unreadable, or inconsistent."""


class LlmRequestError(ApplicationError):
    """An LLM provider request failed or returned an unusable envelope."""


class InvalidContextResponseError(ApplicationError):
    """An LLM response was not valid schema-constrained JSON after retry."""


class UnknownLlmProviderError(ApplicationError):
    """The configured LLM provider name has no registered adapter."""


class FixtureInputError(ApplicationError):
    """A fixture input file is missing, malformed, or contains no fixtures."""


class UnknownLeagueError(ApplicationError):
    """A fixture refers to a league with no stored matches."""


class BacktestReproductionError(ApplicationError):
    """Reconstructed Phase 3 fold metrics do not match the saved model metadata."""
