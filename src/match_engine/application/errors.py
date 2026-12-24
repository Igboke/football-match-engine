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
