"""Domain-layer exceptions for invalid values."""


class DomainError(Exception):
    """Base class for invalid domain values."""


class InvalidMatchError(DomainError):
    """A match value object violates a domain invariant."""


class InvalidOddsError(DomainError):
    """Odds must be finite decimals greater than 1.0 (or missing)."""


class InvalidEloConfigError(DomainError):
    """An Elo configuration parameter is outside its valid range."""


class InvalidProbabilityError(DomainError):
    """A probability triple is not finite, non-negative, and normalized."""


class InvalidFeatureConfigError(DomainError):
    """A feature-building configuration parameter is invalid."""


class UnknownFeatureError(DomainError):
    """A feature name is not part of the feature schema."""


class MissingEloSnapshotError(DomainError):
    """A match is missing home/away Elo snapshots required for features."""


class InvalidFixtureError(DomainError):
    """A fixture description violates a domain invariant."""


class InvalidNewsItemError(DomainError):
    """A news item has missing or malformed fields."""


class InvalidContextSignalError(DomainError):
    """A context signal has out-of-range scores or invalid metadata."""


class InvalidAdjustmentConfigError(DomainError):
    """The bounded context-adjustment configuration is invalid."""


class InvalidPredictionError(DomainError):
    """A prediction record violates a domain invariant."""
