"""Domain-level exceptions independent of HTTP or storage libraries."""


class DomainError(Exception):
    """Base exception for business-rule violations."""


class EntityNotFoundError(DomainError):
    """Raised when a requested domain entity does not exist."""


class DuplicateEntityError(DomainError):
    """Raised when attempting to create an entity that already exists."""


class InvalidStateTransitionError(DomainError):
    """Raised when an entity lifecycle state transition is not permitted."""
