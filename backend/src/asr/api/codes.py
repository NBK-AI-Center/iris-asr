"""Error codes every route shares. A code is part of the API contract.

A code is `domain.REASON` (Google AIP-193). Once published, it is never renamed or
removed: clients act on it.
"""

from typing import ClassVar


class DomainError(Exception):
    """A refusal the client can act on. The handler turns it into Problem Details."""

    status: ClassVar[int]
    code: ClassVar[str]

    def __init__(self, **params: str) -> None:
        super().__init__(self.code)
        # Values that explain the refusal, such as a limit. Never personal data or
        # secrets.
        self.params = params


class InvalidRequest(DomainError):
    """Fields, headers or query parameters break the contract; `errors` lists them."""

    status = 400
    code = "common.VALIDATION"


class BadRequest(DomainError):
    """The body is not a form the route can read: not multipart, a second file, too
    many fields, or a field over its size."""

    status = 400
    code = "common.BAD_REQUEST"


class Unauthenticated(DomainError):
    """No valid token or key."""

    status = 401
    code = "common.UNAUTHENTICATED"


class Forbidden(DomainError):
    """The token is valid, but its roles do not allow this route."""

    status = 403
    code = "common.FORBIDDEN"


class TimedOut(DomainError):
    """The request body stopped coming before its end."""

    status = 408
    code = "common.REQUEST_TIMEOUT"


class TooLarge(DomainError):
    """The request body is over the limit."""

    status = 413
    code = "common.CONTENT_TOO_LARGE"


class Overloaded(DomainError):
    """The process serves its limit of requests."""

    status = 503
    code = "common.OVERLOADED"


class Unavailable(DomainError):
    """The model is not ready, or the identity service did not answer in time."""

    status = 503
    code = "common.UNAVAILABLE"


class InternalError(DomainError):
    """An unexpected failure. The log gets its type and place; the answer, nothing."""

    status = 500
    code = "common.INTERNAL"
