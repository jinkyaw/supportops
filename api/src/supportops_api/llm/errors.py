"""Typed errors: the caller can tell failures apart without knowing the vendor.

Each adapter translates its SDK's exceptions into these. The retry layer and
the route only ever see these classes, so swapping providers changes nothing
upstream.

    LLMError
    ├── LLMTimeoutError     retryable  (connect/read timeout, connection drop)
    ├── LLMRateLimitError   retryable  (429; may carry retry_after seconds)
    ├── LLMServerError      retryable  (5xx: provider overloaded or broken)
    └── LLMClientError      NOT retryable (400/401/403/404: our request is wrong;
                                           retrying sends the same bad request)
"""


class LLMError(Exception):
    """Base class: catch this to handle any LLM failure (e.g. fall back)."""

    retryable: bool = False


class LLMTimeoutError(LLMError):
    retryable = True


class LLMRateLimitError(LLMError):
    retryable = True

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        # Seconds the provider asked us to wait (Retry-After header), if any.
        self.retry_after = retry_after


class LLMServerError(LLMError):
    retryable = True


class LLMClientError(LLMError):
    retryable = False
