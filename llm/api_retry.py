from __future__ import annotations

"""
M9 — Bounded, Provider-Neutral API Retry Policy.

Replaces the four duplicated unbounded-ish retry loops (Gemini
transport, Gemini action proposal, System B, System C) with one
explicit, configurable, bounded policy.

Error classes:

    transient rate limit
        HTTP 429 / RESOURCE_EXHAUSTED / rate-limit / temporarily
        unavailable conditions that server retry hints suggest are
        recoverable.
        -> bounded exponential backoff, limited attempt count.

    daily quota exhaustion / non-recoverable quota condition
        RESOURCE_EXHAUSTED variants whose message identifies a daily
        or billing quota ("per day", "daily", "PerDay",
        "ShareTierRequestsPerDay", ...).
        -> NO retries; raise QuotaExhaustedError so the experiment
           terminates cleanly.

    permanent API error
        400/401/403/404, model-not-found, invalid argument, unknown
        errors.
        -> NO retries; raise PermanentAPIError and let the experiment
           record the failure and terminate.

There is intentionally no unbounded retry path anywhere in this
module.
"""

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class APIErrorKind(str, Enum):
    TRANSIENT_RATE_LIMIT = "transient_rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    PERMANENT = "permanent"


class APIRetryError(RuntimeError):
    """Base error for bounded API retry failures."""


class QuotaExhaustedError(APIRetryError):
    """Daily/billing quota exhausted. The run must terminate cleanly."""


class PermanentAPIError(APIRetryError):
    """Non-retryable API error (auth, not-found, invalid, unknown)."""


class RetryBudgetExhaustedError(APIRetryError):
    """Transient retries exhausted the bounded attempt budget."""


# Messages are normalized (underscores removed, lowercased) before
# matching so SDK spellings like "PerDay" and "per day" both match.
_DAILY_QUOTA_MARKERS = (
    "per day",
    "perday",
    "daily",
    "billing",
)

_TRANSIENT_MARKERS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "rate limit",
    "ratelimit",
    "quota",
    "unavailable",
    "overloaded",
    "500",
    "503",
    "timeout",
    "timed out",
    "deadline",
)

_PERMANENT_MARKERS = (
    "not found",
    "404",
    "400",
    "401",
    "403",
    "permission",
    "unauthenticated",
    "invalid argument",
    "invalidargument",
    "api key",
    "api key not valid",
)

_RETRY_AFTER_PATTERN = re.compile(r"retry in (\d+(?:\.\d+)?)s")


def _normalize_message(message: str) -> str:
    return message.replace("_", " ").lower()


def classify_api_error(exc: BaseException | str) -> APIErrorKind:
    """
    Deterministically classify an API error by its message.
    """

    message = _normalize_message(str(exc))

    is_quotaish = any(
        marker in message
        for marker in ("429", "resource_exhausted", "resource exhausted", "quota", "rate limit", "ratelimit")
    )

    # Per-minute markers take precedence over daily markers: Google's
    # per-minute rate-limit messages often also mention daily quotas in
    # surrounding guidance text. A message naming a per-minute limit is
    # transient; only messages whose quota reference is genuinely daily
    # terminate the experiment.
    if is_quotaish and any(
        marker in message for marker in ("per minute", "perminute", "rpm")
    ):
        return APIErrorKind.TRANSIENT_RATE_LIMIT

    if is_quotaish and any(marker in message for marker in _DAILY_QUOTA_MARKERS):
        return APIErrorKind.QUOTA_EXHAUSTED

    if any(marker in message for marker in _TRANSIENT_MARKERS):
        return APIErrorKind.TRANSIENT_RATE_LIMIT

    if any(marker in message for marker in _PERMANENT_MARKERS):
        return APIErrorKind.PERMANENT

    # Unknown errors are never retried: for a research experiment,
    # recording the failure and terminating is safer than looping.
    return APIErrorKind.PERMANENT


def parse_retry_after(message: str) -> float | None:
    """
    Parse a server-provided retry hint such as "Please retry in 57.85s".
    """

    match = _RETRY_AFTER_PATTERN.search(message)
    if match:
        return float(match.group(1))
    return None


@dataclass(frozen=True)
class RetryPolicy:
    """
    Bounded exponential-backoff retry policy.
    """

    max_attempts: int = 4
    base_delay_seconds: float = 25.0
    backoff_factor: float = 2.0
    max_delay_seconds: float = 120.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be >= 0")
        if self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must be >= 1.0")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds")

    def delay_seconds(
        self,
        attempt: int,
        server_retry_after: float | None = None,
    ) -> float:
        """
        Delay before the given attempt number (1-based, i.e. the sleep
        after attempt N fails and before attempt N+1 starts).
        """

        exponent = max(attempt - 1, 0)
        delay = min(
            self.base_delay_seconds * (self.backoff_factor ** exponent),
            self.max_delay_seconds,
        )
        if server_retry_after is not None:
            delay = max(delay, min(server_retry_after + 2.0, self.max_delay_seconds))
        return delay

    @classmethod
    def from_config(cls, mapping: dict[str, Any] | None) -> "RetryPolicy":
        """
        Build a policy from an experiment-config dictionary, falling
        back to defaults for missing keys.
        """

        if not mapping:
            return cls()

        known = {
            "max_attempts",
            "base_delay_seconds",
            "backoff_factor",
            "max_delay_seconds",
        }
        values = {
            key: mapping[key]
            for key in known
            if key in mapping and mapping[key] is not None
        }
        return cls(**values)

    def to_config(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "base_delay_seconds": self.base_delay_seconds,
            "backoff_factor": self.backoff_factor,
            "max_delay_seconds": self.max_delay_seconds,
        }


def execute_with_retry(
    operation: Callable[[], Any],
    policy: RetryPolicy | None = None,
    *,
    sleep: Callable[[float], None] | None = None,
    description: str = "API request",
) -> Any:
    """
    Execute an operation under the bounded retry policy.

    - transient errors: bounded exponential backoff, at most
      policy.max_attempts total attempts;
    - quota exhaustion: raises QuotaExhaustedError immediately;
    - permanent errors: raises PermanentAPIError immediately;
    - exhausted transient budget: raises RetryBudgetExhaustedError.

    This function never retries without bound.
    """

    active_policy = policy if policy is not None else RetryPolicy()
    sleep_fn = sleep if sleep is not None else time.sleep

    last_exc: BaseException | None = None

    for attempt in range(1, active_policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            # Already-typed APIRetryError subclasses (quota exhausted,
            # permanent, budget exhausted, provider ladder signals)
            # propagate unchanged — never re-classified or re-wrapped.
            if isinstance(exc, APIRetryError):
                raise

            kind = classify_api_error(exc)

            if kind == APIErrorKind.QUOTA_EXHAUSTED:
                raise QuotaExhaustedError(
                    f"{description}: daily quota exhausted "
                    f"({type(exc).__name__})."
                ) from exc

            if kind == APIErrorKind.PERMANENT:
                raise PermanentAPIError(
                    f"{description}: permanent API error "
                    f"({type(exc).__name__}: {exc})."
                ) from exc

            last_exc = exc

            if attempt >= active_policy.max_attempts:
                break

            delay = active_policy.delay_seconds(
                attempt,
                parse_retry_after(str(exc)),
            )
            sleep_fn(delay)

    raise RetryBudgetExhaustedError(
        f"{description}: transient retry budget exhausted after "
        f"{active_policy.max_attempts} attempts."
    ) from last_exc


__all__ = [
    "APIErrorKind",
    "APIRetryError",
    "QuotaExhaustedError",
    "PermanentAPIError",
    "RetryBudgetExhaustedError",
    "RetryPolicy",
    "classify_api_error",
    "parse_retry_after",
    "execute_with_retry",
]
