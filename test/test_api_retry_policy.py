"""
M9 — Bounded API Retry Policy Tests.

Covers the rate-limit / API-safety requirements:

    M. API 429 retry is bounded (attempt count + delay caps, server
       retryAfter respected, exponential backoff);
    N. quota exhaustion terminates cleanly (typed error, no retries,
       no unbounded sleeping).

Also covers permanent-error handling and policy construction from
experiment configuration.
"""

import pytest

from llm.api_retry import (
    APIErrorKind,
    PermanentAPIError,
    QuotaExhaustedError,
    RetryBudgetExhaustedError,
    RetryPolicy,
    classify_api_error,
    execute_with_retry,
    parse_retry_after,
)


def _rate_limit_error(retry_after=None):
    message = "429 RESOURCE_EXHAUSTED quota exceeded"
    if retry_after is not None:
        message += f" Please retry in {retry_after}s"
    return RuntimeError(message)


def _daily_quota_error():
    return RuntimeError(
        "429 RESOURCE_EXHAUSTED. GenerateRequestsPerDayPerProjectPerModel "
        "free-tier daily quota exceeded."
    )


def _permanent_error():
    return RuntimeError("404 model gemini-x not found")


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


def test_transient_rate_limit_is_classified():
    assert classify_api_error(_rate_limit_error()) == APIErrorKind.TRANSIENT_RATE_LIMIT


def test_daily_quota_is_classified_as_exhausted():
    assert classify_api_error(_daily_quota_error()) == APIErrorKind.QUOTA_EXHAUSTED


def test_per_minute_marker_takes_precedence_over_daily_text():
    # Google per-minute rate-limit messages can mention daily quotas in
    # surrounding guidance text; the named per-minute limit wins and the
    # error is transient (bounded backoff), not a clean termination.
    message = RuntimeError(
        "429 RESOURCE_EXHAUSTED. GenerateRequestsPerMinutePerModelPerProject "
        "free tier limit exceeded. Daily quota resets at 12:00 AM Pacific. "
        "Please retry in 34s."
    )
    assert classify_api_error(message) == APIErrorKind.TRANSIENT_RATE_LIMIT


def test_permanent_error_is_classified():
    assert classify_api_error(_permanent_error()) == APIErrorKind.PERMANENT
    assert classify_api_error(RuntimeError("401 unauthorized")) == APIErrorKind.PERMANENT
    assert classify_api_error(RuntimeError("400 invalid argument")) == APIErrorKind.PERMANENT


def test_unknown_error_is_never_retried():
    # Unknown errors classify as permanent: record + terminate is safer
    # than looping.
    assert classify_api_error(RuntimeError("mystery failure")) == APIErrorKind.PERMANENT


def test_retry_after_is_parsed():
    assert parse_retry_after(str(_rate_limit_error(57.85))) == 57.85
    assert parse_retry_after("no hint here") is None


# ---------------------------------------------------------------------------
# Test M: transient 429 retry is bounded
# ---------------------------------------------------------------------------


def test_transient_error_retries_are_bounded():
    attempts = []
    sleeps = []

    def operation():
        attempts.append(1)
        raise _rate_limit_error()

    policy = RetryPolicy(
        max_attempts=4,
        base_delay_seconds=1.0,
        backoff_factor=2.0,
        max_delay_seconds=8.0,
    )

    with pytest.raises(RetryBudgetExhaustedError):
        execute_with_retry(
            operation, policy, sleep=sleeps.append, description="test"
        )

    # Exactly max_attempts attempts — never more.
    assert len(attempts) == 4
    # Bounded exponential backoff: 1s, 2s, 4s (cap 8s not reached).
    assert sleeps == [1.0, 2.0, 4.0]


def test_retry_backoff_is_capped():
    sleeps = []

    def operation():
        raise _rate_limit_error()

    policy = RetryPolicy(
        max_attempts=5,
        base_delay_seconds=30.0,
        backoff_factor=2.0,
        max_delay_seconds=60.0,
    )

    with pytest.raises(RetryBudgetExhaustedError):
        execute_with_retry(operation, policy, sleep=sleeps.append)

    assert sleeps == [30.0, 60.0, 60.0, 60.0]


def test_server_retry_after_is_respected_up_to_cap():
    sleeps = []

    def operation():
        raise _rate_limit_error(retry_after=100.0)

    policy = RetryPolicy(
        max_attempts=2,
        base_delay_seconds=25.0,
        backoff_factor=2.0,
        max_delay_seconds=120.0,
    )

    with pytest.raises(RetryBudgetExhaustedError):
        execute_with_retry(operation, policy, sleep=sleeps.append)

    # Server hint 100s + 2s exceeds the base delay but is capped at
    # the configured maximum.
    assert sleeps == [102.0]


def test_transient_error_recovers_within_budget():
    attempts = []

    def operation():
        attempts.append(1)
        if len(attempts) < 3:
            raise _rate_limit_error()
        return "ok"

    policy = RetryPolicy(max_attempts=4, base_delay_seconds=0.01)

    result = execute_with_retry(operation, policy, sleep=lambda s: None)

    assert result == "ok"
    assert len(attempts) == 3


# ---------------------------------------------------------------------------
# Test N: quota exhaustion terminates cleanly
# ---------------------------------------------------------------------------


def test_quota_exhaustion_terminates_without_retries():
    attempts = []
    sleeps = []

    def operation():
        attempts.append(1)
        raise _daily_quota_error()

    with pytest.raises(QuotaExhaustedError, match="daily quota exhausted"):
        execute_with_retry(
            operation,
            RetryPolicy(max_attempts=6),
            sleep=sleeps.append,
            description="test",
        )

    # Exactly one attempt: daily quota is never retried.
    assert len(attempts) == 1
    assert sleeps == []


def test_permanent_error_terminates_without_retries():
    attempts = []

    def operation():
        attempts.append(1)
        raise _permanent_error()

    with pytest.raises(PermanentAPIError, match="permanent API error"):
        execute_with_retry(
            operation, RetryPolicy(), sleep=lambda s: None, description="test"
        )

    assert len(attempts) == 1


# ---------------------------------------------------------------------------
# Policy construction and validation
# ---------------------------------------------------------------------------


def test_typed_errors_pass_through_unchanged():
    # Exceptions that are already APIRetryError subclasses must
    # propagate without re-classification or re-wrapping.
    from llm.api_retry import APIRetryError

    class TypedSignal(PermanentAPIError):
        pass

    def operation():
        raise TypedSignal("provider-specific signal")

    with pytest.raises(TypedSignal):
        execute_with_retry(operation, RetryPolicy(max_attempts=3), sleep=lambda s: None)


def test_policy_from_config_reads_all_fields():
    policy = RetryPolicy.from_config(
        {
            "max_attempts": 3,
            "base_delay_seconds": 10.0,
            "backoff_factor": 1.5,
            "max_delay_seconds": 45.0,
        }
    )

    assert policy.max_attempts == 3
    assert policy.base_delay_seconds == 10.0
    assert policy.backoff_factor == 1.5
    assert policy.max_delay_seconds == 45.0


def test_policy_from_empty_config_uses_defaults():
    policy = RetryPolicy.from_config(None)

    assert policy.max_attempts == 4
    assert policy.max_delay_seconds == 120.0


def test_policy_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(backoff_factor=0.5)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay_seconds=60.0, max_delay_seconds=30.0)


def test_policy_roundtrip_via_to_config():
    original = RetryPolicy(max_attempts=7, base_delay_seconds=5.0)
    restored = RetryPolicy.from_config(original.to_config())

    assert restored == original


# ---------------------------------------------------------------------------
# Integration: transports use the policy (no network)
# ---------------------------------------------------------------------------


def test_gemini_transport_propagates_quota_error_cleanly():
    from llm.gemini_transport import GeminiTransport

    class FailingClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise _daily_quota_error()

    transport = GeminiTransport(
        client=FailingClient(),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.01),
    )

    with pytest.raises(QuotaExhaustedError):
        transport.generate("Return structured JSON.")


def test_gemini_transport_bounded_transient_retry():
    from llm.gemini_transport import GeminiTransport

    attempts = []

    class FlakyClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                attempts.append(1)
                raise _rate_limit_error()

    transport = GeminiTransport(
        client=FlakyClient(),
        retry_policy=RetryPolicy(
            max_attempts=3,
            base_delay_seconds=0.01,
            backoff_factor=2.0,
            max_delay_seconds=0.05,
        ),
    )

    import llm.api_retry as api_retry

    original_sleep = api_retry.time.sleep
    slept = []
    api_retry.time.sleep = lambda s: slept.append(s)
    try:
        with pytest.raises(RetryBudgetExhaustedError):
            transport.generate("Return structured JSON.")
    finally:
        api_retry.time.sleep = original_sleep

    assert len(attempts) == 3
    assert len(slept) == 2
