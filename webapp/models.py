from __future__ import annotations

"""
Live model discovery for the console's provider selectors.

Design notes
------------
* ``GET /api/models?provider=<id>`` is a cheap, read-only listing so the
  console can offer the models a saved key can actually reach — the user
  can always type an id manually instead.
* Key resolution mirrors evaluation exactly: the requesting user's stored
  key first, then the server environment variable. Key values are never
  echoed, logged or embedded in error text.
* Each provider is queried with urllib (timeout 15 s, explicit
  User-Agent — some providers reject the default Python-urllib UA with
  HTTP 403 via Cloudflare).
* Results are cached per (provider, sha256(key)[:16]) for 300 s in a
  module dict guarded by a lock; ``refresh=1`` bypasses the cache.
* Failures map to short, safe messages — never tracebacks, never keys.
* ``_fetch`` is an injectable seam (same testing style as the db / keys
  fakes) so the test suite can exercise every branch without sockets.
"""

import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from webapp import db, keys

USER_AGENT = "oiml-m9-research-client/1.0"
FETCH_TIMEOUT_SECONDS = 15
CACHE_TTL_SECONDS = 300

# Model-list endpoints (chat-completions hosts expose /models siblings;
# Gemini uses its REST list endpoint with the key as a query parameter).
PROVIDER_MODEL_URLS = {
    "groq": "https://api.groq.com/openai/v1/models",
    "cerebras": "https://api.cerebras.ai/v1/models",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
}

# Groq lists utility models (speech, safety, embeddings) alongside chat
# models; only chat models are selectable for the reasoning pipeline.
GROQ_EXCLUDED_SUBSTRINGS = (
    "whisper",
    "tts",
    "orpheus",
    "prompt-guard",
    "embed",
    "safeguard",
)

NO_KEY_MESSAGE = "No API key available for {provider}. Save one in Settings."
REJECTED_KEY_MESSAGE = (
    "The saved key was rejected by {provider}. Check it in Settings."
)
UNREACHABLE_MESSAGE = "Provider unreachable — try again."
GENERIC_MESSAGE = "Could not load the model list — try again."


class ModelsError(Exception):
    """A user-facing model-listing error (safe message, HTTP status)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class _ProviderHTTPError(Exception):
    """The provider answered with a non-2xx status (code only — no body)."""

    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class _ProviderUnreachable(Exception):
    """DNS failure, refused connection, timeout, TLS problem."""


# Injectable HTTP seam: _fetch(url, headers) -> parsed JSON body.
FetchFn = Callable[[str, dict[str, str]], Any]


def _fetch(url: str, headers: dict[str, str]) -> Any:
    """Real urllib GET (15 s timeout, explicit User-Agent)."""

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Never surface the provider body: it is untrusted text and the
        # request URL may carry the key (Gemini query parameter).
        try:
            exc.read()
        except Exception:
            pass
        raise _ProviderHTTPError(exc.code) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise _ProviderUnreachable(f"{type(exc).__name__}") from None


# --------------------------------------------------------------------------
# Response parsers (pure)
# --------------------------------------------------------------------------


def _dedupe(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def parse_groq_models(payload: Any) -> list[str]:
    """``data[].id`` with non-chat models filtered out by id substring."""

    if not isinstance(payload, dict):
        return []
    entries = payload.get("data") or []
    if not isinstance(entries, list):
        return []
    ids: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        lowered = model_id.lower()
        if any(bad in lowered for bad in GROQ_EXCLUDED_SUBSTRINGS):
            continue
        ids.append(model_id)
    return _dedupe(ids)


def parse_cerebras_models(payload: Any) -> list[str]:
    """``data[].id`` verbatim (no filtering)."""

    if not isinstance(payload, dict):
        return []
    entries = payload.get("data") or []
    if not isinstance(entries, list):
        return []
    ids: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if isinstance(model_id, str) and model_id:
            ids.append(model_id)
    return _dedupe(ids)


def parse_gemini_models(payload: Any) -> list[str]:
    """``models[].name`` → strip ``models/`` prefix, keep gemini models
    that support ``generateContent`` (when the field is present)."""

    if not isinstance(payload, dict):
        return []
    entries = payload.get("models") or []
    if not isinstance(entries, list):
        return []
    ids: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        model_id = name[len("models/"):] if name.startswith("models/") else name
        if "gemini" not in model_id.lower():
            continue
        methods = entry.get("supportedGenerationMethods")
        if methods is not None:
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
        ids.append(model_id)
    return _dedupe(ids)


_PARSERS = {
    "groq": parse_groq_models,
    "cerebras": parse_cerebras_models,
    "gemini": parse_gemini_models,
}


# --------------------------------------------------------------------------
# Cache: (provider, sha256(key)[:16]) → (stored_at, [model ids])
# --------------------------------------------------------------------------

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, list[str]]] = {}


def _cache_key(provider: str, api_key: str) -> str:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return f"{provider}:{digest}"


def reset_cache() -> None:
    """Test hook: drop cached listings."""

    with _CACHE_LOCK:
        _CACHE.clear()


# --------------------------------------------------------------------------
# Listing
# --------------------------------------------------------------------------


def _request_for(provider: str, api_key: str) -> tuple[str, dict[str, str]]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    if provider == "gemini":
        # Gemini REST auth is a query parameter, not a bearer header.
        url = PROVIDER_MODEL_URLS["gemini"] + "?key=" + urllib.parse.quote(api_key, safe="")
        return url, headers
    headers["Authorization"] = f"Bearer {api_key}"
    return PROVIDER_MODEL_URLS[provider], headers


def list_models(
    provider: Any,
    user: dict[str, Any] | None = None,
    refresh: bool = False,
    fetch: FetchFn | None = None,
) -> dict[str, Any]:
    """Model ids for a provider, resolved with the caller's credentials.

    Returns ``{"ok": True, "provider", "models", "source"}`` or raises
    ``ModelsError`` with a short, safe, user-facing message.
    """

    if provider == "stub":
        return {"ok": True, "provider": "stub", "models": ["offline-stub"], "source": None}

    if provider not in _PARSERS:
        raise ModelsError(
            f"Unknown provider '{provider}'. Available: stub, "
            + ", ".join(_PARSERS)
            + ".",
            400,
        )

    # Same resolution order as evaluation: user key > env var.
    api_key: str | None = None
    source: str | None = None
    try:
        api_key, source = keys.resolve_key(user, provider)
    except db.DbUnavailable:
        api_key = None
    if not api_key:
        raise ModelsError(NO_KEY_MESSAGE.format(provider=provider), 400)

    cache_key = _cache_key(provider, api_key)
    if not refresh:
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit is not None and (time.time() - hit[0]) < CACHE_TTL_SECONDS:
                return {
                    "ok": True,
                    "provider": provider,
                    "models": list(hit[1]),
                    "source": source,
                }

    fetcher = fetch if fetch is not None else _fetch
    url, headers = _request_for(provider, api_key)
    try:
        payload = fetcher(url, headers)
        model_ids = _PARSERS[provider](payload)
    except _ProviderHTTPError as exc:
        if exc.status in (401, 403):
            raise ModelsError(
                REJECTED_KEY_MESSAGE.format(provider=provider), 400
            ) from None
        raise ModelsError(UNREACHABLE_MESSAGE, 502) from None
    except _ProviderUnreachable:
        raise ModelsError(UNREACHABLE_MESSAGE, 502) from None
    except ModelsError:
        raise
    except Exception:
        raise ModelsError(GENERIC_MESSAGE, 500) from None

    with _CACHE_LOCK:
        _CACHE[cache_key] = (time.time(), model_ids)
    return {
        "ok": True,
        "provider": provider,
        "models": list(model_ids),
        "source": source,
    }


def validate_key(
    provider: str,
    api_key: str | None,
    fetch: FetchFn | None = None,
) -> dict[str, Any]:
    """
    Validate a CANDIDATE API key against its provider (save-time check).

    Unlike list_models (which resolves the stored key), this function
    checks a specific key value so a typo'd or revoked key is rejected
    in Settings BEFORE it can break an evaluation.

    Returns ``{"ok": True, "provider", "model_count"}`` or raises
    ``ModelsError`` with a short, safe, user-facing message.
    """

    if provider == "stub":
        return {"ok": True, "provider": "stub", "model_count": 1}

    if provider not in _PARSERS:
        raise ModelsError(
            f"Unknown provider '{provider}'. Available: stub, "
            + ", ".join(_PARSERS)
            + ".",
            400,
        )

    key = (api_key or "").strip()
    if not key:
        raise ModelsError("The key is empty.", 400)

    fetcher = fetch if fetch is not None else _fetch
    url, headers = _request_for(provider, key)
    try:
        payload = fetcher(url, headers)
        model_ids = _PARSERS[provider](payload)
    except _ProviderHTTPError as exc:
        # Gemini answers an invalid key on the models endpoint with
        # 400 ("API key not valid"), not 401/403.
        rejected = exc.status in (401, 403) or (
            provider == "gemini" and exc.status == 400
        )
        if rejected:
            raise ModelsError(
                REJECTED_KEY_MESSAGE.format(provider=provider), 400
            ) from None
        raise ModelsError(UNREACHABLE_MESSAGE, 502) from None
    except _ProviderUnreachable:
        raise ModelsError(UNREACHABLE_MESSAGE, 502) from None
    except ModelsError:
        raise
    except Exception:
        raise ModelsError(GENERIC_MESSAGE, 500) from None

    return {"ok": True, "provider": provider, "model_count": len(model_ids)}
