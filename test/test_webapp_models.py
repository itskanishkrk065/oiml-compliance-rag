"""Tests for live model discovery (webapp/models.py + /api/models).

No sockets: the HTTP layer is faked through the captured-response
harness (same style as test_webapp_keys.py), provider responses are
faked through the injectable ``_fetch`` seam, and the cloud database is
faked through the dict-backed ``db._execute`` stand-in so user-key
resolution can be exercised without a real database.
"""

from __future__ import annotations

import io
import json
import re
import sys
import uuid as uuidlib
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp import auth, backend, db, keys, models  # noqa: E402

FAKE_URL = "postgresql://fakeuser:fakepass@fake.invalid/db"

_MARKER_RE = re.compile(r"/\* q:(\w+) \*/")


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeDb:
    """Dict-backed stand-in for db._execute implementing the SQL ops used."""

    def __init__(self):
        self.users: dict[str, dict] = {}          # email → row
        self.sessions: dict[str, dict] = {}       # token → row
        self.keys: dict[tuple, dict] = {}         # (user_id, provider) → row
        self._tick = 0

    def _now(self) -> datetime:
        self._tick += 1
        return datetime.now(timezone.utc) + timedelta(microseconds=self._tick)

    def execute(self, sql, params=None):
        params = tuple(params or ())
        match = _MARKER_RE.search(sql)
        name = match.group(1) if match else ""
        handler = getattr(self, f"_{name}", None) if name else None
        if handler is None:
            return []  # DDL / unknown → no-op
        return handler(*params)

    # -- users / sessions ------------------------------------------------

    def _ping(self):
        return [{"ok": 1}]

    def _users_insert(self, email, password_hash):
        row = {"id": str(uuidlib.uuid4()), "email": email,
               "password_hash": password_hash, "created_at": self._now()}
        self.users[email] = row
        return [{"id": row["id"], "email": email, "created_at": row["created_at"]}]

    def _users_by_email(self, email):
        row = self.users.get(email)
        return [dict(row)] if row else []

    def _sessions_insert(self, token, user_id, expires_at):
        self.sessions[token] = {"token": token, "user_id": user_id,
                                "created_at": self._now(), "expires_at": expires_at}
        return []

    def _session_user(self, token):
        row = self.sessions.get(token)
        if row is None:
            return []
        expires = row["expires_at"]
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires <= datetime.now(timezone.utc):
            return []
        owner = next((u for u in self.users.values() if u["id"] == row["user_id"]), None)
        if owner is None:
            return []
        return [{"id": owner["id"], "email": owner["email"], "expires_at": expires}]

    def _sessions_delete(self, token):
        self.sessions.pop(token, None)
        return []

    # -- provider keys -----------------------------------------------------

    def _keys_upsert(self, user_id, provider, key_encrypted):
        row = self.keys.setdefault(
            (user_id, provider),
            {"user_id": user_id, "provider": provider},
        )
        row["key_encrypted"] = key_encrypted
        row["updated_at"] = self._now()
        return [{"provider": provider, "updated_at": row["updated_at"]}]

    def _key_by_provider(self, user_id, provider):
        row = self.keys.get((user_id, provider))
        return [dict(row)] if row else []


class CapturingFetch:
    """Fake provider HTTP: records (url, headers), replays one payload."""

    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if self.error is not None:
            raise self.error
        return self.payload


# --------------------------------------------------------------------------
# Captured-response harness for the HTTP handler (no sockets)
# --------------------------------------------------------------------------


class FakeResponse:
    def __init__(self):
        self.status = None
        self.headers: list[tuple[str, str]] = []
        self._wfile = io.BytesIO()

    def body_text(self) -> str:
        return self._wfile.getvalue().decode("utf-8")

    def json(self):
        return json.loads(self.body_text())


def request(method: str, path: str, headers: dict | None = None, body: bytes = b"") -> FakeResponse:
    handler = backend.ApiHandler.__new__(backend.ApiHandler)
    handler.path = path
    msg = Message()
    for name, value in (headers or {}).items():
        msg[name] = value
    handler.headers = msg
    handler.rfile = io.BytesIO(body)
    resp = FakeResponse()
    handler.wfile = resp._wfile
    handler.send_response = lambda code, message=None: setattr(resp, "status", code)
    handler.send_header = lambda name, value: resp.headers.append((name, value))
    handler.end_headers = lambda: None
    getattr(handler, f"do_{method}")()
    return resp


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No ambient provider keys; a clean listing cache per test."""

    for var in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    models.reset_cache()
    yield
    models.reset_cache()


@pytest.fixture()
def temp_keys_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "webapp-data"
    monkeypatch.setenv(backend.DATA_ENV_VAR, str(data_dir))
    monkeypatch.setenv(keys.DATA_ENV_VAR, str(data_dir))
    keys.reset_fernet_cache()
    yield data_dir
    keys.reset_fernet_cache()


@pytest.fixture()
def fake_db(monkeypatch):
    fake = FakeDb()
    monkeypatch.setattr(db, "_execute", fake.execute)
    monkeypatch.setattr(backend, "_db_initialized", True)
    monkeypatch.setattr(db, "resolve_connection_string", lambda: FAKE_URL)
    monkeypatch.setattr(
        db, "_connection_factory",
        lambda cs: pytest.fail("real connection attempted in test"),
    )
    db.reset_health_cache()
    yield fake
    db.reset_health_cache()


def make_user(fake_db, email="user@example.com", password="password123"):
    session = auth.signup(email, password)
    return session, {"id": session["user"]["id"], "email": session["user"]["email"]}


# --------------------------------------------------------------------------
# 1. Provider payload parsers
# --------------------------------------------------------------------------

GROQ_PAYLOAD = {
    "object": "list",
    "data": [
        {"id": "llama-3.3-70b-versatile"},
        {"id": "whisper-large-v3"},           # speech → filtered
        {"id": "playai-tts"},                 # speech → filtered
        {"id": "orpheus-1-preview"},          # speech → filtered
        {"id": "prompt-guard-1"},             # safety → filtered
        {"id": "text-embedding-ada-002"},     # embeddings → filtered
        {"id": "llama-guard-4-safeguard"},    # safety → filtered
        {"id": "llama-3.1-8b-instant"},
        {"id": "llama-3.3-70b-versatile"},    # duplicate → deduped
        {"id": "gemma2-9b-it"},
    ],
}

GEMINI_PAYLOAD = {
    "models": [
        {"name": "models/gemini-3.5-flash-lite",
         "supportedGenerationMethods": ["generateContent", "countTokens"]},
        {"name": "models/gemini-3.5-pro",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-embedding-001",
         "supportedGenerationMethods": ["embedContent", "countTokens"]},   # no generateContent
        {"name": "models/text-bison-001",
         "supportedGenerationMethods": ["generateContent"]},               # not a gemini id
        {"name": "models/gemini-2.0-flash"},                               # methods absent → kept
        {"name": "models/aqa"},                                             # not a gemini id
    ],
}

CEREBRAS_PAYLOAD = {
    "object": "list",
    "data": [
        {"id": "qwen-3.8-27b"},
        {"id": "llama-4-scout-17b"},
        {"id": "gpt-oss-120b"},
    ],
}


class TestParsers:
    def test_groq_parses_and_filters_non_chat(self):
        assert models.parse_groq_models(GROQ_PAYLOAD) == [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
        ]

    def test_groq_filter_is_case_insensitive(self):
        payload = {"data": [{"id": "Whisper-Large-V3"}, {"id": "llama-X"}]}
        assert models.parse_groq_models(payload) == ["llama-X"]

    def test_groq_tolerates_junk(self):
        assert models.parse_groq_models(None) == []
        assert models.parse_groq_models({"data": None}) == []
        assert models.parse_groq_models({"data": ["nope", 7, {"id": ""}]}) == []

    def test_gemini_filters_generate_content_and_strips_prefix(self):
        assert models.parse_gemini_models(GEMINI_PAYLOAD) == [
            "gemini-3.5-flash-lite",
            "gemini-3.5-pro",
            "gemini-2.0-flash",
        ]

    def test_gemini_dedupes(self):
        payload = {"models": [
            {"name": "models/gemini-2.0-flash"},
            {"name": "models/gemini-2.0-flash"},
        ]}
        assert models.parse_gemini_models(payload) == ["gemini-2.0-flash"]

    def test_cerebras_passthrough(self):
        assert models.parse_cerebras_models(CEREBRAS_PAYLOAD) == [
            "qwen-3.8-27b",
            "llama-4-scout-17b",
            "gpt-oss-120b",
        ]


# --------------------------------------------------------------------------
# 2. Stub + unknown providers
# --------------------------------------------------------------------------


class TestStubAndUnknown:
    def test_stub_returns_single_offline_model(self):
        out = models.list_models("stub")
        assert out["ok"] is True
        assert out["provider"] == "stub"
        assert out["models"] == ["offline-stub"]
        assert out["source"] is None

    def test_stub_never_touches_the_network(self):
        def boom(url, headers):  # pragma: no cover - must not be called
            raise AssertionError("stub must not fetch")
        out = models.list_models("stub", fetch=boom)
        assert out["models"] == ["offline-stub"]

    def test_unknown_provider_is_friendly(self):
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("openai")
        assert exc.value.status == 400
        assert "Unknown provider 'openai'" in str(exc.value)


# --------------------------------------------------------------------------
# 3. Key resolution: user key > env var (same order as evaluation)
# --------------------------------------------------------------------------


class TestKeyResolution:
    def test_user_key_beats_env_for_groq(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-from-environment")
        keys.save_key(user["id"], "groq", "gsk-from-the-user-1")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        out = models.list_models("groq", user=user, fetch=fetch)
        assert out["source"] == "user"
        assert fetch.calls[0][1]["Authorization"] == "Bearer gsk-from-the-user-1"
        assert out["models"][0] == "llama-3.3-70b-versatile"

    def test_env_key_used_when_user_has_none(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-from-environment")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        out = models.list_models("groq", user=user, fetch=fetch)
        assert out["source"] == "env"
        assert fetch.calls[0][1]["Authorization"] == "Bearer gsk-from-environment"

    def test_guest_uses_env_key(self, monkeypatch):
        monkeypatch.setenv("CEREBRAS_API_KEY", "csk-guest-env")
        fetch = CapturingFetch(CEREBRAS_PAYLOAD)
        out = models.list_models("cerebras", user=None, fetch=fetch)
        assert out["source"] == "env"
        assert out["models"] == ["qwen-3.8-27b", "llama-4-scout-17b", "gpt-oss-120b"]

    def test_gemini_key_travels_as_query_parameter(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "AIza secret/key+needs&quoting")
        fetch = CapturingFetch(GEMINI_PAYLOAD)
        out = models.list_models("gemini", user=None, fetch=fetch)
        url, headers = fetch.calls[0]
        assert url.startswith(models.PROVIDER_MODEL_URLS["gemini"] + "?key=")
        assert "Authorization" not in headers
        assert out["models"] == ["gemini-3.5-flash-lite", "gemini-3.5-pro", "gemini-2.0-flash"]

    def test_missing_key_is_a_friendly_400(self):
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("groq")
        assert exc.value.status == 400
        assert str(exc.value) == "No API key available for groq. Save one in Settings."

    def test_request_carries_explicit_user_agent(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-ua-check")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        models.list_models("groq", fetch=fetch)
        assert fetch.calls[0][1]["User-Agent"] == "oiml-m9-research-client/1.0"


# --------------------------------------------------------------------------
# 4. Error mapping (never leaks keys / tracebacks)
# --------------------------------------------------------------------------


class TestErrorMapping:
    def test_401_maps_to_rejected_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-rejected-key")
        fetch = CapturingFetch(error=models._ProviderHTTPError(401))
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("groq", fetch=fetch)
        assert exc.value.status == 400
        assert str(exc.value) == "The saved key was rejected by groq. Check it in Settings."

    def test_403_maps_to_rejected_key(self, monkeypatch):
        monkeypatch.setenv("CEREBRAS_API_KEY", "csk-rejected")
        fetch = CapturingFetch(error=models._ProviderHTTPError(403))
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("cerebras", fetch=fetch)
        assert "rejected by cerebras" in str(exc.value)

    def test_network_failure_maps_to_unreachable(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-net-down")
        fetch = CapturingFetch(error=models._ProviderUnreachable("URLError"))
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("groq", fetch=fetch)
        assert str(exc.value) == "Provider unreachable — try again."
        assert exc.value.status == 502

    def test_unexpected_failure_maps_to_generic(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-boom")
        fetch = CapturingFetch(error=RuntimeError("secret internals gsk_boom"))
        with pytest.raises(models.ModelsError) as exc:
            models.list_models("gemini", fetch=fetch)
        assert exc.value.status == 500
        assert "gsk_boom" not in str(exc.value)
        assert "RuntimeError" not in str(exc.value)

    def test_error_text_never_contains_the_key(self, monkeypatch):
        secret = "gsk_SUPERSECRET-value-99"
        monkeypatch.setenv("GROQ_API_KEY", secret)
        for error in (
            models._ProviderHTTPError(401),
            models._ProviderUnreachable("timeout"),
            RuntimeError(f"burst while holding {secret}"),
        ):
            fetch = CapturingFetch(error=error)
            with pytest.raises(models.ModelsError) as exc:
                models.list_models("groq", fetch=fetch)
            assert secret not in str(exc.value)


# --------------------------------------------------------------------------
# 5. Cache: per (provider, key hash), 300 s TTL, refresh bypass
# --------------------------------------------------------------------------


class TestCache:
    def test_second_call_hits_the_cache(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-cache-me")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        first = models.list_models("groq", fetch=fetch)
        second = models.list_models("groq", fetch=fetch)
        assert len(fetch.calls) == 1
        assert first == second

    def test_refresh_bypasses_the_cache(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-cache-me")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        models.list_models("groq", fetch=fetch)
        fetch.payload = {"data": [{"id": "brand-new-model"}]}
        stale = models.list_models("groq", fetch=fetch)
        assert stale["models"] == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]
        fresh = models.list_models("groq", refresh=True, fetch=fetch)
        assert len(fetch.calls) == 2  # initial fill + refresh bypass (stale read hit the cache)
        assert fresh["models"] == ["brand-new-model"]

    def test_cache_is_scoped_per_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-first-key")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        models.list_models("groq", fetch=fetch)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-second-key")
        models.list_models("groq", fetch=fetch)
        assert len(fetch.calls) == 2

    def test_cache_is_scoped_per_provider(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-shared-value")
        monkeypatch.setenv("CEREBRAS_API_KEY", "gsk-shared-value")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        models.list_models("groq", fetch=fetch)
        models.list_models("cerebras", fetch=fetch)
        assert len(fetch.calls) == 2

    def test_errors_are_not_cached(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-flaky")
        fetch = CapturingFetch(error=models._ProviderUnreachable("down"))
        with pytest.raises(models.ModelsError):
            models.list_models("groq", fetch=fetch)
        fetch.error = None
        fetch.payload = GROQ_PAYLOAD
        out = models.list_models("groq", fetch=fetch)
        assert out["models"][0] == "llama-3.3-70b-versatile"


# --------------------------------------------------------------------------
# 6. Endpoint wiring (captured-response harness, no sockets)
# --------------------------------------------------------------------------


class TestEndpoint:
    def test_stub_lists_the_offline_model(self):
        resp = request("GET", "/api/models?provider=stub")
        assert resp.status == 200
        assert resp.json() == {
            "ok": True,
            "provider": "stub",
            "models": ["offline-stub"],
            "default": "offline-stub",
            "source": None,
        }

    def test_live_provider_without_key_is_friendly_400(self):
        resp = request("GET", "/api/models?provider=groq")
        assert resp.status == 400
        body = resp.json()
        assert set(body.keys()) == {"ok", "error"}  # no internal fields leak
        assert body["ok"] is False
        assert body["error"] == "No API key available for groq. Save one in Settings."

    def test_groq_listing_through_the_endpoint(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_endpoint-key")
        monkeypatch.setattr(models, "_fetch", CapturingFetch(GROQ_PAYLOAD))
        resp = request("GET", "/api/models?provider=groq")
        assert resp.status == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["provider"] == "groq"
        assert body["source"] == "env"
        assert body["models"] == [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
        ]
        assert body["default"] == backend.default_model_for("groq")
        assert body["default"]
        # the key is never echoed anywhere in the response
        assert "gsk_endpoint-key" not in resp.body_text()

    def test_refresh_query_param_bypasses_the_cache(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_endpoint-cache")
        fetch = CapturingFetch(GROQ_PAYLOAD)
        monkeypatch.setattr(models, "_fetch", fetch)
        assert request("GET", "/api/models?provider=groq").status == 200
        assert request("GET", "/api/models?provider=groq").status == 200
        assert len(fetch.calls) == 1
        assert request("GET", "/api/models?provider=groq&refresh=1").status == 200
        assert len(fetch.calls) == 2

    def test_rejected_key_maps_to_friendly_400(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_endpoint-bad")
        monkeypatch.setattr(models, "_fetch", CapturingFetch(error=models._ProviderHTTPError(401)))
        resp = request("GET", "/api/models?provider=groq")
        assert resp.status == 400
        body = resp.json()
        assert body["ok"] is False
        assert body["error"] == "The saved key was rejected by groq. Check it in Settings."

    def test_unknown_provider_is_400(self):
        resp = request("GET", "/api/models?provider=nope")
        assert resp.status == 400
        assert "Unknown provider 'nope'" in resp.json()["error"]

    def test_missing_provider_param_is_400(self):
        resp = request("GET", "/api/models")
        assert resp.status == 400
        assert resp.json()["ok"] is False

    def test_user_key_resolves_through_the_endpoint(
        self, fake_db, temp_keys_dir, monkeypatch
    ):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "cerebras", "csk_USER-key-12345")
        fetch = CapturingFetch(CEREBRAS_PAYLOAD)
        monkeypatch.setattr(models, "_fetch", fetch)
        resp = request(
            "GET", "/api/models?provider=cerebras",
            headers={"Cookie": f"oiml_session={session['token']}"},
        )
        assert resp.status == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["source"] == "user"
        assert fetch.calls[0][1]["Authorization"] == "Bearer csk_USER-key-12345"
        assert body["models"][0] == "qwen-3.8-27b"


def test_validate_key_roundtrip_and_rejection():
    import webapp.models as models

    def ok_fetch(url, headers):
        return {"data": [{"id": "m1"}, {"id": "m2"}]}

    result = models.validate_key("groq", "gsk-candidate", fetch=ok_fetch)
    assert result == {"ok": True, "provider": "groq", "model_count": 2}

    def rejected_fetch(url, headers):
        raise models._ProviderHTTPError(401)

    import pytest
    with pytest.raises(models.ModelsError) as excinfo:
        models.validate_key("groq", "gsk-bad", fetch=rejected_fetch)
    assert "rejected by groq" in str(excinfo.value)

    def unreachable_fetch(url, headers):
        raise models._ProviderUnreachable("no route")

    with pytest.raises(models.ModelsError) as excinfo2:
        models.validate_key("cerebras", "csk-x", fetch=unreachable_fetch)
    assert "unreachable" in str(excinfo2.value).lower()


def test_keys_save_validates_before_storing(monkeypatch, tmp_path):
    """A rejected key must NOT be stored; a valid one stores with
    validated=True; unreachable stores with a warning."""
    import importlib
    import webapp.backend as backend
    import webapp.models as models
    import webapp.keys as keys_mod

    monkeypatch.setenv("OIML_WEBAPP_DATA_DIR", str(tmp_path))
    backend._DATA_DIR = tmp_path
    backend.reset_lazy_state() if hasattr(backend, "reset_lazy_state") else None

    user = {"id": "u-validate", "email": "v@t.test"}

    # Record every save attempt (avoids touching any real database).
    saves = []
    real_save = keys_mod.save_key

    def recording_save(uid, provider, key):
        saves.append((provider, key))
        return real_save.__wrapped__(uid, provider, key) if hasattr(
            real_save, "__wrapped__"
        ) else {"provider": provider, "set": True, "masked": "xx…yy",
                "updated_at": "now", "source": "user"}

    monkeypatch.setattr(keys_mod, "save_key", recording_save)

    # 1) rejected -> not saved
    def rejected(provider, key, fetch=None):
        raise models.ModelsError(
            "The saved key was rejected by groq. Check it in Settings.", 400
        )

    monkeypatch.setattr(models, "validate_key", rejected)
    payload = backend.keys_save_payload(user, "groq", "gsk-bad")
    assert payload.get("status") == 400
    assert payload.get("validated") is False
    assert saves == []  # a rejected key is never stored

    # 2) valid -> saved with model_count
    def valid(provider, key, fetch=None):
        return {"ok": True, "provider": provider, "model_count": 7}

    monkeypatch.setattr(models, "validate_key", valid)
    payload = backend.keys_save_payload(user, "groq", "gsk-good")
    assert payload.get("ok") is True
    assert payload.get("validated") is True
    assert payload.get("model_count") == 7

    # 3) unreachable -> saved with warning
    def unreachable(provider, key, fetch=None):
        raise models.ModelsError("Provider unreachable — try again.", 502)

    monkeypatch.setattr(models, "validate_key", unreachable)
    payload = backend.keys_save_payload(user, "groq", "gsk-maybe")
    assert payload.get("ok") is True
    assert payload.get("validated") is False
    assert "could not be reached" in payload.get("warning", "")


def test_auth_error_message_mentions_settings_and_env():
    import webapp.backend as backend

    class FakeAuthError(Exception):
        pass

    msg = backend.friendly_error(
        FakeAuthError("401 unauthorized: API key not valid"), "gemini"
    )
    assert "Settings" in msg
    assert "GEMINI_API_KEY" in msg


def test_overload_errors_get_distinct_message():
    import webapp.backend as backend
    from llm.api_retry import RetryPolicy, execute_with_retry, RetryBudgetExhaustedError

    cause = RuntimeError(
        "503 UNAVAILABLE: The model is overloaded. Please try again later."
    )

    def op():
        raise cause

    try:
        execute_with_retry(
            op, RetryPolicy(max_attempts=2, base_delay_seconds=0.001)
        )
    except RetryBudgetExhaustedError as e:
        msg = backend.friendly_error(e, "gemini")
        assert "overloaded" in msg
        assert "retry" in msg
        assert "RetryBudgetExhaustedError" not in msg


def test_live_systems_use_patient_retry_policy():
    """Webapp live providers must use the 8-attempt interactive policy
    (the default 4-attempt policy dies under provider rate limits)."""
    from webapp.backend import build_system_with_keys

    class DummyRetriever:
        def retrieve(self, query, top_k=10):
            return []

    system = build_system_with_keys(
        "gemini", "m", DummyRetriever(), [], api_key="AIza-k"
    )
    transport = system.reasoning_adapter.transport
    assert transport.retry_policy.max_attempts == 8
    assert transport.retry_policy.max_delay_seconds == 120.0
