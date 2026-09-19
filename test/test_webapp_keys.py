"""Tests for webapp provider-key management (webapp/keys.py + endpoints).

No real database and no sockets: db._execute is monkeypatched with a
dict-backed fake (dispatching on the /* q:name */ SQL markers), and the
HTTP endpoints are exercised through the ApiHandler methods with a
captured-response harness (no server, no socket). Encryption tests run
against a temp data dir via OIML_WEBAPP_DATA_DIR so no master key is
created inside the repository.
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
from cryptography.fernet import InvalidToken

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp import auth, backend, db, keys  # noqa: E402
from scripts.run_compliance_query import DEMO_CASE  # noqa: E402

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
        self.runs: dict[str, dict] = {}           # run_id → row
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

    # -- runs (needed when evaluations archive to the fake cloud) ----------

    def _runs_insert(self, run_id, user_id, provider, model, case_label, result, expected):
        self.runs[run_id] = {
            "run_id": run_id, "user_id": user_id, "provider": provider,
            "model": model, "case_label": case_label,
            "result": json.loads(result), "expected_decision": expected,
            "created_at": self._now(),
        }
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

    def _keys_by_user(self, user_id):
        rows = [dict(r) for r in self.keys.values() if r["user_id"] == user_id]
        rows.sort(key=lambda r: r["provider"])
        return rows

    def _key_by_provider(self, user_id, provider):
        row = self.keys.get((user_id, provider))
        return [dict(row)] if row else []

    def _keys_delete(self, user_id, provider):
        row = self.keys.pop((user_id, provider), None)
        return [{"provider": provider}] if row else []


def _raise_unavailable(sql, params=None):
    raise db.DbUnavailable("Cloud database unavailable.")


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


def json_body(payload: dict) -> tuple[dict, bytes]:
    raw = json.dumps(payload).encode("utf-8")
    return {"Content-Type": "application/json", "Content-Length": str(len(raw))}, raw


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    """Deterministic resolution tests: no ambient provider keys."""

    for var in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)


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


@pytest.fixture()
def dead_db(monkeypatch):
    monkeypatch.setattr(db, "_execute", _raise_unavailable)
    monkeypatch.setattr(backend, "_db_initialized", True)
    monkeypatch.setattr(db, "resolve_connection_string", lambda: FAKE_URL)
    db.reset_health_cache()
    yield
    db.reset_health_cache()


def make_user(fake_db, email="user@example.com", password="password123"):
    session = auth.signup(email, password)
    return session, {"id": session["user"]["id"], "email": session["user"]["email"]}


# --------------------------------------------------------------------------
# 1. Encryption at rest
# --------------------------------------------------------------------------


class TestEncryption:
    def test_round_trip(self, temp_keys_dir):
        plaintext = "gsk_supersecret-value-1234"
        ciphertext = keys.encrypt_value(plaintext)
        assert ciphertext != plaintext
        assert plaintext not in ciphertext
        assert keys.decrypt_value(ciphertext) == plaintext

    def test_ciphertext_varies_between_writes(self, temp_keys_dir):
        # Fernet includes a fresh IV + timestamp per token.
        assert keys.encrypt_value("same-value") != keys.encrypt_value("same-value")

    def test_master_key_file_created_with_tight_permissions(self, temp_keys_dir):
        keys.encrypt_value("anything")
        path = temp_keys_dir / "master.key"
        assert path.exists()
        assert (path.stat().st_mode & 0o777) == 0o600

    def test_master_key_is_reused(self, temp_keys_dir):
        assert keys.get_fernet() is keys.get_fernet()
        ciphertext = keys.encrypt_value("value")
        keys.reset_fernet_cache()  # cache dropped, file survives
        assert keys.decrypt_value(ciphertext) == "value"

    def test_separate_data_dirs_are_isolated(self, tmp_path, monkeypatch):
        dir_a = tmp_path / "dir-a"
        dir_b = tmp_path / "dir-b"
        monkeypatch.setenv(keys.DATA_ENV_VAR, str(dir_a))
        keys.reset_fernet_cache()
        ciphertext = keys.encrypt_value("only-for-dir-a")
        monkeypatch.setenv(keys.DATA_ENV_VAR, str(dir_b))
        keys.reset_fernet_cache()
        with pytest.raises(InvalidToken):
            keys.decrypt_value(ciphertext)
        keys.reset_fernet_cache()


# --------------------------------------------------------------------------
# 2. Masking
# --------------------------------------------------------------------------


class TestMasking:
    def test_long_key_shows_first4_and_last4(self):
        assert keys.mask_key("gsk_abcdEFGH1234") == "gsk_…1234"

    def test_medium_key_never_reveals_middle(self):
        masked = keys.mask_key("csk-nine-chars")
        assert masked.startswith("csk")
        assert "nine" not in masked

    def test_short_keys_fully_hidden(self):
        assert keys.mask_key("short12") == "sh…"
        assert keys.mask_key("abc") == "…"
        assert keys.mask_key("") == "…"

    def test_whitespace_is_stripped_before_masking(self):
        assert keys.mask_key("  gsk_abcdEFGH1234 \n") == "gsk_…1234"


# --------------------------------------------------------------------------
# 3. Store round-trip via the fake connection
# --------------------------------------------------------------------------


class TestKeyStore:
    def test_save_stores_ciphertext_not_plaintext(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        entry = keys.save_key(user["id"], "groq", "  gsk_live_ABCD1234 \n")
        assert entry["set"] is True
        assert entry["masked"] == "gsk_…1234"
        row = fake_db.keys[(user["id"], "groq")]
        assert "gsk_live_ABCD1234" not in row["key_encrypted"]
        assert keys.decrypt_value(row["key_encrypted"]) == "gsk_live_ABCD1234"

    def test_list_keys_shape(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "gemini", "AIzaSyA1B2C3D4E5F6G7H8")
        listing = keys.list_keys(user["id"])
        assert [e["provider"] for e in listing] == ["groq", "cerebras", "gemini"]
        gemini = next(e for e in listing if e["provider"] == "gemini")
        assert gemini["set"] is True
        assert gemini["source"] == "user"
        assert gemini["updated_at"]
        groq = next(e for e in listing if e["provider"] == "groq")
        assert groq == {
            "provider": "groq", "set": False, "masked": None,
            "updated_at": None, "source": None, "env_set": False,
        }

    def test_list_keys_reports_env_source(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("CEREBRAS_API_KEY", "csk-from-env")
        listing = keys.list_keys(user["id"])
        cerebras = next(e for e in listing if e["provider"] == "cerebras")
        assert cerebras["set"] is False
        assert cerebras["env_set"] is True
        assert cerebras["source"] == "env"

    def test_save_overwrites_previous_key(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "groq", "gsk_firstKEY0001")
        entry = keys.save_key(user["id"], "groq", "gsk_secondKEY002")
        assert entry["masked"] == "gsk_…Y002"
        assert len([k for k in fake_db.keys if k[0] == user["id"]]) == 1
        assert keys.decrypt_value(fake_db.keys[(user["id"], "groq")]["key_encrypted"]) == "gsk_secondKEY002"

    def test_delete_key(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "groq", "gsk_tobedeleted01")
        assert keys.delete_key(user["id"], "groq") is True
        assert keys.delete_key(user["id"], "groq") is False
        assert keys.list_keys(user["id"])[0]["set"] is False

    def test_keys_are_scoped_per_user(self, fake_db, temp_keys_dir):
        _, alice = make_user(fake_db, "alice@example.com")
        _, bob = make_user(fake_db, "bob@example.com")
        keys.save_key(alice["id"], "groq", "gsk_aliceKEY000001")
        listing = keys.list_keys(bob["id"])
        assert all(e["set"] is False for e in listing)

    def test_validation_errors(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        with pytest.raises(keys.KeysError) as exc:
            keys.save_key(user["id"], "stub", "anything")
        assert exc.value.status == 400
        with pytest.raises(keys.KeysError):
            keys.save_key(user["id"], "groq", "   ")
        with pytest.raises(keys.KeysError):
            keys.save_key(user["id"], "groq", None)
        with pytest.raises(keys.KeysError):
            keys.save_key(user["id"], "groq", "k" * 600)
        with pytest.raises(keys.KeysError):
            keys.delete_key(user["id"], "not-a-provider")


# --------------------------------------------------------------------------
# 4. Resolution order: user key > env var > unavailable
# --------------------------------------------------------------------------


class TestResolutionOrder:
    def test_user_key_beats_env(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-from-the-environment")
        keys.save_key(user["id"], "groq", "gsk-from-the-user-123")
        assert keys.resolve_key(user, "groq") == ("gsk-from-the-user-123", "user")

    def test_env_used_when_no_user_key(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("GROQ_API_KEY", "gsk-from-the-environment")
        assert keys.resolve_key(user, "groq") == ("gsk-from-the-environment", "env")

    def test_guest_resolves_env_only(self, temp_keys_dir, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-from-the-environment")
        assert keys.resolve_key(None, "gemini") == ("AIza-from-the-environment", "env")

    def test_neither_returns_unavailable(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        assert keys.resolve_key(user, "groq") == (None, None)
        assert keys.resolve_key(None, "groq") == (None, None)

    def test_dead_db_falls_back_to_env(self, dead_db, temp_keys_dir, monkeypatch):
        user = {"id": str(uuidlib.uuid4()), "email": "x@example.com"}
        monkeypatch.setenv("GROQ_API_KEY", "gsk-env-fallback")
        assert keys.resolve_key(user, "groq") == ("gsk-env-fallback", "env")

    def test_undecryptable_row_falls_back_to_env(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        fake_db.keys[(user["id"], "groq")] = {
            "user_id": user["id"], "provider": "groq",
            "key_encrypted": "not-a-valid-fernet-token",
            "updated_at": datetime.now(timezone.utc),
        }
        monkeypatch.setenv("GROQ_API_KEY", "gsk-env-fallback")
        assert keys.resolve_key(user, "groq") == ("gsk-env-fallback", "env")

    def test_provider_key_source_helper(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "groq", "gsk_source-check-01")
        assert keys.provider_key_source(user, "groq") == "user"
        assert keys.provider_key_source(user, "gemini") is None


# --------------------------------------------------------------------------
# 5. Endpoint auth-gating (401 for guests, through the handler methods)
# --------------------------------------------------------------------------


class TestEndpointsAuthGating:
    def test_get_without_session_is_401(self):
        resp = request("GET", "/api/keys")
        assert resp.status == 401
        assert "sign in" in resp.json()["error"].lower()

    def test_put_without_session_is_401(self):
        headers, raw = json_body({"provider": "groq", "key": "gsksomething"})
        resp = request("PUT", "/api/keys", headers=headers, body=raw)
        assert resp.status == 401

    def test_delete_without_session_is_401(self):
        resp = request("DELETE", "/api/keys/groq")
        assert resp.status == 401

    def test_get_with_bogus_cookie_is_401(self, fake_db):
        resp = request("GET", "/api/keys", headers={"Cookie": "oiml_session=bogus"})
        assert resp.status == 401


# --------------------------------------------------------------------------
# 6. Endpoint flow: PUT / GET / DELETE through the handler methods
# --------------------------------------------------------------------------


class TestEndpointsFlow:
    def test_put_get_delete_round_trip(
        self, fake_db, temp_keys_dir, monkeypatch
    ):
        # Save-time validation calls the live provider; stub it.
        import webapp.models as models

        monkeypatch.setattr(
            models,
            "validate_key",
            lambda p, k, fetch=None: {
                "ok": True, "provider": p, "model_count": 3,
            },
        )
        session, user = make_user(fake_db)
        cookie = {"Cookie": f"oiml_session={session['token']}"}

        headers, raw = json_body({"provider": "groq", "key": "gsk_TESTABCD9876"})
        resp = request("PUT", "/api/keys", headers={**cookie, **headers}, body=raw)
        assert resp.status == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["masked"] == "gsk_…9876"
        assert data["source"] == "user"
        assert "gsk_TESTABCD9876" not in resp.body_text()  # plaintext never echoed

        resp = request("GET", "/api/keys", headers=cookie)
        assert resp.status == 200
        listing = resp.json()
        assert isinstance(listing, list) and len(listing) == 3
        groq = next(e for e in listing if e["provider"] == "groq")
        assert groq["set"] is True
        assert groq["masked"] == "gsk_…9876"
        assert groq["updated_at"]
        assert "gsk_TESTABCD9876" not in resp.body_text()

        resp = request("DELETE", "/api/keys/groq", headers=cookie)
        assert resp.status == 200
        assert resp.json() == {"ok": True, "deleted": "groq"}

        resp = request("GET", "/api/keys", headers=cookie)
        groq = next(e for e in resp.json() if e["provider"] == "groq")
        assert groq["set"] is False
        assert groq["masked"] is None

    def test_delete_missing_key_is_404(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        resp = request("DELETE", "/api/keys/groq", headers={"Cookie": f"oiml_session={session['token']}"})
        assert resp.status == 404

    def test_put_unknown_provider_is_400(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        headers, raw = json_body({"provider": "stub", "key": "anything"})
        resp = request("PUT", "/api/keys", headers={"Cookie": f"oiml_session={session['token']}", **headers}, body=raw)
        assert resp.status == 400

    def test_put_empty_key_is_400(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        headers, raw = json_body({"provider": "groq", "key": "   "})
        resp = request("PUT", "/api/keys", headers={"Cookie": f"oiml_session={session['token']}", **headers}, body=raw)
        assert resp.status == 400

    def test_put_requires_json_content_type(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        resp = request(
            "PUT", "/api/keys",
            headers={"Cookie": f"oiml_session={session['token']}", "Content-Length": "2"},
            body=b"{}",
        )
        assert resp.status == 415

    def test_delete_unknown_provider_is_400(self, fake_db):
        session, user = make_user(fake_db)
        resp = request("DELETE", "/api/keys/not-a-provider", headers={"Cookie": f"oiml_session={session['token']}"})
        assert resp.status == 400

    def test_get_with_dead_db_reports_401_no_session_resolvable(self, dead_db):
        # With the DB down no session can be validated → guests get 401;
        # keys are a signed-in feature and never fall back to local files.
        resp = request("GET", "/api/keys", headers={"Cookie": "oiml_session=whatever"})
        assert resp.status == 401


# --------------------------------------------------------------------------
# 7. Per-request provider availability (health)
# --------------------------------------------------------------------------


class TestHealthPerRequest:
    def test_user_key_makes_provider_available_for_that_request(self, fake_db, temp_keys_dir):
        session, user = make_user(fake_db)
        guest = backend.health_payload()
        assert next(p for p in guest["providers"] if p["id"] == "groq")["available"] is False

        keys.save_key(user["id"], "groq", "gsk_health-check-1")
        signed_in = backend.health_payload(user)
        assert next(p for p in signed_in["providers"] if p["id"] == "groq")["available"] is True

        # Other users / guests are unaffected (env-only availability).
        other = backend.health_payload({"id": str(uuidlib.uuid4()), "email": "other@example.com"})
        assert next(p for p in other["providers"] if p["id"] == "groq")["available"] is False
        assert next(p for p in backend.health_payload()["providers"] if p["id"] == "groq")["available"] is False

    def test_registry_entry_shape_unchanged_for_guests(self):
        by_id = {p["id"]: p for p in backend.provider_registry()}
        for entry in by_id.values():
            assert set(entry.keys()) == {"id", "label", "available", "default_model"}


# --------------------------------------------------------------------------
# 8. Keys threaded into evaluation / benchmark construction
# --------------------------------------------------------------------------


FAKE_RESULT = {
    "case_id": "DEMO-001",
    "predicted_decision": "PASS",
    "identified_clauses": ["3.6.2.2"],
    "identified_parameters": ["eccentricity"],
    "iterations": 1,
    "termination_reason": "completed",
    "traceability_score": 1.0,
    "hallucination_rate": 0.0,
    "llm_calls": 0,
    "retrieval_calls": 1,
    "latency_seconds": 0.01,
}


class _FakeSystem:
    def evaluate_case(self, case):
        return dict(FAKE_RESULT)


def _patch_builder(monkeypatch):
    captured = {}

    def fake_build(provider, model, retriever, units, api_key=None):
        captured["provider"] = provider
        captured["api_key"] = api_key
        return _FakeSystem()

    monkeypatch.setattr(backend, "build_system_with_keys", fake_build)
    return captured


class TestEvaluationKeyThreading:
    def test_user_key_reaches_the_system_builder(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "groq", "gsk_userKEY9988")
        captured = _patch_builder(monkeypatch)
        response = backend.run_evaluation("groq", None, DEMO_CASE, root=temp_keys_dir, user=user)
        assert response["ok"] is True
        assert captured["provider"] == "groq"
        assert captured["api_key"] == "gsk_userKEY9988"

    def test_env_key_used_when_user_has_none(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_envKEY7777")
        captured = _patch_builder(monkeypatch)
        response = backend.run_evaluation("groq", None, DEMO_CASE, root=temp_keys_dir, user=user)
        assert response["ok"] is True
        assert captured["api_key"] == "gsk_envKEY7777"

    def test_guest_env_key_reaches_the_builder(self, temp_keys_dir, monkeypatch):
        monkeypatch.setenv("CEREBRAS_API_KEY", "csk_guest-env-key1")
        captured = _patch_builder(monkeypatch)
        response = backend.run_evaluation("cerebras", None, DEMO_CASE, root=temp_keys_dir, user=None)
        assert response["ok"] is True
        assert captured["api_key"] == "csk_guest-env-key1"

    def test_missing_key_returns_friendly_error_without_building(self, temp_keys_dir, monkeypatch):
        captured = _patch_builder(monkeypatch)
        response = backend.run_evaluation("groq", None, DEMO_CASE, root=temp_keys_dir)
        assert response["ok"] is False
        assert "No API key available" in response["error"]
        assert "Settings" in response["error"]
        assert captured == {}  # the system is never constructed

    def test_benchmark_without_key_raises_friendly_error(self, temp_keys_dir):
        with pytest.raises(backend.WebAppError) as exc:
            backend.start_benchmark_job("groq", None, ["COMP-001"])
        assert "No API key available" in str(exc.value)

    def test_benchmark_threads_user_key_into_worker(self, fake_db, temp_keys_dir, monkeypatch):
        session, user = make_user(fake_db)
        keys.save_key(user["id"], "groq", "gsk_benchKEY4444")
        captured = _patch_builder(monkeypatch)
        job_id = backend.start_benchmark_job(
            "groq", None, ["COMP-001"], root=temp_keys_dir, user=user
        )
        assert captured["api_key"] == "gsk_benchKEY4444"
        # Kill the background worker immediately — key threading is already proven.
        with backend._JOBS_LOCK:
            backend._JOBS.pop(job_id, None)


def test_build_system_keys_reach_both_adapters_per_provider():
    """Regression: the resolved key must reach BOTH the action adapter
    and the reasoning transport for every live provider (the Gemini
    branch once injected only the action adapter, making evaluation
    fall back to the env var and fail with an auth error)."""
    from webapp.backend import build_system_with_keys

    class DummyRetriever:
        def retrieve(self, query, top_k=10):
            return []

    def transport_key(system):
        return getattr(system.reasoning_adapter.transport, "api_key", None)

    def adapter_key(adapter):
        key = getattr(adapter, "api_key", None)
        if key is None:
            key = getattr(getattr(adapter, "_transport", None), "api_key", None)
        return key

    groq = build_system_with_keys(
        "groq", "m", DummyRetriever(), [], api_key="gsk-user-key"
    )
    assert transport_key(groq) == "gsk-user-key"
    assert adapter_key(groq.action_adapter) == "gsk-user-key"

    cerebras = build_system_with_keys(
        "cerebras", "m", DummyRetriever(), [], api_key="csk-user-key"
    )
    assert transport_key(cerebras) == "csk-user-key"
    assert adapter_key(cerebras.action_adapter) == "csk-user-key"

    gemini = build_system_with_keys(
        "gemini", "m", DummyRetriever(), [], api_key="AIza-user-key"
    )
    assert transport_key(gemini) == "AIza-user-key"
    assert adapter_key(gemini.action_adapter) == "AIza-user-key"
