"""Tests for webapp auth + cloud persistence.

No real database and no sockets: db._execute is monkeypatched with a
dict-backed fake (dispatching on the /* q:name */ SQL markers), and the
DB-unavailable path is exercised with a raising stub. Local fallback
uses tmp_path via the supported OIML_WEBAPP_DATA_DIR env var.
"""

from __future__ import annotations

import json
import re
import sys
import uuid as uuidlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp import auth, backend, db  # noqa: E402
from scripts.run_compliance_query import DEMO_CASE  # noqa: E402

FAKE_URL = "postgresql://fakeuser:fakepass@fake.invalid/db"


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

_MARKER_RE = re.compile(r"/\* q:(\w+) \*/")


class FakeDb:
    """Dict-backed stand-in for db._execute implementing the few SQL ops."""

    def __init__(self):
        self.users: dict[str, dict] = {}          # email → row
        self.sessions: dict[str, dict] = {}       # token → row
        self.cases: dict[tuple, dict] = {}        # (uid) → row
        self.runs: dict[str, dict] = {}           # run_id → row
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
            return []  # SQL: WHERE s.expires_at > now()
        owner = next((u for u in self.users.values() if u["id"] == row["user_id"]), None)
        if owner is None:
            return []
        return [{"id": owner["id"], "email": owner["email"], "expires_at": expires}]

    def _sessions_delete(self, token):
        self.sessions.pop(token, None)
        return []

    # -- cases ------------------------------------------------------------

    def _cases_insert(self, uid, user_id, name, case_json):
        row = {"uid": uid, "user_id": user_id, "name": name,
               "case_json": json.loads(case_json), "created_at": self._now()}
        self.cases[uid] = row
        return [{"uid": uid, "created_at": row["created_at"]}]

    def _cases_by_user(self, user_id):
        rows = [r for r in self.cases.values() if r["user_id"] == user_id]
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        return [dict(r) for r in rows]

    def _cases_update(self, name, case_json, uid, user_id):
        row = self.cases.get(uid)
        if row is None or row["user_id"] != user_id:
            return []
        row["name"] = name
        row["case_json"] = json.loads(case_json)
        return [{"uid": uid, "created_at": row["created_at"]}]

    def _cases_delete(self, uid, user_id):
        row = self.cases.get(uid)
        if row is None or row["user_id"] != user_id:
            return []
        del self.cases[uid]
        return [{"uid": uid}]

    # -- runs ---------------------------------------------------------------

    def _runs_insert(self, run_id, user_id, provider, model, case_label, result, expected):
        self.runs[run_id] = {
            "run_id": run_id, "user_id": user_id, "provider": provider,
            "model": model, "case_label": case_label,
            "result": json.loads(result), "expected_decision": expected,
            "created_at": self._now(),
        }
        return []

    def _runs_by_user(self, user_id):
        rows = [r for r in self.runs.values() if r["user_id"] == user_id]
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        return [dict(r) for r in rows]

    def _run_by_id(self, run_id, user_id):
        row = self.runs.get(run_id)
        if row is None or row["user_id"] != user_id:
            return []
        return [{"result": row["result"]}]


def _raise_unavailable(sql, params=None):
    raise db.DbUnavailable("Cloud database unavailable.")


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture()
def temp_data_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "webapp-data"
    monkeypatch.setenv(backend.DATA_ENV_VAR, str(data_dir))
    return data_dir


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


def demo_case(case_id="CASE-CUSTOM"):
    case = json.loads(json.dumps(DEMO_CASE))
    case["case_id"] = case_id
    case["test_case"]["case_id"] = case_id
    return case


# --------------------------------------------------------------------------
# 1. scrypt hashing
# --------------------------------------------------------------------------


class TestPasswordHashing:
    def test_round_trip(self):
        stored = auth.hash_password("correct horse battery")
        assert auth.verify_password("correct horse battery", stored) is True

    def test_wrong_password_rejected(self):
        stored = auth.hash_password("correct horse battery")
        assert auth.verify_password("correct horseX battery", stored) is False

    def test_stored_format(self):
        stored = auth.hash_password("password123")
        parts = stored.split("$")
        assert len(parts) == 6
        assert parts[0] == "scrypt"
        assert parts[1:4] == ["16384", "8", "1"]
        assert len(parts[4]) == 64  # 32-byte salt, hex
        assert len(parts[5]) == 64  # 32-byte digest, hex
        int(parts[4], 16)  # valid hex
        int(parts[5], 16)

    def test_per_user_salt(self):
        a = auth.hash_password("same-password-1")
        b = auth.hash_password("same-password-1")
        assert a != b
        assert auth.verify_password("same-password-1", a)
        assert auth.verify_password("same-password-1", b)

    def test_malformed_hash_fails_cleanly(self):
        assert auth.verify_password("password123", "not-a-hash") is False
        assert auth.verify_password("password123", "scrypt$1$1$1$zz$zz") is False
        assert auth.verify_password("password123", "") is False
        assert auth.verify_password("password123", None) is False

    def test_non_string_password_fails_cleanly(self):
        assert auth.verify_password(None, auth.hash_password("password123")) is False
        assert auth.verify_password(12345, auth.hash_password("password123")) is False


# --------------------------------------------------------------------------
# 2. Signup validation rules
# --------------------------------------------------------------------------


class TestSignupValidation:
    def test_rejects_invalid_email(self, fake_db):
        with pytest.raises(auth.AuthError) as exc:
            auth.signup("not-an-email", "password123")
        assert "email" in str(exc.value)

    def test_rejects_missing_tld(self, fake_db):
        with pytest.raises(auth.AuthError):
            auth.signup("a@localhost", "password123")

    def test_rejects_short_password(self, fake_db):
        with pytest.raises(auth.AuthError) as exc:
            auth.signup("a@b.co", "short")
        assert "8" in str(exc.value)

    def test_rejects_non_string_password(self, fake_db):
        with pytest.raises(auth.AuthError):
            auth.signup("a@b.co", None)

    def test_happy_path_creates_user_and_session(self, fake_db):
        session = auth.signup("New.User@Example.COM", "password123")
        assert session["token"]
        assert session["user"]["email"] == "new.user@example.com"  # normalized
        row = fake_db.users["new.user@example.com"]
        assert row["password_hash"].startswith("scrypt$16384$")
        assert "password123" not in row["password_hash"]

    def test_duplicate_email_rejected(self, fake_db):
        auth.signup("dup@example.com", "password123")
        with pytest.raises(auth.AuthError) as exc:
            auth.signup("dup@example.com", "other-password")
        assert exc.value.status == 409


# --------------------------------------------------------------------------
# 3. Login
# --------------------------------------------------------------------------


class TestLogin:
    def test_happy_path_returns_session(self, fake_db):
        auth.signup("login@example.com", "password123")
        session = auth.login("login@example.com", "password123")
        assert session["user"]["email"] == "login@example.com"
        assert session["token"]

    def test_wrong_password_generic_error(self, fake_db):
        auth.signup("login@example.com", "password123")
        with pytest.raises(auth.AuthError) as exc:
            auth.login("login@example.com", "wrong-password")
        assert str(exc.value) == "Invalid email or password."
        assert exc.value.status == 401

    def test_unknown_email_same_generic_error(self, fake_db):
        auth.signup("login@example.com", "password123")
        with pytest.raises(auth.AuthError) as exc:
            auth.login("ghost@example.com", "password123")
        assert str(exc.value) == "Invalid email or password."  # identical → no enumeration

    def test_sessions_are_unique_per_login(self, fake_db):
        auth.signup("login@example.com", "password123")
        s1 = auth.login("login@example.com", "password123")
        s2 = auth.login("login@example.com", "password123")
        assert s1["token"] != s2["token"]


# --------------------------------------------------------------------------
# 4. Sessions + expiry
# --------------------------------------------------------------------------


class TestSessions:
    def test_verify_round_trip(self, fake_db):
        session, user = make_user(fake_db)
        assert auth.user_for_token(session["token"]) == {"id": user["id"], "email": user["email"]}

    def test_expired_session_rejected(self, fake_db):
        session, user = make_user(fake_db)
        past = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.db_create_session(user["id"], "expired-token", past)
        assert auth.user_for_token("expired-token") is None

    def test_expiry_horizon_is_14_days(self, fake_db):
        session, _ = make_user(fake_db)
        stored = fake_db.sessions[session["token"]]
        delta = stored["expires_at"] - datetime.now(timezone.utc)
        assert timedelta(days=13, hours=23) < delta <= timedelta(days=14)

    def test_garbage_and_empty_tokens(self, fake_db):
        make_user(fake_db)
        assert auth.user_for_token("no-such-token") is None
        assert auth.user_for_token("") is None
        assert auth.user_for_token(None) is None

    def test_logout_deletes_session(self, fake_db):
        session, _ = make_user(fake_db)
        assert auth.user_for_token(session["token"]) is not None
        auth.logout(session["token"])
        assert auth.user_for_token(session["token"]) is None
        auth.logout(None)  # no-op, must not raise


# --------------------------------------------------------------------------
# 5. Cookie parsing
# --------------------------------------------------------------------------


class TestCookieParsing:
    def test_simple(self):
        assert auth.get_session_token("oiml_session=abc") == "abc"

    def test_among_other_cookies(self):
        header = "theme=dark; oiml_session=abc123; other=x"
        assert auth.get_session_token(header) == "abc123"

    def test_no_session_cookie(self):
        assert auth.get_session_token("theme=dark; other=x") is None

    def test_missing_or_empty(self):
        assert auth.get_session_token(None) is None
        assert auth.get_session_token("") is None
        assert auth.get_session_token("oiml_session=") is None

    def test_prefix_is_not_matched(self):
        assert auth.get_session_token("x-oiml_session=abc") is None


# --------------------------------------------------------------------------
# 6. DB unavailable → degrade to local storage
# --------------------------------------------------------------------------


class TestDbUnavailableDegradation:
    def test_signup_payload_reports_db_down(self, dead_db):
        payload = backend.auth_signup_payload("a@b.co", "password123")
        assert payload.get("db_down") is True
        assert payload["status"] == 503
        assert "error" in payload
        assert "Traceback" not in payload["error"]
        assert FAKE_URL not in payload["error"]
        assert "fakepass" not in payload["error"]

    def test_login_payload_reports_db_down(self, dead_db):
        payload = backend.auth_login_payload("a@b.co", "password123")
        assert payload.get("db_down") is True
        assert payload["status"] == 503

    def test_me_payload_db_down(self, dead_db):
        payload = backend.auth_me_payload(None)
        assert payload == {"authenticated": False, "storage": "local", "db_down": True}

    def test_cases_fall_back_to_local_files(self, dead_db, temp_data_dir):
        user = {"id": str(uuidlib.uuid4()), "email": "someone@example.com"}
        record, storage = backend.save_case_for(user, demo_case("DEG-1"))
        assert storage == "local"
        assert record["uid"]
        assert (temp_data_dir / "cases.json").exists()  # actually on local disk
        listing, storage = backend.list_cases_for(user)
        assert storage == "local"
        assert [r["uid"] for r in listing] == [record["uid"]]

    def test_runs_fall_back_to_local_files(self, dead_db, temp_data_dir):
        user = {"id": str(uuidlib.uuid4()), "email": "someone@example.com"}
        record = {
            "run_id": "run-deg-1",
            "timestamp": "2026-01-01T00:00:00Z",
            "provider": "stub", "model": "offline-stub",
            "case": {"case_id": "DEG-1"},
            "result": {"predicted_decision": "PASS"},
            "expected_decision": None,
        }
        assert backend.save_run_for(user, record) == "local"
        runs, storage = backend.list_runs_for(user)
        assert storage == "local"
        assert runs[0]["run_id"] == "run-deg-1"
        full, _ = backend.get_run_for(user, "run-deg-1")
        assert full["result"]["predicted_decision"] == "PASS"

    def test_stub_evaluation_survives_dead_db(self, dead_db, temp_data_dir):
        user = {"id": str(uuidlib.uuid4()), "email": "someone@example.com"}
        response = backend.run_evaluation("stub", None, DEMO_CASE, root=temp_data_dir, user=user)
        assert response["ok"] is True
        assert response["storage"] == "local"
        files = list((temp_data_dir / "runs").glob("*.json"))
        assert len(files) == 1

    def test_db_error_messages_never_leak_connection_string(self, monkeypatch):
        secret = "postgresql://acct:s3cret-pw@db.example.com/neondb"
        monkeypatch.setattr(db, "resolve_connection_string", lambda: secret)

        def boom(cs):
            raise RuntimeError(f"connect failed to {secret}")

        monkeypatch.setattr(db, "_connection_factory", boom)
        with pytest.raises(db.DbUnavailable) as exc:
            db._execute("SELECT 1")
        assert "s3cret-pw" not in str(exc.value)
        assert secret not in str(exc.value)


# --------------------------------------------------------------------------
# 7. Guests stay on local storage
# --------------------------------------------------------------------------


class TestGuestLocalStorage:
    def test_guest_cases_local(self, temp_data_dir):
        record, storage = backend.save_case_for(None, demo_case("GST-1"))
        assert storage == "local"
        listing, storage = backend.list_cases_for(None)
        assert storage == "local"
        assert [r["uid"] for r in listing] == [record["uid"]]

    def test_guest_update_delete_local(self, temp_data_dir):
        record, _ = backend.save_case_for(None, demo_case("GST-2"))
        updated, storage = backend.update_case_for(None, record["uid"], demo_case("GST-2b"))
        assert storage == "local"
        assert updated["case"]["case_id"] == "GST-2b"
        deleted, storage = backend.delete_case_for(None, record["uid"])
        assert (deleted, storage) == (True, "local")

    def test_guest_runs_local(self, temp_data_dir):
        response = backend.run_evaluation("stub", None, DEMO_CASE, root=temp_data_dir, user=None)
        assert response["ok"] is True
        assert response["storage"] == "local"
        runs, storage = backend.list_runs_for(None, root=temp_data_dir)
        assert storage == "local"
        assert runs[0]["run_id"] == response["run_id"]

    def test_local_layout_unchanged(self, temp_data_dir):
        backend.save_case_for(None, demo_case("GST-3"))
        on_disk = json.loads((temp_data_dir / "cases.json").read_text(encoding="utf-8"))
        assert set(on_disk[0].keys()) == {"uid", "saved_at", "case"}  # same record shape


# --------------------------------------------------------------------------
# 8. Signed-in users → cloud storage (fake DB), scoped by user_id
# --------------------------------------------------------------------------


class TestCloudStorage:
    def test_case_crud_round_trip(self, fake_db, temp_data_dir):
        _, alice = make_user(fake_db, "alice@example.com")
        record, storage = backend.save_case_for(alice, demo_case("CLD-1"))
        assert storage == "cloud"
        assert record["uid"] and record["saved_at"].endswith("Z")

        listing, storage = backend.list_cases_for(alice)
        assert storage == "cloud"
        assert [r["uid"] for r in listing] == [record["uid"]]
        assert listing[0]["case"]["case_id"] == "CLD-1"

        updated, storage = backend.update_case_for(alice, record["uid"], demo_case("CLD-1b"))
        assert storage == "cloud"
        assert updated["case"]["case_id"] == "CLD-1b"
        assert backend.update_case_for(alice, "no-such-uid", demo_case())[0] is None

        deleted, storage = backend.delete_case_for(alice, record["uid"])
        assert (deleted, storage) == (True, "cloud")
        assert backend.delete_case_for(alice, record["uid"]) == (False, "cloud")
        assert not (temp_data_dir / "cases.json").exists()  # local files untouched

    def test_cases_scoped_per_user(self, fake_db):
        _, alice = make_user(fake_db, "alice@example.com")
        _, bob = make_user(fake_db, "bob@example.com")
        backend.save_case_for(alice, demo_case("CLD-A"))
        backend.save_case_for(bob, demo_case("CLD-B"))
        assert [r["case"]["case_id"] for r in backend.list_cases_for(alice)[0]] == ["CLD-A"]
        assert [r["case"]["case_id"] for r in backend.list_cases_for(bob)[0]] == ["CLD-B"]
        # Bob cannot update or delete Alice's case.
        alice_uid = next(iter(fake_db.cases))
        assert backend.update_case_for(bob, alice_uid, demo_case("HACK"))[0] is None
        assert backend.delete_case_for(bob, alice_uid) == (False, "cloud")

    def test_runs_round_trip_and_scoping(self, fake_db, temp_data_dir):
        _, alice = make_user(fake_db, "alice@example.com")
        _, bob = make_user(fake_db, "bob@example.com")
        record = {
            "run_id": "run-cld-1",
            "timestamp": "2026-01-01T00:00:00Z",
            "provider": "stub", "model": "offline-stub",
            "case": {"case_id": "CLD-R"},
            "result": {"predicted_decision": "FAIL"},
            "expected_decision": "PASS",
            "retrieved_context": [{"clause_id": "A.1", "snippet": "x"}],
        }
        assert backend.save_run_for(alice, record) == "cloud"
        stored = fake_db.runs["run-cld-1"]
        assert "retrieved_context" not in stored["result"]  # slim, like local store

        runs, storage = backend.list_runs_for(alice)
        assert storage == "cloud"
        assert runs[0]["run_id"] == "run-cld-1"
        assert runs[0]["case_id"] == "CLD-R"
        assert runs[0]["predicted_decision"] == "FAIL"
        assert runs[0]["expected_decision"] == "PASS"

        full, storage = backend.get_run_for(alice, "run-cld-1")
        assert storage == "cloud"
        assert full["result"]["predicted_decision"] == "FAIL"

        assert backend.get_run_for(bob, "run-cld-1")[0] is None  # scoped
        assert backend.list_runs_for(bob)[0] == []
        assert not (temp_data_dir / "runs").exists() or not list((temp_data_dir / "runs").glob("*.json"))

    def test_run_evaluation_associates_user(self, fake_db, temp_data_dir):
        _, alice = make_user(fake_db, "alice@example.com")
        response = backend.run_evaluation("stub", None, DEMO_CASE, root=temp_data_dir, user=alice)
        assert response["ok"] is True
        assert response["storage"] == "cloud"
        assert list((temp_data_dir / "runs").glob("*.json")) == []  # nothing local
        runs, _ = backend.list_runs_for(alice)
        assert runs[0]["run_id"] == response["run_id"]
        assert runs[0]["predicted_decision"] == "PASS"

    def test_run_id_injection_rejected(self, fake_db):
        _, alice = make_user(fake_db, "alice@example.com")
        assert backend.get_run_for(alice, "../etc-passwd")[0] is None
        assert backend.get_run_for(alice, "bad id!")[0] is None

    def test_benchmark_job_associates_runs_with_user(self, fake_db, temp_data_dir):
        _, alice = make_user(fake_db, "alice@example.com")
        job_id = backend.start_benchmark_job("stub", None, ["COMP-001"], user=alice)
        import time as _time
        for _ in range(120):
            job = backend.get_benchmark_job(job_id)
            if job["status"] == "done":
                break
            _time.sleep(0.25)
        else:
            pytest.fail("benchmark job did not finish")
        assert job["storage"] == "cloud"
        runs, _ = backend.list_runs_for(alice)
        assert len(runs) == 1
        # Ground truth must not leak through the stored case record.
        stored = fake_db.runs[runs[0]["run_id"]]
        assert stored["result"]["case"] == {"case_id": "COMP-001"}
        assert "ground_truth" not in json.dumps(stored["result"]["case"])


# --------------------------------------------------------------------------
# 9. Auth payload builders (endpoint behavior, function level)
# --------------------------------------------------------------------------


class TestAuthPayloadBuilders:
    def test_signup_ok_sets_token_and_max_age(self, fake_db):
        payload = backend.auth_signup_payload("pay@load.com", "password123")
        assert payload["ok"] is True
        assert payload["email"] == "pay@load.com"
        assert payload["token"]
        assert payload["max_age"] == 14 * 24 * 3600

    def test_signup_validation_error(self, fake_db):
        payload = backend.auth_signup_payload("bad", "password123")
        assert "error" in payload and payload["status"] == 400

    def test_login_ok_and_wrong_credentials(self, fake_db):
        backend.auth_signup_payload("pay@load.com", "password123")
        ok = backend.auth_login_payload("pay@load.com", "password123")
        assert ok["ok"] is True and ok["token"]
        bad = backend.auth_login_payload("pay@load.com", "wrong-password")
        assert bad.get("status") == 401
        assert bad["error"] == "Invalid email or password."

    def test_me_payload_for_signed_in_user(self, fake_db):
        session = auth.signup("me@example.com", "password123")
        user = auth.user_for_token(session["token"])
        payload = backend.auth_me_payload(user)
        assert payload == {"authenticated": True, "email": "me@example.com", "storage": "cloud"}

    def test_logout_payload(self, fake_db):
        session = auth.signup("me@example.com", "password123")
        assert backend.auth_logout_payload(session["token"]) == {"ok": True}
        assert auth.user_for_token(session["token"]) is None

    def test_cookie_strings(self):
        cookie = backend.session_cookie("tok123")
        assert cookie.startswith("oiml_session=tok123; Path=/; HttpOnly; SameSite=Lax;")
        cleared = backend.cleared_session_cookie()
        assert "Max-Age=0" in cleared and "Expires=Thu, 01 Jan 1970" in cleared


# --------------------------------------------------------------------------
# 10. Health payload db block
# --------------------------------------------------------------------------


class TestHealthDbBlock:
    def test_connected_with_fake_db(self, fake_db):
        payload = backend.health_payload()
        assert payload["db"] == {"connected": True, "storage_mode": "cloud"}

    def test_disconnected_with_dead_db(self, dead_db):
        payload = backend.health_payload()
        assert payload["db"] == {"connected": False, "storage_mode": "local"}

    def test_localhost_probes_never_resolve_real_db(self, monkeypatch):
        monkeypatch.delenv(db.DB_URL_ENV_VAR, raising=False)
        monkeypatch.setattr(db, "DB_URL_FILE", Path("/nonexistent/db_url.txt"))
        db.reset_health_cache()
        assert db.resolve_connection_string() is None
        assert db.db_health(force=True) == {"connected": False}


# --------------------------------------------------------------------------
# 11. Connection-string resolution (never exposed)
# --------------------------------------------------------------------------


class TestConnectionStringResolution:
    def test_env_var_first(self, monkeypatch, tmp_path):
        url_file = tmp_path / "db_url.txt"
        url_file.write_text("postgresql://from-file@host/db", encoding="utf-8")
        monkeypatch.setattr(db, "DB_URL_FILE", url_file)
        monkeypatch.setenv(db.DB_URL_ENV_VAR, "postgresql://from-env@host/db")
        assert db.resolve_connection_string() == "postgresql://from-env@host/db"

    def test_file_fallback(self, monkeypatch, tmp_path):
        url_file = tmp_path / "db_url.txt"
        url_file.write_text("  postgresql://from-file@host/db \n", encoding="utf-8")
        monkeypatch.setattr(db, "DB_URL_FILE", url_file)
        monkeypatch.delenv(db.DB_URL_ENV_VAR, raising=False)
        assert db.resolve_connection_string() == "postgresql://from-file@host/db"

    def test_neither_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setattr(db, "DB_URL_FILE", tmp_path / "missing.txt")
        monkeypatch.delenv(db.DB_URL_ENV_VAR, raising=False)
        assert db.resolve_connection_string() is None

    def test_scrub_removes_password(self):
        secret = "postgresql://acct:s3cret@db.host/db"
        cleaned = db._scrub("failed connecting to " + secret, secret)
        assert "s3cret" not in cleaned
