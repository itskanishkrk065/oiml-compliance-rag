from __future__ import annotations

"""
Neon PostgreSQL persistence for the OIML compliance console.

Design notes
------------
* The connection string is resolved from the ``NEON_DATABASE_URL``
  environment variable first, else from the gitignored file
  ``webapp/data/db_url.txt``.  The URL (and therefore the password)
  is NEVER logged, echoed, returned or embedded in exception text.
* Connections are short-lived — one per operation.  Neon's pooler does
  the actual connection pooling, so holding connections open buys
  nothing here and complicates error handling.
* Every store function funnels through ``_execute(sql, params)``, a
  single small seam the test suite monkeypatches with a dict-backed
  fake — tests run with no real database and no sockets.
* Any failure (no URL configured, connect error, SQL error) is raised
  as ``DbUnavailable`` so the API layer can degrade to the existing
  local JSON-file storage instead of failing the request.
* SQL statements carry a ``/* q:name */`` marker so the test fake can
  dispatch on them without brittle full-string matching.
"""

import json
import os
import time
import uuid as uuidlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_URL_FILE = REPO_ROOT / "webapp" / "data" / "db_url.txt"

DB_URL_ENV_VAR = "NEON_DATABASE_URL"
CONNECT_TIMEOUT_SECONDS = 5
HEALTH_CACHE_TTL_SECONDS = 30


class DbUnavailable(Exception):
    """The cloud database could not be used (unconfigured / unreachable)."""


# --------------------------------------------------------------------------
# Connection string resolution (never leaks the value)
# --------------------------------------------------------------------------

def resolve_connection_string() -> str | None:
    """Env var first, then the gitignored webapp/data/db_url.txt file."""

    env = os.environ.get(DB_URL_ENV_VAR, "")
    if env.strip():
        return env.strip()
    try:
        text = DB_URL_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


# --------------------------------------------------------------------------
# Injectable connection factory (tests monkeypatch this module seam)
# --------------------------------------------------------------------------

def _default_connect(conn_str: str):
    import psycopg  # lazy: only needed when a real database is configured

    return psycopg.connect(
        conn_str,
        sslmode="require",
        autocommit=False,
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
    )


_connection_factory: Callable[[str], Any] = _default_connect


def set_connection_factory(factory: Callable[[str], Any] | None) -> None:
    """Swap the connection factory (tests inject fakes; None restores)."""

    global _connection_factory
    _connection_factory = factory if factory is not None else _default_connect


# --------------------------------------------------------------------------
# Single execution seam — everything below goes through _execute
# --------------------------------------------------------------------------

def _scrub(text: str, secret: str | None) -> str:
    """Defensively strip the connection string from any message."""

    if secret:
        text = text.replace(secret, "[redacted]")
        # Also redact just the password component if the URL is malformed.
        if "@" in secret:
            head, _, tail = secret.rpartition("@")
            if "://" in head:
                scheme, _, rest = head.partition("://")
                if ":" in rest:
                    user, _, pw = rest.partition(":")
                    if pw:
                        text = text.replace(f"{user}:{pw}@", "[redacted]@")
                        text = text.replace(pw, "[redacted]")
    return text


def _execute(sql: str, params: tuple | None = None) -> list[dict[str, Any]]:
    """Run one parameterized statement; commit; return rows as dicts.

    Raises DbUnavailable on ANY failure — connection problems and SQL
    problems alike — with a generic message that cannot leak the
    connection string, password or schema details.
    """

    conn_str = resolve_connection_string()
    if not conn_str:
        raise DbUnavailable("Cloud database is not configured.")
    try:
        conn = _connection_factory(conn_str)
    except Exception as exc:
        raise DbUnavailable(
            _scrub(f"Cloud database unreachable ({type(exc).__name__}).", conn_str)
        ) from None
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            if cur.description is not None:
                columns = [d.name for d in cur.description]
                rows = [dict(zip(columns, row)) for row in cur.fetchall()]
            else:
                rows = []
        conn.commit()
        return rows
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        raise DbUnavailable(
            _scrub(f"Cloud database query failed ({type(exc).__name__}).", conn_str)
        ) from None
    finally:
        try:
            conn.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Schema (idempotent)
# --------------------------------------------------------------------------

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        token TEXT PRIMARY KEY,
        user_id UUID REFERENCES users(id) ON DELETE CASCADE,
        created_at TIMESTAMPTZ DEFAULT now(),
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cases (
        uid TEXT PRIMARY KEY,
        user_id UUID REFERENCES users(id) ON DELETE CASCADE,
        name TEXT,
        case_json JSONB,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        user_id UUID REFERENCES users(id) ON DELETE CASCADE,
        provider TEXT,
        model TEXT,
        case_label TEXT,
        result JSONB,
        expected_decision TEXT,
        created_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS provider_keys (
        user_id UUID REFERENCES users(id) ON DELETE CASCADE,
        provider TEXT NOT NULL,
        key_encrypted TEXT NOT NULL,
        updated_at TIMESTAMPTZ DEFAULT now(),
        PRIMARY KEY (user_id, provider)
    )
    """,
)


def init_db() -> None:
    """Create the schema if missing; safe to call repeatedly."""

    for statement in _SCHEMA_STATEMENTS:
        _execute(statement)


# --------------------------------------------------------------------------
# Health probe (cached — a dead DB must not stall every request)
# --------------------------------------------------------------------------

_health_cache: dict[str, Any] = {"at": 0.0, "result": {"connected": False}}


def db_health(force: bool = False) -> dict[str, Any]:
    """Probe the database with a short timeout → {connected: bool}."""

    now = time.monotonic()
    if not force and now - _health_cache["at"] < HEALTH_CACHE_TTL_SECONDS:
        return dict(_health_cache["result"])
    result: dict[str, Any] = {"connected": False}
    if resolve_connection_string():
        try:
            _execute("/* q:ping */ SELECT 1")
            result["connected"] = True
        except DbUnavailable:
            pass
    _health_cache["at"] = now
    _health_cache["result"] = result
    return dict(result)


def reset_health_cache() -> None:
    """Test hook: force the next probe to actually run."""

    _health_cache["at"] = 0.0
    _health_cache["result"] = {"connected": False}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _iso(value: Any) -> str:
    """Postgres timestamptz → the console's ISO-UTC string format."""

    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value) if value is not None else ""


def _as_dict(value: Any) -> dict[str, Any]:
    """jsonb column → dict (psycopg usually does this; be defensive)."""

    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes, bytearray)):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


# --------------------------------------------------------------------------
# users / sessions
# --------------------------------------------------------------------------

def db_create_user(email: str, password_hash: str) -> dict[str, Any]:
    rows = _execute(
        "/* q:users_insert */ INSERT INTO users (email, password_hash) "
        "VALUES (%s, %s) RETURNING id, email, created_at",
        (email, password_hash),
    )
    return rows[0]


def db_get_user_by_email(email: str) -> dict[str, Any] | None:
    rows = _execute(
        "/* q:users_by_email */ SELECT id, email, password_hash, created_at "
        "FROM users WHERE email = %s",
        (email,),
    )
    return rows[0] if rows else None


def db_create_session(user_id: str, token: str, expires_at: datetime) -> None:
    _execute(
        "/* q:sessions_insert */ INSERT INTO sessions (token, user_id, expires_at) "
        "VALUES (%s, %s, %s)",
        (token, user_id, expires_at),
    )


def db_user_for_token(token: str) -> dict[str, Any] | None:
    """Session → user row, only while the session is unexpired."""

    rows = _execute(
        "/* q:session_user */ SELECT u.id, u.email, s.expires_at "
        "FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token = %s AND s.expires_at > now()",
        (token,),
    )
    if not rows:
        return None
    row = rows[0]
    expires_at = row.get("expires_at")
    if isinstance(expires_at, datetime):
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= datetime.now(timezone.utc):
            return None
    return {"id": row["id"], "email": row["email"]}


def db_delete_session(token: str) -> None:
    _execute("/* q:sessions_delete */ DELETE FROM sessions WHERE token = %s", (token,))


# --------------------------------------------------------------------------
# cases (user-scoped; same record shape as the local JSON store)
# --------------------------------------------------------------------------

def db_save_case(user_id: str, case: dict[str, Any]) -> dict[str, Any]:
    uid = uuidlib.uuid4().hex[:12]
    name = case.get("case_id") or (case.get("query") or "")[:80]
    rows = _execute(
        "/* q:cases_insert */ INSERT INTO cases (uid, user_id, name, case_json) "
        "VALUES (%s, %s, %s, %s::jsonb) RETURNING uid, created_at",
        (uid, user_id, name, json.dumps(case, ensure_ascii=False)),
    )
    created = rows[0] if rows else {}
    return {"uid": uid, "saved_at": _iso(created.get("created_at")), "case": case}


def db_list_cases(user_id: str) -> list[dict[str, Any]]:
    rows = _execute(
        "/* q:cases_by_user */ SELECT uid, case_json, created_at FROM cases "
        "WHERE user_id = %s ORDER BY created_at DESC",
        (user_id,),
    )
    return [
        {"uid": r["uid"], "saved_at": _iso(r.get("created_at")), "case": _as_dict(r.get("case_json"))}
        for r in rows
    ]


def db_update_case(user_id: str, uid: str, case: dict[str, Any]) -> dict[str, Any] | None:
    name = case.get("case_id") or (case.get("query") or "")[:80]
    rows = _execute(
        "/* q:cases_update */ UPDATE cases SET name = %s, case_json = %s::jsonb, "
        "updated_at = now() WHERE uid = %s AND user_id = %s RETURNING uid, created_at",
        (name, json.dumps(case, ensure_ascii=False), uid, user_id),
    )
    if not rows:
        return None
    return {
        "uid": rows[0]["uid"],
        "saved_at": _iso(rows[0].get("created_at")),
        "case": case,
    }


def db_delete_case(user_id: str, uid: str) -> bool:
    rows = _execute(
        "/* q:cases_delete */ DELETE FROM cases WHERE uid = %s AND user_id = %s "
        "RETURNING uid",
        (uid, user_id),
    )
    return bool(rows)


# --------------------------------------------------------------------------
# runs (user-scoped; slim records, same shapes as the local store)
# --------------------------------------------------------------------------

def db_save_run(user_id: str, record: dict[str, Any]) -> None:
    slim = dict(record)
    slim.pop("retrieved_context", None)  # keep rows lean, like the local store
    _execute(
        "/* q:runs_insert */ INSERT INTO runs "
        "(run_id, user_id, provider, model, case_label, result, expected_decision) "
        "VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)",
        (
            slim.get("run_id"),
            user_id,
            slim.get("provider"),
            slim.get("model"),
            (slim.get("case") or {}).get("case_id"),
            json.dumps(slim, ensure_ascii=False),
            slim.get("expected_decision"),
        ),
    )


def db_list_runs(user_id: str) -> list[dict[str, Any]]:
    rows = _execute(
        "/* q:runs_by_user */ SELECT run_id, provider, model, case_label, result, "
        "expected_decision, created_at FROM runs WHERE user_id = %s "
        "ORDER BY created_at DESC",
        (user_id,),
    )
    out = []
    for r in rows:
        slim = _as_dict(r.get("result"))
        result = slim.get("result") or {}
        out.append(
            {
                "run_id": r.get("run_id"),
                "timestamp": _iso(r.get("created_at")),
                "provider": r.get("provider"),
                "model": r.get("model"),
                "case_id": r.get("case_label") or (slim.get("case") or {}).get("case_id"),
                "predicted_decision": result.get("predicted_decision"),
                "expected_decision": r.get("expected_decision"),
            }
        )
    return out


def db_get_run(user_id: str, run_id: str) -> dict[str, Any] | None:
    if not re_fullmatch_safe(run_id):
        return None
    rows = _execute(
        "/* q:run_by_id */ SELECT result FROM runs WHERE run_id = %s AND user_id = %s",
        (run_id, user_id),
    )
    if not rows:
        return None
    return _as_dict(rows[0].get("result"))


def re_fullmatch_safe(run_id: str) -> bool:
    import re

    return bool(re.fullmatch(r"[A-Za-z0-9_.-]+", run_id or ""))


# --------------------------------------------------------------------------
# provider keys (user-scoped, encrypted values — see webapp/keys.py)
# --------------------------------------------------------------------------

def db_upsert_provider_key(user_id: str, provider: str, key_encrypted: str) -> dict[str, Any]:
    rows = _execute(
        "/* q:keys_upsert */ INSERT INTO provider_keys (user_id, provider, key_encrypted) "
        "VALUES (%s, %s, %s) ON CONFLICT (user_id, provider) DO UPDATE SET "
        "key_encrypted = EXCLUDED.key_encrypted, updated_at = now() "
        "RETURNING provider, updated_at",
        (user_id, provider, key_encrypted),
    )
    return rows[0] if rows else {"provider": provider, "updated_at": None}


def db_list_provider_keys(user_id: str) -> list[dict[str, Any]]:
    return _execute(
        "/* q:keys_by_user */ SELECT provider, key_encrypted, updated_at "
        "FROM provider_keys WHERE user_id = %s ORDER BY provider",
        (user_id,),
    )


def db_get_provider_key(user_id: str, provider: str) -> dict[str, Any] | None:
    rows = _execute(
        "/* q:key_by_provider */ SELECT provider, key_encrypted, updated_at "
        "FROM provider_keys WHERE user_id = %s AND provider = %s",
        (user_id, provider),
    )
    return rows[0] if rows else None


def db_delete_provider_key(user_id: str, provider: str) -> bool:
    rows = _execute(
        "/* q:keys_delete */ DELETE FROM provider_keys "
        "WHERE user_id = %s AND provider = %s RETURNING provider",
        (user_id, provider),
    )
    return bool(rows)
