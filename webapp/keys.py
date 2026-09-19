from __future__ import annotations

"""
Per-user provider API keys for the OIML compliance console.

Design notes
------------
* Key VALUES are encrypted at rest with Fernet (symmetric, authenticated).
  The master key is generated once and stored at ``webapp/data/master.key``
  (directory is gitignored; file created with 0600 permissions).  If the
  master key file is lost, stored key values become unreadable and simply
  resolve as unavailable — users re-enter them.
* Plaintext key values are NEVER returned to clients, NEVER logged and
  NEVER embedded in exception text.  The only client-visible form is the
  masked ``first4…last4`` rendering.
* Resolution order everywhere: user's stored key > environment variable >
  unavailable.
* Cloud storage is Neon-only (same seam as auth): every access funnels
  through ``db._execute`` so tests can inject the fake connection factory.
  There is deliberately NO local fallback for guests — key storage is a
  signed-in feature; guests can still use env-provided keys.
"""

import os
import threading
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from webapp import db

WEBAPP_DIR = Path(__file__).resolve().parent

# Kept in sync with backend.DATA_ENV_VAR (duplicated to avoid an import
# cycle: backend imports this module).
DATA_ENV_VAR = "OIML_WEBAPP_DATA_DIR"

MASTER_KEY_NAME = "master.key"

PROVIDERS = ("groq", "cerebras", "gemini")
ENV_KEYS = {
    "groq": "GROQ_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
FORMAT_HINTS = {
    "groq": "Groq keys usually start with gsk_",
    "cerebras": "Cerebras keys usually start with csk-",
    "gemini": "Gemini keys usually start with AIza",
}
MAX_KEY_LENGTH = 512


class KeysError(Exception):
    """A user-facing key-management error (safe message, HTTP status)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Fernet master key (one per data dir, cached)
# --------------------------------------------------------------------------

_master_lock = threading.Lock()
_fernet_cache: dict[str, Fernet] = {}


def master_key_path() -> Path:
    env = os.environ.get(DATA_ENV_VAR)
    root = Path(env) if env else WEBAPP_DIR / "data"
    return root / MASTER_KEY_NAME


def _load_or_create_master_key(path: Path) -> bytes:
    """Read the master key, creating it exactly once (0600, atomic)."""

    try:
        data = path.read_bytes().strip()
        if data:
            Fernet(data)  # validate format
            return data
    except OSError:
        pass  # missing or unreadable → (re)create below
    token = Fernet.generate_key()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(token)
        os.chmod(path, 0o600)
        return token
    except FileExistsError:
        # Lost a creation race (another thread/process) — read theirs.
        data = path.read_bytes().strip()
        if data:
            Fernet(data)
            return data
        raise
    except OSError as exc:
        raise KeysError(
            "Cannot create the key-encryption master file — check "
            "permissions on the webapp data directory.",
            500,
        ) from exc


def get_fernet() -> Fernet:
    """Fernet cipher for the active data dir (thread-safe, cached)."""

    path = master_key_path()
    cache_key = str(path)
    with _master_lock:
        fernet = _fernet_cache.get(cache_key)
        if fernet is None:
            fernet = Fernet(_load_or_create_master_key(path))
            _fernet_cache[cache_key] = fernet
        return fernet


def reset_fernet_cache() -> None:
    """Test hook: drop cached ciphers (fresh data dirs get fresh masters)."""

    with _master_lock:
        _fernet_cache.clear()


# --------------------------------------------------------------------------
# Encrypt / decrypt / mask (pure)
# --------------------------------------------------------------------------

def encrypt_value(plaintext: str) -> str:
    return get_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_value(token: str) -> str:
    return get_fernet().decrypt(token.encode("ascii")).decode("utf-8")


def mask_key(value: str) -> str:
    """``gsk_abcd1234wxyz`` → ``gsk_…wxyz``; never reveals the middle."""

    value = (value or "").strip()
    if len(value) > 8:
        return f"{value[:4]}…{value[-4:]}"
    if len(value) > 4:
        return f"{value[:2]}…"
    return "…"


# --------------------------------------------------------------------------
# Entry assembly (client-visible shape — masked only)
# --------------------------------------------------------------------------

def _entry(provider: str, row: dict[str, Any] | None) -> dict[str, Any]:
    env_set = bool(os.environ.get(ENV_KEYS[provider]))
    if row is None:
        return {
            "provider": provider,
            "set": False,
            "masked": None,
            "updated_at": None,
            "source": "env" if env_set else None,
            "env_set": env_set,
        }
    try:
        masked = mask_key(decrypt_value(row["key_encrypted"]))
    except (InvalidToken, KeyError, TypeError):
        masked = "unreadable"
    return {
        "provider": provider,
        "set": True,
        "masked": masked,
        "updated_at": db._iso(row.get("updated_at")),
        "source": "user",
        "env_set": env_set,
    }


def list_keys(user_id: str) -> list[dict[str, Any]]:
    """All provider entries for a user (masked; env context included)."""

    rows = db.db_list_provider_keys(user_id)
    by_provider = {r.get("provider"): r for r in rows}
    return [_entry(p, by_provider.get(p)) for p in PROVIDERS]


def save_key(user_id: str, provider: Any, raw_key: Any) -> dict[str, Any]:
    """Validate, encrypt and upsert; returns the masked entry."""

    if provider not in PROVIDERS:
        raise KeysError(
            f"Unknown provider '{provider}'. Expected one of: "
            + ", ".join(PROVIDERS)
            + "."
        )
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise KeysError("Enter a non-empty API key.")
    key = raw_key.strip()
    if len(key) > MAX_KEY_LENGTH:
        raise KeysError("API key is too long.")
    row = db.db_upsert_provider_key(user_id, provider, encrypt_value(key))
    env_set = bool(os.environ.get(ENV_KEYS[provider]))
    return {
        "provider": provider,
        "set": True,
        "masked": mask_key(key),
        "updated_at": db._iso(row.get("updated_at")) if row else None,
        "source": "user",
        "env_set": env_set,
    }


def delete_key(user_id: str, provider: str) -> bool:
    if provider not in PROVIDERS:
        raise KeysError(
            f"Unknown provider '{provider}'. Expected one of: "
            + ", ".join(PROVIDERS)
            + "."
        )
    return db.db_delete_provider_key(user_id, provider)


# --------------------------------------------------------------------------
# Resolution: user key > env var > unavailable
# --------------------------------------------------------------------------

def resolve_key(user: dict[str, Any] | None, provider: str) -> tuple[str | None, str | None]:
    """(key_value, source) with source in {"user", "env", None}.

    The returned value is handed straight to provider transports; it is
    never logged, echoed or persisted anywhere else.
    """

    if user is not None and provider in PROVIDERS:
        try:
            row = db.db_get_provider_key(user.get("id"), provider)
            if row:
                value = decrypt_value(row["key_encrypted"])
                if value:
                    return value, "user"
        except db.DbUnavailable:
            pass  # cloud down → fall through to env
        except (InvalidToken, KeyError, TypeError):
            pass  # undecryptable row → fall through to env
    env_name = ENV_KEYS.get(provider)
    if env_name:
        value = os.environ.get(env_name)
        if value:
            return value, "env"
    return None, None


def provider_key_source(user: dict[str, Any] | None, provider: str) -> str | None:
    return resolve_key(user, provider)[1]
