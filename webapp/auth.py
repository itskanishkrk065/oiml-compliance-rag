from __future__ import annotations

"""
Authentication for the OIML compliance console (Neon PostgreSQL backed).

Design notes
------------
* Passwords are hashed with scrypt (n=16384, r=8, p=1) using a fresh
  32-byte per-user salt; the stored format is
  ``scrypt$16384$8$1$salthex$hashhex``.
* Verification is constant-time (``hmac.compare_digest``).
* Login failures return ONE generic message ("Invalid email or
  password") regardless of which check failed — the API never reveals
  whether an account exists.
* Session tokens are ``secrets.token_urlsafe(32)`` with a 14-day
  expiry, delivered as an httpOnly SameSite=Lax cookie.
* All database access goes through webapp/db.py (parameterized SQL
  only); DbUnavailable propagates so the API layer can degrade.
"""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone

from webapp import db

SESSION_COOKIE = "oiml_session"
SESSION_DAYS = 14
SESSION_MAX_AGE_SECONDS = SESSION_DAYS * 24 * 3600

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
MAX_EMAIL_LENGTH = 254


class AuthError(Exception):
    """A user-facing auth error (safe message, HTTP status)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Password hashing (scrypt, per-user salt, constant-time compare)
# --------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(32)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification; malformed hashes simply fail."""

    if not isinstance(password, str) or not isinstance(stored, str):
        return False
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


# A fixed dummy hash so unknown-account logins burn the same scrypt
# work as real ones (defeats trivial timing enumeration).
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def normalize_email(email: Any) -> str:
    return (email or "").strip().lower() if isinstance(email, str) else ""


def valid_email(email: str) -> bool:
    return (
        isinstance(email, str)
        and 3 <= len(email) <= MAX_EMAIL_LENGTH
        and _EMAIL_RE.fullmatch(email) is not None
    )


def valid_password(password: Any) -> bool:
    return isinstance(password, str) and len(password) >= 8


def _validate_signup(email: str, password: Any) -> None:
    if not valid_email(email):
        raise AuthError("Enter a valid email address.")
    if not valid_password(password):
        raise AuthError("Password must be at least 8 characters.")


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------

def create_session(user: dict) -> dict:
    """Create a session row → {user, token, expires_at}."""

    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    db.db_create_session(user["id"], token, expires_at)
    return {"user": {"id": user["id"], "email": user["email"]}, "token": token, "expires_at": expires_at}


def user_for_token(token: str | None) -> dict | None:
    """Valid, unexpired session token → {id, email}; else None.

    Raises DbUnavailable (caller decides how to degrade).
    """

    if not token or not isinstance(token, str):
        return None
    return db.db_user_for_token(token)


def logout(token: str | None) -> None:
    if token:
        db.db_delete_session(token)


# --------------------------------------------------------------------------
# Signup / login
# --------------------------------------------------------------------------

def signup(email: Any, password: Any) -> dict:
    """Validate, hash, store, auto-login → session dict."""

    email = normalize_email(email)
    _validate_signup(email, password)

    if db.db_get_user_by_email(email) is not None:
        raise AuthError("An account with this email already exists.", 409)

    user = db.db_create_user(email, hash_password(password))
    return create_session(user)


def login(email: Any, password: Any) -> dict:
    """Verify credentials → session dict, or AuthError(401)."""

    email = normalize_email(email)
    user = db.db_get_user_by_email(email)
    if user is None:
        verify_password(password if isinstance(password, str) else "", _DUMMY_HASH)
        raise AuthError("Invalid email or password.", 401)
    if not verify_password(password if isinstance(password, str) else "", user["password_hash"]):
        raise AuthError("Invalid email or password.", 401)
    return create_session(user)


# --------------------------------------------------------------------------
# Cookie parsing
# --------------------------------------------------------------------------

def get_session_token(cookie_header: str | None) -> str | None:
    """Extract the session cookie from a Cookie header value."""

    if not cookie_header:
        return None
    for part in cookie_header.split(";"):
        name, _, value = part.strip().partition("=")
        if name == SESSION_COOKIE and value:
            return value
    return None
