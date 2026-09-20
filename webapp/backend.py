from __future__ import annotations

"""
OIML R 76-1:2006 Compliance Research Console — backend.

Stdlib-only HTTP server (ThreadingHTTPServer) exposing the M9 compliance
pipeline (retrieval -> agentic loop -> LLM reasoning -> deterministic
validation -> evidence verification -> deterministic evaluation) as a small
JSON API plus a single-page static console.

Design notes
------------
* All business logic lives in pure functions (no sockets) so the test suite
  can exercise everything without binding ports.
* The retrieval corpus + hybrid retriever are expensive to build (~10 s,
  sentence-transformers model load) and read-only afterwards, so they are
  built once as a module-level lazy singleton guarded by a lock.
* Pipeline systems are NOT safe to reuse across cases: the demonstration
  adapters are stateful (the stub action adapter proposes RETRIEVE only on
  its very first call).  Systems are therefore constructed fresh for every
  evaluation / at the start of every benchmark job — construction is cheap;
  only the retriever is shared (guarded by a retrieval lock for the query
  embedding path).
* Exceptions escaping the pipeline are converted to friendly messages.
  Tracebacks and API keys are never leaked to clients or logs.

Usage
-----
    PYTHONPATH=. python webapp/backend.py [--port 8765]
"""

import argparse
import json
import os
import re
import sys
import threading
import time

# Build id = module load time (NOT request time). A stale server process
# keeps the build id of when ITS code was loaded, so clients can detect
# "old backend code in memory" even though static files are re-read from
# disk per request.
BUILD_ID = time.strftime("%Y%m%d%H%M", time.localtime())
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_compliance_query import (  # noqa: E402
    DEMO_CASE,
    StubActionAdapter,
    StubTransport,
    load_retrieval,
)
from scripts.run_m9_experimental_evaluation import (  # noqa: E402
    compute_m9_extended_metrics,
)
from evaluation.compliance_metrics import evaluate_system_results  # noqa: E402
from webapp import auth, db, keys, models  # noqa: E402

# --------------------------------------------------------------------------
# Configuration / storage locations
# --------------------------------------------------------------------------

WEBAPP_DIR = REPO_ROOT / "webapp"
STATIC_DIR = WEBAPP_DIR / "static"
BENCHMARK_FILE = REPO_ROOT / "data" / "benchmarks" / "compliance_benchmark_v2.json"
GROQ_CONFIG_FILE = REPO_ROOT / "data" / "experiments" / "m9_groq_v1.json"

DATA_ENV_VAR = "OIML_WEBAPP_DATA_DIR"
MAX_RUNS_KEPT = 200
RETRIEVED_CONTEXT_K = 8

# A generous socket read timeout: live-provider evaluations may legitimately
# take up to ~2 minutes per case (bounded retries with backoff).
SOCKET_TIMEOUT_SECONDS = 600


def data_root(override: str | Path | None = None) -> Path:
    """Directory holding webapp persistence (cases.json, runs/)."""

    if override is not None:
        root = Path(override)
    else:
        env = os.environ.get(DATA_ENV_VAR)
        root = Path(env) if env else WEBAPP_DIR / "data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def cases_path(root: str | Path | None = None) -> Path:
    return data_root(root) / "cases.json"


def runs_dir(root: str | Path | None = None) -> Path:
    d = data_root(root) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------
# Provider registry
# --------------------------------------------------------------------------

_PROVIDER_LABELS = {
    "stub": "Stub (offline, deterministic)",
    "groq": "Groq (live)",
    "cerebras": "Cerebras (live)",
    "gemini": "Gemini (live)",
}
_PROVIDER_ENV_KEYS = {
    "stub": None,
    "groq": "GROQ_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
_KNOWN_MODELS = {
    "stub": ("offline-stub",),
    "groq": (),
    "cerebras": ("qwen-3.8-27b",),
    "gemini": ("gemini-3.5-flash-lite",),
}


def _groq_default_model() -> str:
    """Default Groq model comes from the frozen M9 experiment config."""

    try:
        with open(GROQ_CONFIG_FILE, "r", encoding="utf-8") as handle:
            cfg = json.load(handle)
        name = cfg.get("model", {}).get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    except Exception:
        pass
    return "llama-3.3-70b-versatile"


def default_model_for(provider_id: str) -> str:
    if provider_id == "groq":
        return _groq_default_model()
    fallbacks = _KNOWN_MODELS.get(provider_id)
    return fallbacks[0] if fallbacks else ""


def provider_is_available(
    provider_id: str, user: dict[str, Any] | None = None
) -> bool:
    """Availability = a usable key exists (stub is always available).

    Resolution order: the requesting user's stored key first, then the
    server environment variable, then unavailable.
    """

    env_key = _PROVIDER_ENV_KEYS.get(provider_id)
    if env_key is None:
        return provider_id in _PROVIDER_LABELS
    try:
        value, _ = keys.resolve_key(user, provider_id)
    except Exception:
        value = None
    return bool(value)


def provider_registry(user: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    registry = []
    for pid in ("stub", "groq", "cerebras", "gemini"):
        registry.append(
            {
                "id": pid,
                "label": _PROVIDER_LABELS[pid],
                "available": provider_is_available(pid, user),
                "default_model": default_model_for(pid),
            }
        )
    return registry


# --------------------------------------------------------------------------
# System construction with explicit API keys
# --------------------------------------------------------------------------
#
# scripts/run_compliance_query.py:build_system reads provider keys from the
# process environment; the console needs per-request keys (user's stored key
# > env var), so the same adapters/transports are constructed here with an
# EXPLICIT api_key argument.  Construction mirrors the script exactly (same
# transports, adapters, retry policy, run-id prefixes) — only the key source
# differs.


def build_system_with_keys(
    provider: str,
    model: str,
    retriever: Any,
    units: list[dict[str, Any]],
    api_key: str | None = None,
):
    from evaluation.system_d_agentic_rag import SystemDAgenticRAG
    from llm.api_retry import RetryPolicy
    from llm.reasoning_adapter import ReasoningAdapter

    # Interactive sessions need more patience than the default policy:
    # live providers rate-limit heavily (this 8-attempt / 25s→120s
    # configuration is what survived rate limits in the experiments).
    live_policy = RetryPolicy(
        max_attempts=8, base_delay_seconds=25.0,
        backoff_factor=2.0, max_delay_seconds=120.0,
    )

    if provider == "stub":
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="DEMO-",
            action_adapter=StubActionAdapter(),
            reasoning_adapter=ReasoningAdapter(transport=StubTransport()),
        )

    if provider == "groq":
        from llm.groq_action_proposal import GroqActionProposalAdapter
        from llm.groq_transport import GroqTransport

        if not api_key:
            raise SystemExit("ERROR: no API key available for Groq.")
        transport = GroqTransport(
            api_key=api_key, model=model, retry_policy=live_policy
        )
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-GRQ-",
            action_adapter=GroqActionProposalAdapter(api_key=api_key, model=model, retry_policy=live_policy),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    if provider == "cerebras":
        from llm.cerebras_action_proposal import CerebrasActionProposalAdapter
        from llm.cerebras_transport import CerebrasTransport

        if not api_key:
            raise SystemExit("ERROR: no API key available for Cerebras.")
        transport = CerebrasTransport(
            api_key=api_key, model=model, retry_policy=live_policy
        )
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-CBR-",
            action_adapter=CerebrasActionProposalAdapter(api_key=api_key, model=model, retry_policy=live_policy),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    if provider == "gemini":
        from llm.gemini_action_proposal import GeminiActionProposalAdapter
        from llm.gemini_transport import GeminiTransport

        if not api_key:
            raise SystemExit("ERROR: no API key available for Gemini.")
        # Inject BOTH adapters with the explicit key: without the
        # reasoning-transport injection, GeminiTransport falls back to
        # the GEMINI_API_KEY env var and fails with an auth error when
        # the key came from Settings.
        transport = GeminiTransport(
            api_key=api_key, model=model, retry_policy=live_policy
        )
        return SystemDAgenticRAG(
            retriever=retriever,
            retrieval_units=units,
            run_id_prefix="M9-EXP-",
            action_adapter=GeminiActionProposalAdapter(
                model=model, api_key=api_key, retry_policy=live_policy
            ),
            reasoning_adapter=ReasoningAdapter(transport=transport),
        )

    raise SystemExit(f"Unknown provider: {provider}")


# --------------------------------------------------------------------------
# Lazy singletons: retrieval corpus + benchmark
# --------------------------------------------------------------------------

_RETRIEVAL_LOCK = threading.Lock()
_RETRIEVAL_STATE: dict[str, Any] = {"units": None, "retriever": None}


def get_retrieval() -> tuple[list[dict[str, Any]], Any]:
    """Load corpus + hybrid retriever once (thread-safe lazy singleton)."""

    if _RETRIEVAL_STATE["units"] is None:
        with _RETRIEVAL_LOCK:
            if _RETRIEVAL_STATE["units"] is None:
                units, retriever = load_retrieval()
                _RETRIEVAL_STATE["units"] = units
                _RETRIEVAL_STATE["retriever"] = retriever
    return _RETRIEVAL_STATE["units"], _RETRIEVAL_STATE["retriever"]


_BENCH_LOCK = threading.Lock()
_BENCH_STATE: dict[str, Any] = {"cases": None, "by_id": None}


def get_benchmark() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load the frozen benchmark once (READ-ONLY — never modified)."""

    if _BENCH_STATE["cases"] is None:
        with _BENCH_LOCK:
            if _BENCH_STATE["cases"] is None:
                with open(BENCHMARK_FILE, "r", encoding="utf-8") as handle:
                    cases = json.load(handle)["cases"]
                _BENCH_STATE["cases"] = cases
                _BENCH_STATE["by_id"] = {c["case_id"]: c for c in cases}
    return _BENCH_STATE["cases"], _BENCH_STATE["by_id"]


def list_benchmark_cases() -> list[dict[str, Any]]:
    """Benchmark listing WITHOUT ground truth (never leak expected labels)."""

    cases, _ = get_benchmark()
    return [
        {
            "case_id": c["case_id"],
            "query": c["query"],
            "category": c.get("category"),
            "difficulty": c.get("difficulty"),
        }
        for c in cases
    ]


def get_benchmark_case(case_id: str) -> dict[str, Any] | None:
    """One benchmark case for the editor (ground truth stripped)."""

    _, by_id = get_benchmark()
    c = by_id.get(case_id)
    if c is None:
        return None
    return {
        "case_id": c["case_id"],
        "query": c["query"],
        "test_case": c["test_case"],
    }


def lookup_expected_decision(case_id: str | None) -> str | None:
    """Ground truth lookup — server-side only, keyed by benchmark case_id."""

    if not case_id:
        return None
    _, by_id = get_benchmark()
    entry = by_id.get(case_id)
    if entry is None:
        return None
    return entry.get("ground_truth", {}).get("expected_decision")


# --------------------------------------------------------------------------
# Friendly error mapping (never leak tracebacks / keys)
# --------------------------------------------------------------------------

_QUOTA_MARKERS = (
    "quota",
    "rate limit",
    "rate_limit",
    "ratelimit",    "429",
    "resource_exhausted",
    "too many requests",
)
_AUTH_MARKERS = ("api key", "api_key", "unauthorized", "401", "403", "forbidden")
_ENV_VAR_BY_PROVIDER = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
}
# Server-side capacity errors (retried with backoff, but can outlast the
# retry budget): must surface a distinct, actionable message.
_OVERLOAD_MARKERS = (
    "overloaded",
    "overload",
    "503",
    "unavailable",
    "server error",
    "500",
    "bad gateway",
    "try again later",
    "capacity",
    "high demand",
)
_NETWORK_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "network",
    "unreachable",
    "resolve",
)


def friendly_error(exc: BaseException, provider: str | None = None) -> str:
    """Map a pipeline exception to a short, safe, user-facing message."""

    # Inspect the full exception chain: wrapped API errors (e.g. retry
    # budget exhausted after repeated 429s) carry the real cause.
    chain_text = str(exc).lower()
    cause = exc.__cause__
    depth = 0
    while cause is not None and depth < 4:
        chain_text += " " + str(cause).lower()
        cause = cause.__cause__
        depth += 1

    text = chain_text
    name = type(exc).__name__

    if isinstance(exc, SystemExit):
        # build_system raises SystemExit with an already-friendly message.
        msg = str(exc).strip()
        if msg.lower().startswith("error:"):
            msg = msg[6:].strip()
        return msg or "Evaluation could not be started."

    if exc.__class__ is KeyError:
        return (
            f"The case is missing a required field ('{exc}'). "
            "Check the case structure (query, test_case, instrument, evidence)."
        )

    if any(m in text for m in _QUOTA_MARKERS):
        return (
            "Provider daily quota exhausted — try another provider/model "
            "or wait for reset."
        )
    if any(m in text for m in _OVERLOAD_MARKERS):
        return (
            "The provider is temporarily overloaded (server-side capacity) — "
            "the pipeline retried with backoff but kept hitting it. Wait a "
            "few minutes and retry, or switch model/provider."
        )
    if any(m in text for m in _AUTH_MARKERS):
        env_hint = _ENV_VAR_BY_PROVIDER.get(provider or "", "its API key")
        return (
            f"Provider authentication failed{f' for {provider}' if provider else ''} "
            f"— the API key was rejected. Check your saved key in Settings "
            f"(or the server's {env_hint} environment variable)."
        )
    if any(m in text for m in _NETWORK_MARKERS):
        return (
            "Provider request failed (timeout or network issue) — check "
            "connectivity or retry."
        )
    if "json" in text and ("decode" in text or "parse" in text or "expect" in text):
        return "Provider returned an unparseable response — try again or use another model."

    return (
        f"Evaluation failed ({name}). Check the case inputs or try another "
        "provider/model."
    )


# --------------------------------------------------------------------------
# Cloud storage dispatch (authenticated → Neon; guest/offline → local files)
# --------------------------------------------------------------------------

_DB_INIT_LOCK = threading.Lock()
_db_initialized = False


def ensure_db_initialized() -> None:
    """Create the cloud schema once, lazily; degrade silently if down."""

    global _db_initialized
    if _db_initialized:
        return
    if not db.resolve_connection_string():
        return
    if not db.db_health()["connected"]:
        return  # stay degraded; retried on a later request
    with _DB_INIT_LOCK:
        if _db_initialized:
            return
        db.init_db()
        _db_initialized = True


def _user_id(user: dict[str, Any] | None) -> str | None:
    return user.get("id") if user else None


def list_cases_for(
    user: dict[str, Any] | None, root: str | Path | None = None
) -> tuple[list[dict[str, Any]], str]:
    """(cases, storage_mode) — cloud for signed-in users, local otherwise."""

    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_list_cases(_user_id(user)), "cloud"
        except db.DbUnavailable:
            pass  # fall through to local files
    return list_cases(root), "local"


def save_case_for(
    user: dict[str, Any] | None, case: dict[str, Any], root: str | Path | None = None
) -> tuple[dict[str, Any], str]:
    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_save_case(_user_id(user), case), "cloud"
        except db.DbUnavailable:
            pass
    return save_case(case, root), "local"


def update_case_for(
    user: dict[str, Any] | None,
    uid: str,
    case: dict[str, Any],
    root: str | Path | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_update_case(_user_id(user), uid, case), "cloud"
        except db.DbUnavailable:
            pass
    return update_case(uid, case, root), "local"


def delete_case_for(
    user: dict[str, Any] | None, uid: str, root: str | Path | None = None
) -> tuple[bool, str]:
    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_delete_case(_user_id(user), uid), "cloud"
        except db.DbUnavailable:
            pass
    return delete_case(uid, root), "local"


def save_run_for(
    user: dict[str, Any] | None, record: dict[str, Any], root: str | Path | None = None
) -> str:
    """Persist a run; never raises (history must not fail an evaluation)."""

    if user is not None:
        try:
            ensure_db_initialized()
            db.db_save_run(_user_id(user), record)
            return "cloud"
        except db.DbUnavailable:
            pass
    try:
        save_run(record, root)
    except Exception:
        pass
    return "local"


def list_runs_for(
    user: dict[str, Any] | None, root: str | Path | None = None
) -> tuple[list[dict[str, Any]], str]:
    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_list_runs(_user_id(user)), "cloud"
        except db.DbUnavailable:
            pass
    return list_runs(root), "local"


def get_run_for(
    user: dict[str, Any] | None, run_id: str, root: str | Path | None = None
) -> tuple[dict[str, Any] | None, str]:
    if user is not None:
        try:
            ensure_db_initialized()
            return db.db_get_run(_user_id(user), run_id), "cloud"
        except db.DbUnavailable:
            pass
    return get_run(run_id, root), "local"


# --------------------------------------------------------------------------
# Auth API payload builders (pure — the HTTP layer only adds cookies)
# --------------------------------------------------------------------------

DB_UNAVAILABLE_MESSAGE = (
    "Account service is unavailable — the cloud database cannot be reached. "
    "You can continue as an offline guest."
)


def auth_me_payload(user: dict[str, Any] | None) -> dict[str, Any]:
    health = db.db_health()
    payload: dict[str, Any] = {
        "authenticated": user is not None,
        "storage": "cloud" if health["connected"] else "local",
    }
    if user is not None:
        payload["email"] = user.get("email")
    if not health["connected"]:
        payload["authenticated"] = False
        payload["db_down"] = True
    return payload


def auth_signup_payload(email: Any, password: Any) -> dict[str, Any]:
    try:
        ensure_db_initialized()
        session = auth.signup(email, password)
    except auth.AuthError as exc:
        return {"error": str(exc), "status": exc.status}
    except db.DbUnavailable:
        return {"error": DB_UNAVAILABLE_MESSAGE, "status": 503, "db_down": True}
    return {
        "ok": True,
        "email": session["user"]["email"],
        "token": session["token"],
        "max_age": auth.SESSION_MAX_AGE_SECONDS,
    }


def auth_login_payload(email: Any, password: Any) -> dict[str, Any]:
    try:
        ensure_db_initialized()
        session = auth.login(email, password)
    except auth.AuthError as exc:
        return {"error": str(exc), "status": exc.status}
    except db.DbUnavailable:
        return {"error": DB_UNAVAILABLE_MESSAGE, "status": 503, "db_down": True}
    return {
        "ok": True,
        "email": session["user"]["email"],
        "token": session["token"],
        "max_age": auth.SESSION_MAX_AGE_SECONDS,
    }


def auth_logout_payload(token: str | None) -> dict[str, Any]:
    try:
        auth.logout(token)
    except db.DbUnavailable:
        pass  # cookie is cleared client-side regardless
    return {"ok": True}


def session_cookie(token: str) -> str:
    return (
        f"{auth.SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; "
        f"Max-Age={auth.SESSION_MAX_AGE_SECONDS}"
    )


def cleared_session_cookie() -> str:
    return (
        f"{auth.SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0; "
        "Expires=Thu, 01 Jan 1970 00:00:00 GMT"
    )


# --------------------------------------------------------------------------
# Retrieved context (offline, cached retriever)
# --------------------------------------------------------------------------


def retrieve_context(query: str, k: int = RETRIEVED_CONTEXT_K) -> list[dict[str, Any]]:
    """Top-k clause hits for a query via the shared hybrid retriever."""

    if not isinstance(query, str) or not query.strip():
        return []
    _, retriever = get_retrieval()
    try:
        with _RETRIEVAL_LOCK:
            hits = retriever.retrieve(query=query, top_k=k)
    except Exception:
        return []
    context = []
    for hit in hits:
        text = (hit.text or "").strip()
        snippet = text[:280] + ("…" if len(text) > 280 else "")
        context.append(
            {
                "clause_id": hit.clause_id,
                "unit_type": hit.unit_type,
                "score": round(float(hit.final_score), 4),
                "snippet": snippet,
            }
        )
    return context


# --------------------------------------------------------------------------
# Case library persistence (cases.json)
# --------------------------------------------------------------------------

_CASES_LOCK = threading.Lock()


def _read_cases(root: str | Path | None) -> list[dict[str, Any]]:
    path = cases_path(root)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_cases(cases: list[dict[str, Any]], root: str | Path | None) -> None:
    path = cases_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(cases, handle, indent=2, ensure_ascii=False)
    tmp.replace(path)


def list_cases(root: str | Path | None = None) -> list[dict[str, Any]]:
    with _CASES_LOCK:
        return _read_cases(root)


def save_case(case: dict[str, Any], root: str | Path | None = None) -> dict[str, Any]:
    """Persist a new case with a generated uid + timestamp; returns record."""

    record = {
        "uid": uuid.uuid4().hex[:12],
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "case": case,
    }
    with _CASES_LOCK:
        cases = _read_cases(root)
        cases.append(record)
        _write_cases(cases, root)
    return record


def update_case(
    uid: str, case: dict[str, Any], root: str | Path | None = None
) -> dict[str, Any] | None:
    with _CASES_LOCK:
        cases = _read_cases(root)
        for record in cases:
            if record.get("uid") == uid:
                record["case"] = case
                record["saved_at"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                _write_cases(cases, root)
                return record
        return None


def delete_case(uid: str, root: str | Path | None = None) -> bool:
    with _CASES_LOCK:
        cases = _read_cases(root)
        remaining = [r for r in cases if r.get("uid") != uid]
        if len(remaining) == len(cases):
            return False
        _write_cases(remaining, root)
        return True


# --------------------------------------------------------------------------
# Run history persistence (runs/<run_id>.json, bounded to newest 200)
# --------------------------------------------------------------------------

_RUNS_LOCK = threading.Lock()


def _sanitize_run_for_disk(record: dict[str, Any]) -> dict[str, Any]:
    """Keep run files lean: drop the (potentially large) retrieved context."""

    slim = dict(record)
    slim.pop("retrieved_context", None)
    return slim


def save_run(record: dict[str, Any], root: str | Path | None = None) -> None:
    with _RUNS_LOCK:
        directory = runs_dir(root)
        path = directory / f"{record['run_id']}.json"
        tmp = directory / f".{record['run_id']}.json.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(_sanitize_run_for_disk(record), handle, indent=2, ensure_ascii=False)
        tmp.replace(path)
        _prune_runs(directory)


def _prune_runs(directory: Path) -> None:
    files = [p for p in directory.glob("*.json") if not p.name.startswith(".")]
    if len(files) <= MAX_RUNS_KEPT:
        return
    def _mtime(p: Path) -> float:
        return p.stat().st_mtime
    for path in sorted(files, key=_mtime)[: len(files) - MAX_RUNS_KEPT]:
        try:
            path.unlink()
        except OSError:
            pass


def list_runs(root: str | Path | None = None) -> list[dict[str, Any]]:
    with _RUNS_LOCK:
        directory = runs_dir(root)
        runs = []
        for path in directory.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    rec = json.load(handle)
                runs.append(
                    {
                        "run_id": rec.get("run_id"),
                        "timestamp": rec.get("timestamp"),
                        "provider": rec.get("provider"),
                        "model": rec.get("model"),
                        "case_id": (rec.get("case") or {}).get("case_id"),
                        "predicted_decision": (rec.get("result") or {}).get(
                            "predicted_decision"
                        ),
                        "expected_decision": rec.get("expected_decision"),
                    }
                )
            except Exception:
                continue
    runs.sort(key=lambda r: r.get("timestamp") or "", reverse=True)
    return runs


def get_run(run_id: str, root: str | Path | None = None) -> dict[str, Any] | None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id or ""):
        return None
    path = runs_dir(root) / f"{run_id}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Evaluation (synchronous)
# --------------------------------------------------------------------------

# Sentinel error class for API-level problems (never exposes internals).
class WebAppError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _new_run_id() -> str:
    return time.strftime("run-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]


def validate_case(case: Any) -> dict[str, Any]:
    """Structural validation of an incoming case dict (DEMO_CASE shape)."""

    if not isinstance(case, dict):
        raise WebAppError("Field 'case' must be an object.")
    if not isinstance(case.get("query"), str) or not case.get("query", "").strip():
        raise WebAppError("Case needs a non-empty 'query' string.")
    tc = case.get("test_case")
    if not isinstance(tc, dict):
        raise WebAppError("Case needs a 'test_case' object.")
    if not isinstance(tc.get("instrument"), dict):
        raise WebAppError("test_case needs an 'instrument' object.")
    if not isinstance(tc.get("evidence"), list):
        raise WebAppError("test_case needs an 'evidence' list.")
    for i, ev in enumerate(tc["evidence"]):
        if not isinstance(ev, dict) or not ev.get("evidence_id"):
            raise WebAppError(f"evidence[{i}] needs an 'evidence_id'.")
        if not ev.get("evidence_type"):
            raise WebAppError(f"evidence[{i}] needs an 'evidence_type'.")
    case_id = case.get("case_id") or tc.get("case_id") or "CASE-CUSTOM"
    if not case.get("case_id"):
        case = dict(case)
        case["case_id"] = case_id
    return case


def run_evaluation(
    provider: str,
    model: str | None,
    case: dict[str, Any],
    root: str | Path | None = None,
    user: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run one case through the full pipeline synchronously.

    Returns {ok, run_id, result, expected_decision?, retrieved_context,
    storage} or {ok: False, error: friendly message}.  Never raises.
    Runs are archived to the user's cloud library when signed in, else
    to the local JSON store.
    """

    if provider not in _PROVIDER_LABELS:
        return {
            "ok": False,
            "error": (
                f"Unknown provider '{provider}'. Available: "
                + ", ".join(_PROVIDER_LABELS)
                + "."
            ),
        }

    try:
        case = validate_case(case)
    except WebAppError as exc:
        return {"ok": False, "error": str(exc)}

    if not model:
        model = default_model_for(provider)

    # Resolve the API key BEFORE building anything: user's stored key
    # first, then the server environment.  Never echoed in errors.
    api_key: str | None = None
    if provider != "stub":
        try:
            api_key, _key_source = keys.resolve_key(user, provider)
        except db.DbUnavailable:
            api_key = None
        if not api_key:
            env_name = keys.ENV_KEYS.get(provider, f"{provider.upper()}_API_KEY")
            return {
                "ok": False,
                "error": (
                    f"No API key available for {provider} — save one in "
                    f"Settings, or ask the operator to set {env_name} on "
                    "the server."
                ),
            }

    try:
        units, retriever = get_retrieval()
        # Fresh system per evaluation: pipeline adapters are stateful
        # (stub proposes RETRIEVE only once), and live systems are cheap
        # to construct.  The retriever itself is the shared singleton.
        system = build_system_with_keys(provider, model, retriever, units, api_key)
        result = system.evaluate_case(case)
    except (Exception, SystemExit) as exc:
        return {"ok": False, "error": friendly_error(exc, provider)}

    run_id = _new_run_id()
    expected = lookup_expected_decision(case.get("case_id"))
    context = retrieve_context(case.get("query", ""))

    record = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider": provider,
        "model": model,
        "case": case,
        "result": result,
        "expected_decision": expected,
        "retrieved_context": context,
    }
    storage = "local"
    try:
        storage = save_run_for(user, record, root)
    except Exception:
        pass  # history persistence must never fail an evaluation

    response = {
        "ok": True,
        "run_id": run_id,
        "result": result,
        "retrieved_context": context,
        "storage": storage,
    }
    if expected is not None:
        response["expected_decision"] = expected
    return response


# --------------------------------------------------------------------------
# Benchmark background jobs
# --------------------------------------------------------------------------

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def start_benchmark_job(
    provider: str,
    model: str | None,
    case_ids: list[str] | None = None,
    root: str | Path | None = None,
    user: dict[str, Any] | None = None,
) -> str:
    """Spawn a background thread running benchmark cases sequentially."""

    if provider not in _PROVIDER_LABELS:
        raise WebAppError(
            f"Unknown provider '{provider}'. Available: "
            + ", ".join(_PROVIDER_LABELS)
            + "."
        )
    if not model:
        model = default_model_for(provider)

    benchmark_cases, by_id = get_benchmark()
    if case_ids:
        selected = [by_id[cid] for cid in case_ids if cid in by_id]
        if not selected:
            raise WebAppError("None of the requested case_ids exist in the benchmark.")
    else:
        selected = list(benchmark_cases)

    # Resolve the API key up front (user key > env) so the job cannot start
    # halfway and die on a missing credential.
    api_key: str | None = None
    if provider != "stub":
        try:
            api_key, _key_source = keys.resolve_key(user, provider)
        except db.DbUnavailable:
            api_key = None
        if not api_key:
            env_name = keys.ENV_KEYS.get(provider, f"{provider.upper()}_API_KEY")
            raise WebAppError(
                f"No API key available for {provider} — save one in "
                f"Settings, or ask the operator to set {env_name} on "
                "the server."
            )

    job_id = "job-" + uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "status": "running",
        "provider": provider,
        "model": model,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "finished_at": None,
        "total": len(selected),
        "completed": 0,
        "current_case": None,
        "per_case": [],
        "metrics": None,
        "error": None,
        "storage": "cloud" if user is not None else "local",
    }
    if user is not None:
        job["user_email"] = user.get("email")
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    thread = threading.Thread(
        target=_benchmark_worker,
        args=(job_id, provider, model, selected, root, user, api_key),
        daemon=True,
        name=f"benchmark-{job_id}",
    )
    thread.start()
    return job_id


def _benchmark_worker(
    job_id: str,
    provider: str,
    model: str,
    benchmark_cases: list[dict[str, Any]],
    root: str | Path | None,
    user: dict[str, Any] | None = None,
    api_key: str | None = None,
) -> None:
    """Runs all cases sequentially on ONE system (pipeline is not
    thread-safe per system; live providers may rate-limit — per-case errors
    are recorded and the job continues)."""

    with _JOBS_LOCK:
        job = _JOBS[job_id]

    # ONE system for the whole job, cases run strictly sequentially.
    try:
        units, retriever = get_retrieval()
        system = build_system_with_keys(provider, model, retriever, units, api_key)
    except (Exception, SystemExit) as exc:
        with _JOBS_LOCK:
            job["status"] = "done"
            job["error"] = friendly_error(exc, provider)
            job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return

    metric_rows: list[dict[str, Any]] = []
    for bench_case in benchmark_cases:
        case_id = bench_case["case_id"]
        expected = bench_case["ground_truth"]["expected_decision"]
        with _JOBS_LOCK:
            job["current_case"] = case_id

        row: dict[str, Any] = {
            "case_id": case_id,
            "expected": expected,
            "predicted": None,
            "ok": False,
            "latency": None,
        }
        try:
            result = system.evaluate_case(bench_case)
            predicted = result.get("predicted_decision")
            row["predicted"] = predicted
            row["ok"] = predicted == expected
            row["latency"] = result.get("latency_seconds")
            row["result"] = result
            if user is not None:
                # Associate the run with the signed-in user's cloud history.
                # The stored case is just the label — benchmark files carry
                # ground truth that must never reach client-visible storage.
                try:
                    save_run_for(
                        user,
                        {
                            "run_id": _new_run_id(),
                            "timestamp": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                            ),
                            "provider": provider,
                            "model": model,
                            "case": {"case_id": case_id},
                            "result": result,
                            "expected_decision": expected,
                        },
                        root,
                    )
                except Exception:
                    pass  # archival must never fail the benchmark case
            metric_rows.append(
                {
                    "case_id": case_id,
                    "expected_decision": expected,
                    "predicted_decision": predicted,
                    "traceability_score": result.get("traceability_score", 0.0),
                    "hallucination_rate": result.get("hallucination_rate", 0.0),
                    "llm_calls": result.get("llm_calls", 0),
                    "retrieval_calls": result.get("retrieval_calls", 0),
                    "latency_seconds": result.get("latency_seconds", 0.0),
                }
            )
        except (Exception, SystemExit) as exc:
            row["error"] = friendly_error(exc, provider)

        with _JOBS_LOCK:
            job["per_case"].append(row)
            job["completed"] += 1

    # Metrics only over rows that actually produced a prediction — the
    # metrics functions assume a prediction is present for every row.
    scored = [r for r in metric_rows if r.get("predicted_decision")]
    metrics: dict[str, Any] = {"scored_cases": len(scored), "total_cases": len(benchmark_cases)}
    try:
        if scored:
            system_metrics = evaluate_system_results("webapp_console", scored)
            metrics["accuracy"] = system_metrics.overall_accuracy
            metrics["confusion_matrix"] = system_metrics.confusion_matrix.matrix
            metrics["class_f1"] = {
                cls: system_metrics.class_metrics[cls].f1
                for cls in ("PASS", "FAIL", "INSUFFICIENT_DATA")
            }
            metrics["false_pass_rate"] = system_metrics.safety.false_pass_rate
            metrics["false_fail_rate"] = system_metrics.safety.false_fail_rate
            metrics["incorrect_certainty_rate"] = (
                system_metrics.safety.incorrect_certainty_rate
            )
            metrics["average_traceability_score"] = (
                system_metrics.average_traceability_score
            )
            metrics["average_hallucination_rate"] = (
                system_metrics.average_hallucination_rate
            )
            metrics["average_llm_calls"] = system_metrics.average_llm_calls
            metrics["average_retrieval_calls"] = system_metrics.average_retrieval_calls
            metrics["average_latency_seconds"] = system_metrics.average_latency_seconds
            metrics["extended"] = compute_m9_extended_metrics(scored)
        else:
            metrics["accuracy"] = 0.0
            metrics["extended"] = compute_m9_extended_metrics([])
    except (Exception, SystemExit):
        metrics["error"] = "Metrics computation failed for this job."

    with _JOBS_LOCK:
        job["current_case"] = None
        job["metrics"] = metrics
        job["status"] = "done"
        job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def get_benchmark_job(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        return json.loads(json.dumps(job))  # deep copy snapshot


# --------------------------------------------------------------------------
# API payload builders (pure)
# --------------------------------------------------------------------------


def health_payload(user: dict[str, Any] | None = None) -> dict[str, Any]:
    units, _ = get_retrieval()
    # Build marker: module-load time of the running backend — lets
    # clients detect stale server processes (a server started before an
    # update reports an older build id and lacks newer endpoints).
    build = BUILD_ID
    # Provider availability is per-request: an authenticated user's stored
    # keys make providers usable even without server env vars.
    registry = provider_registry(user)
    preferred = "groq" if provider_is_available("groq", user) else "stub"
    defaults = {
        "provider": preferred,
        "model": default_model_for(preferred),
    }
    probe = db.db_health()
    return {
        "status": "ok",
        "build": build,
        "corpus_units": len(units),
        "providers": registry,
        "defaults": defaults,
        "db": {
            "connected": probe["connected"],
            "storage_mode": "cloud" if probe["connected"] else "local",
        },
    }


# --------------------------------------------------------------------------
# Provider-keys API payload builders (pure — the HTTP layer adds cookies)
# --------------------------------------------------------------------------

KEYS_SIGN_IN_MESSAGE = "Sign in to manage provider API keys."
KEYS_DB_DOWN_MESSAGE = (
    "Account service is unavailable — provider keys cannot be reached. "
    "Try again shortly."
)


def keys_listing_payload(user: dict[str, Any] | None) -> list[dict[str, Any]] | dict[str, Any]:
    """[{provider, set, masked, updated_at, source, env_set}] or error dict."""

    if user is None:
        return {"error": KEYS_SIGN_IN_MESSAGE, "status": 401}
    try:
        ensure_db_initialized()
        return keys.list_keys(_user_id(user))
    except db.DbUnavailable:
        return {"error": KEYS_DB_DOWN_MESSAGE, "status": 503, "db_down": True}


def keys_save_payload(
    user: dict[str, Any] | None, provider: Any, key: Any
) -> dict[str, Any]:
    if user is None:
        return {"error": KEYS_SIGN_IN_MESSAGE, "status": 401}

    # Save-time validation: reject typo'd/revoked keys immediately so a
    # bad key can never silently break an evaluation later. If the
    # provider is unreachable the key is still saved, with a warning.
    try:
        validation = models.validate_key(str(provider), key)
    except models.ModelsError as exc:
        if exc.status == 502:
            try:
                ensure_db_initialized()
                entry = keys.save_key(_user_id(user), provider, key)
            except db.DbUnavailable:
                return {
                    "error": KEYS_DB_DOWN_MESSAGE, "status": 503, "db_down": True,
                }
            except keys.KeysError as save_exc:
                return {"error": str(save_exc), "status": save_exc.status}
            return {
                "ok": True,
                "validated": False,
                "warning": (
                    "Saved, but the provider could not be reached to "
                    "verify the key — it will be checked on first use."
                ),
                **entry,
            }
        return {"error": str(exc), "status": exc.status, "validated": False}

    try:
        ensure_db_initialized()
        entry = keys.save_key(_user_id(user), provider, key)
    except db.DbUnavailable:
        return {"error": KEYS_DB_DOWN_MESSAGE, "status": 503, "db_down": True}
    except keys.KeysError as exc:
        return {"error": str(exc), "status": exc.status}
    return {
        "ok": True,
        "validated": True,
        "model_count": validation.get("model_count"),
        **entry,
    }


def keys_delete_payload(
    user: dict[str, Any] | None, provider: str
) -> dict[str, Any]:
    if user is None:
        return {"error": KEYS_SIGN_IN_MESSAGE, "status": 401}
    try:
        ensure_db_initialized()
        deleted = keys.delete_key(_user_id(user), provider)
    except db.DbUnavailable:
        return {"error": KEYS_DB_DOWN_MESSAGE, "status": 503, "db_down": True}
    except keys.KeysError as exc:
        return {"error": str(exc), "status": exc.status}
    if not deleted:
        return {"error": f"No saved key for '{provider}'.", "status": 404}
    return {"ok": True, "deleted": provider}


# --------------------------------------------------------------------------
# Model-listing API payload builder (pure — thin wrapper over webapp.models)
# --------------------------------------------------------------------------


def models_listing_payload(
    user: dict[str, Any] | None, provider: Any, refresh: bool = False
) -> dict[str, Any]:
    """``{"ok": True, provider, models, default, source}`` or a friendly
    error dict carrying an HTTP ``status`` (never keys / tracebacks)."""

    try:
        core = models.list_models(provider, user=user, refresh=refresh)
    except models.ModelsError as exc:
        return {"ok": False, "error": str(exc), "status": exc.status}
    core["default"] = default_model_for(provider)
    return core


# --------------------------------------------------------------------------
# HTTP layer (thin handlers only)
# --------------------------------------------------------------------------

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "OIMLConsole/1.0"
    protocol_version = "HTTP/1.1"
    timeout = SOCKET_TIMEOUT_SECONDS

    # -- plumbing ----------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:  # silence stdlib noise
        pass

    def _send_json(
        self,
        payload: Any,
        status: int = 200,
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in extra_headers or []:
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status)

    def _auth_user(self) -> dict[str, Any] | None:
        """Cookie → verified user row; None for guests / DB-down / bogus."""

        token = auth.get_session_token(self.headers.get("Cookie"))
        if not token:
            return None
        try:
            ensure_db_initialized()
            return auth.user_for_token(token)
        except db.DbUnavailable:
            return None

    def _require_json_content_type(self) -> None:
        """CSRF-light: mutating requests must be JSON (SameSite=Lax cookie)."""

        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise WebAppError("Content-Type must be application/json.", 415)

    def _read_json_body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise WebAppError("Request body must be JSON.", 400)
        if length > 5_000_000:
            raise WebAppError("Request body too large.", 413)
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            raise WebAppError("Request body is not valid JSON.", 400)

    def _serve_static(self, name: str) -> None:
        safe = Path(name).name  # refuse traversal
        path = STATIC_DIR / safe
        if not path.is_file():
            self._send_error_json(f"Not found: {name}", 404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type", _CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -- dispatch ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path == "/api/health":
                self._send_json(health_payload(self._auth_user()))
            elif path == "/api/auth/me":
                self._send_json(auth_me_payload(self._auth_user()))
            elif path == "/api/demo-case":
                self._send_json(DEMO_CASE)
            elif path == "/api/benchmark-cases":
                self._send_json(list_benchmark_cases())
            elif re.fullmatch(r"/api/benchmark-cases/[^/]+", path):
                case = get_benchmark_case(path.rsplit("/", 1)[-1])
                if case is None:
                    self._send_error_json("Benchmark case not found.", 404)
                else:
                    self._send_json(case)
            elif path == "/api/cases":
                user = self._auth_user()
                cases, storage = list_cases_for(user)
                self._send_json(cases, extra_headers=[("X-OIML-Storage", storage)])
            elif re.fullmatch(r"/api/cases/[^/]+", path):
                user = self._auth_user()
                uid = path.rsplit("/", 1)[-1]
                cases, _ = list_cases_for(user)
                for record in cases:
                    if record.get("uid") == uid:
                        self._send_json(record)
                        return
                self._send_error_json("Case not found.", 404)
            elif path == "/api/runs":
                user = self._auth_user()
                runs, storage = list_runs_for(user)
                self._send_json(runs, extra_headers=[("X-OIML-Storage", storage)])
            elif re.fullmatch(r"/api/runs/[^/]+", path):
                user = self._auth_user()
                run, storage = get_run_for(user, path.rsplit("/", 1)[-1])
                if run is None:
                    self._send_error_json("Run not found.", 404)
                else:
                    self._send_json(run, extra_headers=[("X-OIML-Storage", storage)])
            elif re.fullmatch(r"/api/benchmark/jobs/[^/]+", path):
                job = get_benchmark_job(path.rsplit("/", 1)[-1])
                if job is None:
                    self._send_error_json("Job not found.", 404)
                else:
                    self._send_json(job)
            elif path == "/api/keys":
                payload = keys_listing_payload(self._auth_user())
                if isinstance(payload, dict):
                    self._send_error_json(payload["error"], payload["status"])
                else:
                    self._send_json(payload)
            elif path == "/api/models":
                query = parse_qs(urlparse(self.path).query)
                provider = (query.get("provider") or [""])[0]
                refresh = (query.get("refresh") or [""])[0] in ("1", "true")
                payload = models_listing_payload(
                    self._auth_user(), provider, refresh
                )
                status = payload.pop("status", 200)
                self._send_json(payload, status=status)
            else:
                self._send_error_json(f"Unknown endpoint: {path}", 404)
        except WebAppError as exc:
            self._send_error_json(str(exc), exc.status)
        except Exception:
            self._send_error_json("Internal server error.", 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/auth/logout":
                self._require_json_content_type()
                token = auth.get_session_token(self.headers.get("Cookie"))
                payload = auth_logout_payload(token)
                self._send_json(
                    payload,
                    status=payload.get("status", 200),
                    extra_headers=[("Set-Cookie", cleared_session_cookie())],
                )
                return
            self._require_json_content_type()
            body = self._read_json_body()
            if not isinstance(body, dict):
                raise WebAppError("Request body must be a JSON object.", 400)
            if path == "/api/auth/signup":
                payload = auth_signup_payload(body.get("email"), body.get("password"))
                headers = (
                    [("Set-Cookie", session_cookie(payload["token"]))]
                    if "token" in payload
                    else None
                )
                self._send_json(
                    payload, status=payload.get("status", 200), extra_headers=headers
                )
            elif path == "/api/auth/login":
                payload = auth_login_payload(body.get("email"), body.get("password"))
                headers = (
                    [("Set-Cookie", session_cookie(payload["token"]))]
                    if "token" in payload
                    else None
                )
                self._send_json(
                    payload, status=payload.get("status", 200), extra_headers=headers
                )
            elif path == "/api/evaluate":
                user = self._auth_user()
                response = run_evaluation(
                    provider=body.get("provider", "stub"),
                    model=body.get("model"),
                    case=body.get("case"),
                    user=user,
                )
                status = 200 if response.get("ok") else 200
                self._send_json(response, status)
            elif path == "/api/cases":
                user = self._auth_user()
                case = body.get("case", body)
                case = validate_case(case)
                record, storage = save_case_for(user, case)
                self._send_json(
                    {**record, "storage": storage},
                    201,
                    extra_headers=[("X-OIML-Storage", storage)],
                )
            elif path == "/api/benchmark/run":
                user = self._auth_user()
                try:
                    job_id = start_benchmark_job(
                        provider=body.get("provider", "stub"),
                        model=body.get("model"),
                        case_ids=body.get("case_ids"),
                        user=user,
                    )
                except WebAppError as exc:
                    self._send_error_json(str(exc), exc.status)
                    return
                self._send_json({"job_id": job_id}, 202)
            else:
                self._send_error_json(f"Unknown endpoint: {path}", 404)
        except WebAppError as exc:
            self._send_error_json(str(exc), exc.status)
        except Exception:
            self._send_error_json("Internal server error.", 500)

    def do_PUT(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if re.fullmatch(r"/api/cases/[^/]+", path):
                self._require_json_content_type()
                user = self._auth_user()
                uid = path.rsplit("/", 1)[-1]
                body = self._read_json_body()
                case = validate_case(body.get("case", body))
                record, storage = update_case_for(user, uid, case)
                if record is None:
                    self._send_error_json("Case not found.", 404)
                else:
                    self._send_json(
                        {**record, "storage": storage},
                        extra_headers=[("X-OIML-Storage", storage)],
                    )
            elif path == "/api/keys":
                self._require_json_content_type()
                user = self._auth_user()
                body = self._read_json_body()
                if not isinstance(body, dict):
                    raise WebAppError("Request body must be a JSON object.", 400)
                payload = keys_save_payload(user, body.get("provider"), body.get("key"))
                self._send_json(payload, status=payload.get("status", 200))
            else:
                self._send_error_json(f"Unknown endpoint: {path}", 404)
        except WebAppError as exc:
            self._send_error_json(str(exc), exc.status)
        except Exception:
            self._send_error_json("Internal server error.", 500)

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if re.fullmatch(r"/api/cases/[^/]+", path):
                user = self._auth_user()
                uid = path.rsplit("/", 1)[-1]
                deleted, storage = delete_case_for(user, uid)
                if deleted:
                    self._send_json(
                        {"deleted": uid, "storage": storage},
                        extra_headers=[("X-OIML-Storage", storage)],
                    )
                else:
                    self._send_error_json("Case not found.", 404)
            elif re.fullmatch(r"/api/keys/[^/]+", path):
                user = self._auth_user()
                provider = path.rsplit("/", 1)[-1]
                payload = keys_delete_payload(user, provider)
                self._send_json(payload, status=payload.get("status", 200))
            else:
                self._send_error_json(f"Unknown endpoint: {path}", 404)
        except WebAppError as exc:
            self._send_error_json(str(exc), exc.status)
        except Exception:
            self._send_error_json("Internal server error.", 500)


def make_server(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), ApiHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OIML compliance research console")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)  # pipeline data paths are repo-relative

    print("Loading retrieval corpus (one-time, ~10 s) ...", flush=True)
    units, _ = get_retrieval()
    print(f"Corpus ready: {len(units)} OIML R 76-1:2006 retrieval units.", flush=True)

    probe = db.db_health(force=True)
    mode = "cloud (Neon PostgreSQL)" if probe["connected"] else "local files (no database reachable)"
    print(f"Storage mode: {mode}", flush=True)

    server = make_server(args.port)
    print(f"Console: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
