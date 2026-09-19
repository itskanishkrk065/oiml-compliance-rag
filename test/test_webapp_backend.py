"""Tests for the webapp backend (no sockets bound — pure functions only)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp import backend  # noqa: E402
from scripts.run_compliance_query import DEMO_CASE  # noqa: E402


@pytest.fixture()
def temp_data_dir(tmp_path, monkeypatch):
    """Point webapp persistence at a temp dir via the supported env var."""

    data_dir = tmp_path / "webapp-data"
    monkeypatch.setenv(backend.DATA_ENV_VAR, str(data_dir))
    return data_dir


# --------------------------------------------------------------------------
# 1. Health payload shape + provider availability logic
# --------------------------------------------------------------------------


class TestHealthPayload:
    def test_shape(self):
        payload = backend.health_payload()
        assert set(payload.keys()) >= {"status", "corpus_units", "providers", "defaults"}
        assert payload["status"] == "ok"
        assert payload["corpus_units"] == 1483  # complete OIML R 76-1:2006 corpus v2
        assert isinstance(payload["providers"], list)
        assert isinstance(payload["defaults"], dict)

    def test_provider_registry_entries(self):
        payload = backend.health_payload()
        by_id = {p["id"]: p for p in payload["providers"]}
        assert set(by_id) == {"stub", "groq", "cerebras", "gemini"}
        for pid, provider in by_id.items():
            assert set(provider.keys()) == {"id", "label", "available", "default_model"}
            assert isinstance(provider["available"], bool)
            assert provider["default_model"]

    def test_stub_always_available(self, monkeypatch):
        for var in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        assert backend.provider_is_available("stub") is True
        assert backend.provider_is_available("groq") is False
        assert backend.provider_is_available("cerebras") is False
        assert backend.provider_is_available("gemini") is False

    def test_live_provider_available_with_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
        assert backend.provider_is_available("groq") is True

    def test_groq_default_model_from_config(self):
        model = backend.default_model_for("groq")
        assert model == "qwen/qwen3.8-27b"

    def test_defaults_reference_available_provider(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        payload = backend.health_payload()
        pid = payload["defaults"]["provider"]
        by_id = {p["id"]: p for p in payload["providers"]}
        assert by_id[pid]["available"] is True
        assert payload["defaults"]["model"] == by_id[pid]["default_model"]


# --------------------------------------------------------------------------
# 2. Benchmark listing strips ground truth
# --------------------------------------------------------------------------


class TestBenchmarkListing:
    def test_listing_has_no_ground_truth(self):
        listing = backend.list_benchmark_cases()
        assert len(listing) == 12
        for entry in listing:
            assert set(entry.keys()) == {"case_id", "query", "category", "difficulty"}
            assert "ground_truth" not in entry
            assert "expected_decision" not in entry
            assert entry["category"]
            assert entry["difficulty"] in {"easy", "medium", "hard"}

    def test_listing_matches_benchmark_ids(self):
        with open(backend.BENCHMARK_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)["cases"]
        listed = {e["case_id"] for e in backend.list_benchmark_cases()}
        assert listed == {c["case_id"] for c in raw}

    def test_single_case_lookup_strips_ground_truth(self):
        case = backend.get_benchmark_case("COMP-001")
        assert case is not None
        assert case["case_id"] == "COMP-001"
        assert "ground_truth" not in case
        assert case["test_case"]["instrument"]["accuracy_class"] == "III"

    def test_expected_decision_lookup_server_side(self):
        assert backend.lookup_expected_decision("COMP-001") == "PASS"
        assert backend.lookup_expected_decision("NOPE") is None
        assert backend.lookup_expected_decision(None) is None

    def test_benchmark_file_unmodified(self):
        """The frozen benchmark must never be written to."""
        with open(backend.BENCHMARK_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        assert len(data["cases"]) == 12
        assert all("ground_truth" in c for c in data["cases"])


# --------------------------------------------------------------------------
# 3. Stub evaluation of the demo case + run persistence
# --------------------------------------------------------------------------


class TestStubEvaluation:
    def test_demo_case_passes_and_persists(self, temp_data_dir):
        response = backend.run_evaluation("stub", None, DEMO_CASE, root=temp_data_dir)
        assert response["ok"] is True
        assert response["run_id"]

        result = response["result"]
        assert result["predicted_decision"] == "PASS"
        for key in (
            "case_id",
            "predicted_decision",
            "identified_clauses",
            "identified_parameters",
            "iterations",
            "termination_reason",
            "traceability_score",
            "hallucination_rate",
            "llm_calls",
            "retrieval_calls",
            "latency_seconds",
        ):
            assert key in result
        assert result["identified_clauses"]
        assert response["retrieved_context"], "expected top-8 retrieved context"
        assert len(response["retrieved_context"]) <= 8
        first = response["retrieved_context"][0]
        assert {"clause_id", "snippet", "score", "unit_type"} <= set(first.keys())

        # Run persisted and listable
        runs = backend.list_runs(root=temp_data_dir)
        assert len(runs) == 1
        assert runs[0]["run_id"] == response["run_id"]
        assert runs[0]["predicted_decision"] == "PASS"
        full = backend.get_run(response["run_id"], root=temp_data_dir)
        assert full is not None
        assert full["provider"] == "stub"
        assert full["result"]["predicted_decision"] == "PASS"

    def test_expected_decision_attached_for_benchmark_case(self, temp_data_dir):
        case = backend.get_benchmark_case("COMP-001")
        response = backend.run_evaluation("stub", None, case, root=temp_data_dir)
        assert response["ok"] is True
        assert response["expected_decision"] == "PASS"

    def test_custom_case_id_gets_no_expected(self, temp_data_dir):
        case = json.loads(json.dumps(DEMO_CASE))
        case["case_id"] = "MY-OWN-1"
        case["test_case"]["case_id"] = "MY-OWN-1"
        response = backend.run_evaluation("stub", None, case, root=temp_data_dir)
        assert response["ok"] is True
        assert "expected_decision" not in response

    def test_retrieval_singleton_reused(self):
        u1, r1 = backend.get_retrieval()
        u2, r2 = backend.get_retrieval()
        assert u1 is u2 and r1 is r2


# --------------------------------------------------------------------------
# 4. Friendly error mapping
# --------------------------------------------------------------------------


class TestErrorMapping:
    def test_unknown_provider_is_friendly(self, temp_data_dir):
        response = backend.run_evaluation("openai", None, DEMO_CASE, root=temp_data_dir)
        assert response["ok"] is False
        assert "Unknown provider" in response["error"]
        assert "Traceback" not in response["error"]

    def test_malformed_case_maps_to_friendly(self, temp_data_dir):
        response = backend.run_evaluation("stub", None, {"no_query": True}, root=temp_data_dir)
        assert response["ok"] is False
        assert "query" in response["error"]

    def test_missing_test_case_fields_friendly(self, temp_data_dir):
        response = backend.run_evaluation(
            "stub", None, {"query": "x"}, root=temp_data_dir
        )
        assert response["ok"] is False
        assert "test_case" in response["error"]

    def test_quota_exception_maps_to_quota_message(self):
        err = backend.friendly_error(RuntimeError("HTTP 429: daily quota exhausted"))
        assert err == (
            "Provider daily quota exhausted — try another provider/model "
            "or wait for reset."
        )

    def test_systemexit_maps_to_message_without_prefix(self):
        err = backend.friendly_error(SystemExit("ERROR: GROQ_API_KEY is not set."))
        assert err == "GROQ_API_KEY is not set."
        assert "ERROR:" not in err

    def test_keyerror_names_the_field(self):
        err = backend.friendly_error(KeyError("test_case"))
        assert "test_case" in err

    def test_generic_exception_never_leaks_traceback(self):
        err = backend.friendly_error(ValueError("some internal detail"))
        assert "ValueError" in err or "failed" in err.lower()
        assert "Traceback" not in err
        assert "some internal detail" not in err  # internals not echoed

    def test_case_with_missing_nested_field_is_caught(self, temp_data_dir):
        """A case that trips a KeyError inside the pipeline returns a
        friendly message instead of raising."""
        broken = {
            "case_id": "BROKEN-1",
            "query": "Evaluate compliance.",
            "test_case": {
                "case_id": "BROKEN-1",
                "instrument": {"accuracy_class": "III"},
                "test_data": {},
                "evidence": [
                    {"evidence_id": "e1", "evidence_type": "not_a_real_type"}
                ],
            },
        }
        response = backend.run_evaluation("stub", None, broken, root=temp_data_dir)
        assert response["ok"] is False
        assert response["error"]
        assert "Traceback" not in response["error"]


# --------------------------------------------------------------------------
# 5. Case library CRUD round-trip (temp data dir via env var)
# --------------------------------------------------------------------------


class TestCaseLibraryCrud:
    def test_round_trip(self, temp_data_dir):
        # Create
        case = json.loads(json.dumps(DEMO_CASE))
        case["case_id"] = "LIB-001"
        case["test_case"]["case_id"] = "LIB-001"
        record = backend.save_case(case)
        assert record["uid"]
        assert record["saved_at"]
        assert record["case"]["case_id"] == "LIB-001"

        # Read (env-var-backed root)
        listing = backend.list_cases()
        assert [r["uid"] for r in listing] == [record["uid"]]
        assert listing[0]["case"]["query"] == case["query"]

        # Update
        case["query"] = "Updated query text."
        updated = backend.update_case(record["uid"], case)
        assert updated is not None
        assert updated["case"]["query"] == "Updated query text."
        assert backend.list_cases()[0]["case"]["query"] == "Updated query text."

        # Update missing uid
        assert backend.update_case("does-not-exist", case) is None

        # Delete
        assert backend.delete_case(record["uid"]) is True
        assert backend.list_cases() == []
        assert backend.delete_case(record["uid"]) is False

    def test_persists_across_instances_on_disk(self, temp_data_dir):
        case = json.loads(json.dumps(DEMO_CASE))
        case["case_id"] = "LIB-002"
        backend.save_case(case)
        # File actually written where the env var points.
        cases_file = temp_data_dir / "cases.json"
        assert cases_file.exists()
        on_disk = json.loads(cases_file.read_text(encoding="utf-8"))
        assert on_disk[0]["case"]["case_id"] == "LIB-002"


class TestRunHistoryBounds:
    def test_runs_sorted_newest_first_and_pruned(self, temp_data_dir):
        for i in range(3):
            backend.save_run(
                {
                    "run_id": f"run-x{i}",
                    "timestamp": f"2026-01-0{i + 1}T00:00:00Z",
                    "provider": "stub",
                    "model": "offline-stub",
                    "case": {"case_id": f"C{i}"},
                    "result": {"predicted_decision": "PASS"},
                    "expected_decision": None,
                },
                root=temp_data_dir,
            )
        runs = backend.list_runs(root=temp_data_dir)
        assert [r["run_id"] for r in runs] == ["run-x2", "run-x1", "run-x0"]
        assert len(list((temp_data_dir / "runs").glob("*.json"))) == 3


class TestBenchmarkJob:
    def test_stub_job_completes_with_metrics(self, temp_data_dir):
        job_id = backend.start_benchmark_job("stub", None, ["COMP-001", "COMP-002"])
        assert job_id
        # Poll until done (stub is fast and offline).
        import time

        for _ in range(120):
            job = backend.get_benchmark_job(job_id)
            if job["status"] == "done":
                break
            time.sleep(0.25)
        else:
            pytest.fail("benchmark job did not finish")

        assert job["completed"] == 2
        assert job["total"] == 2
        per_case = {row["case_id"]: row for row in job["per_case"]}
        assert set(per_case) == {"COMP-001", "COMP-002"}
        for row in job["per_case"]:
            assert row["predicted"]  # stub always produces a prediction
            assert row["ok"] == (row["predicted"] == row["expected"])
        metrics = job["metrics"]
        assert metrics["total_cases"] == 2
        assert metrics["scored_cases"] == 2
        assert "accuracy" in metrics
        assert "confusion_matrix" in metrics
        assert "extended" in metrics
        assert set(metrics["confusion_matrix"]) == {"PASS", "FAIL", "INSUFFICIENT_DATA"}

    def test_unknown_job_returns_none(self):
        assert backend.get_benchmark_job("nope") is None

    def test_unknown_case_ids_rejected(self):
        with pytest.raises(backend.WebAppError):
            backend.start_benchmark_job("stub", None, ["NOT-A-CASE"])
