"""
M9 — No Case-Hardcoding Audit (test O).

Statically verifies that the production logic contains no
benchmark-specific case IDs and no access to benchmark ground truth.

Scope:
    - production packages: evaluation/, agent/, llm/, evidence/
    - shared schemas: scripts/schema_v1.py, scripts/reasoning_schema.py

Excluded (by design, not production pipeline logic):
    - benchmark data files under data/
    - experiment runners (scripts/run_*.py) which legitimately read
      case IDs from the CLI / benchmark for experiment bookkeeping
    - legacy diagnostic tooling (e.g. run_m8_4_pilot.py) and the
      thesis-report generator (prose)
    - tests
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

PRODUCTION_PATHS = [
    REPO_ROOT / "evaluation",
    REPO_ROOT / "agent",
    REPO_ROOT / "llm",
    REPO_ROOT / "evidence",
    REPO_ROOT / "retrieval",
    REPO_ROOT / "scripts" / "schema_v1.py",
    REPO_ROOT / "scripts" / "reasoning_schema.py",
]

CASE_ID_PATTERN = re.compile(r"COMP-\d+", re.IGNORECASE)

# Production compliance systems must never read benchmark ground truth
# (only runners/metrics may, for scoring).
GROUND_TRUTH_ACCESS_PATTERN = re.compile(r"ground_truth")


def _production_files():
    for path in PRODUCTION_PATHS:
        if path.is_file():
            yield path
        else:
            for py in sorted(path.rglob("*.py")):
                if "__pycache__" in py.parts:
                    continue
                yield py


def test_no_benchmark_case_ids_in_production_logic():
    violations = []
    for path in _production_files():
        content = path.read_text(encoding="utf-8")
        for match in CASE_ID_PATTERN.finditer(content):
            violations.append(f"{path.relative_to(REPO_ROOT)}: '{match.group(0)}'")

    assert not violations, (
        "Benchmark case IDs must not appear in production logic: "
        + "; ".join(violations)
    )


def test_compliance_systems_do_not_read_ground_truth():
    # Only the four system implementations are checked here: they must
    # decide from the test case alone, never from expected decisions.
    system_files = [
        REPO_ROOT / "evaluation" / "system_a_rule_based.py",
        REPO_ROOT / "evaluation" / "system_b_standalone_llm.py",
        REPO_ROOT / "evaluation" / "system_c_conventional_rag.py",
        REPO_ROOT / "evaluation" / "system_d_agentic_rag.py",
    ]

    violations = []
    for path in system_files:
        content = path.read_text(encoding="utf-8")
        if GROUND_TRUTH_ACCESS_PATTERN.search(content):
            violations.append(str(path.relative_to(REPO_ROOT)))

    assert not violations, (
        "Compliance systems must not access benchmark ground truth: "
        + "; ".join(violations)
    )


def test_no_expected_decision_literals_in_production_logic():
    # Guard against comparing against expected decisions anywhere in
    # the production packages (stricter than case-ID matching).
    #
    # Allowlist: metrics/scoring modules legitimately consume expected
    # decisions AFTER a system has produced its prediction. They never
    # participate in producing the prediction itself.
    scoring_allowlist = {
        REPO_ROOT / "evaluation" / "compliance_metrics.py",
    }

    pattern = re.compile(r"expected_decision")
    violations = []

    for path in _production_files():
        if path in scoring_allowlist:
            continue
        content = path.read_text(encoding="utf-8")
        if pattern.search(content):
            violations.append(str(path.relative_to(REPO_ROOT)))

    assert not violations, (
        "expected_decision must not be referenced by production logic: "
        + "; ".join(violations)
    )


def test_no_hardcoded_api_keys_in_production_logic():
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
    violations = []

    for path in _production_files():
        content = path.read_text(encoding="utf-8")
        if pattern.search(content):
            violations.append(str(path.relative_to(REPO_ROOT)))

    assert not violations, "API keys must never be hardcoded: " + "; ".join(violations)
