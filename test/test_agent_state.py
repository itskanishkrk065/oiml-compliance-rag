from agent.agent_state import (
    ActionHistoryEntry,
    ActionValidationStatus,
    AgentState,
    AgentStatus,
    DecisionStatus,
    ExecutionStatus,
    RetrievalHistoryEntry,
)


def make_state() -> AgentState:
    return AgentState(
        run_id="M6-TEST-001",
        case={"case_id": "TEST-001"},
        query="Evaluate compliance with OIML R 76.",
    )


def test_initial_state():
    state = make_state()

    assert state.run_id == "M6-TEST-001"
    assert state.status == AgentStatus.INITIALIZING
    assert state.decision is None

    assert state.iteration == 0
    assert state.retrieval_calls == 0
    assert state.invalid_action_attempts == 0

    assert state.retrieved_context == []
    assert state.reasoning_outputs == []
    assert state.unresolved_items == []

    assert state.retrieval_history == []
    assert state.action_history == []

    assert not state.is_terminal()


def test_terminal_status_detection():
    state = make_state()

    terminal_statuses = {
        AgentStatus.COMPLETED,
        AgentStatus.INSUFFICIENT_DATA,
        AgentStatus.INSUFFICIENT_CONTEXT,
        AgentStatus.INVALID,
        AgentStatus.FAILED,
        AgentStatus.BUDGET_EXCEEDED,
    }

    for status in terminal_statuses:
        state.status = status
        assert state.is_terminal()


def test_non_terminal_status_detection():
    state = make_state()

    non_terminal_statuses = {
        AgentStatus.INITIALIZING,
        AgentStatus.RETRIEVING,
        AgentStatus.REASONING,
        AgentStatus.VALIDATING,
        AgentStatus.NEEDS_RETRIEVAL,
        AgentStatus.READY_FOR_VERIFICATION,
        AgentStatus.VERIFYING,
    }

    for status in non_terminal_statuses:
        state.status = status
        assert not state.is_terminal()


def test_retrieval_history_fingerprint_is_deterministic():
    entry = RetrievalHistoryEntry(
        iteration=1,
        strategy="DIRECT_CLAUSE",
        query="  Maximum   permissible error ",
        requested_clause_ids=("3.5.1", "3.1.2"),
    )

    assert (
        entry.fingerprint()
        == "direct_clause|maximum permissible error|3.1.2,3.5.1"
    )


def test_duplicate_retrieval_detection():
    state = make_state()

    entry = RetrievalHistoryEntry(
        iteration=1,
        strategy="DIRECT_CLAUSE",
        query="MPE for class III",
        requested_clause_ids=("3.5.1",),
    )

    state.add_retrieval_history(entry)

    assert state.has_retrieval_fingerprint(
        "direct_clause|mpe for class iii|3.5.1"
    )

    assert not state.has_retrieval_fingerprint(
        "direct_clause|different query|3.5.1"
    )


def test_retrieval_history_is_appended():
    state = make_state()

    first = RetrievalHistoryEntry(
        iteration=1,
        strategy="DIRECT_CLAUSE",
        query="3.5.1",
        requested_clause_ids=("3.5.1",),
    )

    second = RetrievalHistoryEntry(
        iteration=2,
        strategy="RELATIONSHIP_EXPANSION",
        query="dependencies",
        requested_clause_ids=("3.5.1",),
    )

    state.add_retrieval_history(first)
    state.add_retrieval_history(second)

    assert len(state.retrieval_history) == 2
    assert state.retrieval_history[0] == first
    assert state.retrieval_history[1] == second


def test_action_history_is_appended():
    state = make_state()

    entry = ActionHistoryEntry(
        action_id="A001",
        iteration=1,
        action_type="retrieve",
        reason="Missing regulatory context.",
        validation_status=ActionValidationStatus.VALID,
        execution_status=ExecutionStatus.EXECUTED,
    )

    state.add_action_history(entry)

    assert len(state.action_history) == 1
    assert state.action_history[0].action_id == "A001"
    assert state.action_history[0].action_type == "retrieve"


def test_error_is_recorded():
    state = make_state()

    state.add_error("Retrieval service unavailable.")

    assert state.errors == [
        "Retrieval service unavailable."
    ]


def test_terminate_completed_with_pass_decision():
    state = make_state()

    state.terminate(
        AgentStatus.COMPLETED,
        "Verification completed successfully.",
        DecisionStatus.PASS,
    )

    assert state.status == AgentStatus.COMPLETED
    assert state.decision == DecisionStatus.PASS
    assert state.terminal_reason == (
        "Verification completed successfully."
    )
    assert state.is_terminal()


def test_terminate_insufficient_data():
    state = make_state()

    state.terminate(
        AgentStatus.INSUFFICIENT_DATA,
        "Observed error is missing.",
        DecisionStatus.INSUFFICIENT_DATA,
    )

    assert state.status == AgentStatus.INSUFFICIENT_DATA
    assert state.decision == DecisionStatus.INSUFFICIENT_DATA
    assert state.is_terminal()


def test_terminate_rejects_non_terminal_status():
    state = make_state()

    try:
        state.terminate(
            AgentStatus.REASONING,
            "This should not be allowed.",
        )
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "not a terminal status" in str(exc)


def test_retrieval_history_entry_is_immutable():
    entry = RetrievalHistoryEntry(
        iteration=1,
        strategy="DIRECT_CLAUSE",
        query="3.5.1",
    )

    try:
        entry.iteration = 2
        assert False, "Expected FrozenInstanceError"
    except Exception:
        pass