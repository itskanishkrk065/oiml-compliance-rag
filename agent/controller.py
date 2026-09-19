from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from agent.agent_action import AgentAction
from agent.action_executor import ActionExecutor
from agent.agent_state import (
    AgentState,
    AgentStatus,
    DecisionStatus,
    RetrievalHistoryEntry,
)
from agent.retrieval_planner import (
    RetrievalPlan,
    RetrievalPlanner,
    RetrievalStrategy,
)


MAX_AGENT_ITERATIONS = 5
MAX_RETRIEVAL_CALLS = 8
MAX_INVALID_ACTION_RETRIES = 2


@dataclass
class AgentRunResult:
    run_id: str
    status: AgentStatus
    decision: Optional[DecisionStatus]
    terminal_reason: Optional[str]
    state: AgentState
    trace: list[dict[str, Any]] = field(default_factory=list)


class AgentController:
    """
    Central M6 orchestration controller.

    Coordinates:

        M4 retrieval
        M4 relationship expansion
        M5 reasoning
        M5 reasoning validation
        M6 retrieval planning
        M3 deterministic evaluation
        M7 evidence verification

    The controller does not interpret OIML requirements or perform
    compliance arithmetic itself.
    """

    def __init__(
        self,
        retriever: Any = None,
        relationship_expander: Any = None,
        reasoner: Any = None,
        reasoning_validator: Any = None,
        evaluator: Any = None,
        evidence_verifier: Any = None,
        canonicalizer: Any = None,
        retrieval_planner: Optional[RetrievalPlanner] = None,
        action_executor: Optional[ActionExecutor] = None,
        max_iterations: int = MAX_AGENT_ITERATIONS,
        max_retrieval_calls: int = MAX_RETRIEVAL_CALLS,
        max_invalid_action_retries: int = MAX_INVALID_ACTION_RETRIES,
    ) -> None:

        self.retriever = retriever
        self.relationship_expander = relationship_expander
        self.reasoner = reasoner
        self.reasoning_validator = reasoning_validator
        self.evaluator = evaluator
        self.evidence_verifier = evidence_verifier
        self.canonicalizer = canonicalizer

        self.retrieval_planner = (
            retrieval_planner
            if retrieval_planner is not None
            else RetrievalPlanner()
        )

        self.action_executor = (
            action_executor
            if action_executor is not None
            else ActionExecutor(
                max_invalid_action_retries=(
                    max_invalid_action_retries
                )
            )
        )

        self.max_iterations = max_iterations
        self.max_retrieval_calls = max_retrieval_calls
        self.max_invalid_action_retries = (
            max_invalid_action_retries
        )

        self._trace: list[dict[str, Any]] = []

    # ==================================================================
    # PUBLIC API
    # ==================================================================

    def run(
        self,
        query: str,
        case: Any,
    ) -> AgentRunResult:

        run_id = str(uuid4())

        state = AgentState(
            run_id=run_id,
            case=case,
            query=query,
        )

        self._trace = []

        self._record(
            state,
            "run_started",
            query=query,
        )

        try:
            return self._run_loop(state)

        except Exception as exc:

            state.add_error(str(exc))

            self._terminate(
                state,
                AgentStatus.FAILED,
                "Unhandled controller error.",
                DecisionStatus.INSUFFICIENT_DATA,
            )

            return self._result(state)

    # ==================================================================
    # MAIN LOOP
    # ==================================================================

    def _run_loop(
        self,
        state: AgentState,
    ) -> AgentRunResult:

        while not state.is_terminal():

            if state.iteration >= self.max_iterations:

                self._terminate(
                    state,
                    AgentStatus.BUDGET_EXCEEDED,
                    "Maximum agent iterations exceeded.",
                    DecisionStatus.INSUFFICIENT_DATA,
                )

                break

            state.iteration += 1

            self._record(
                state,
                "iteration_started",
                iteration=state.iteration,
            )

            # ----------------------------------------------------------
            # INITIAL RETRIEVAL
            # ----------------------------------------------------------

            if not state.retrieved_context:

                self._transition(
                    state,
                    AgentStatus.RETRIEVING,
                )

                plan = self._initial_plan(state)

                if plan is None:

                    self._terminate(
                        state,
                        AgentStatus.INSUFFICIENT_CONTEXT,
                        "No initial retrieval plan available.",
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

                retrieval_result = (
                    self._execute_retrieval(
                        state,
                        plan,
                    )
                )

                if state.is_terminal():
                    break

                if (
                    not retrieval_result
                    and not state.retrieved_context
                ):

                    self._terminate(
                        state,
                        AgentStatus.INSUFFICIENT_CONTEXT,
                        (
                            "Initial regulatory retrieval "
                            "returned no usable context."
                        ),
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

            # ----------------------------------------------------------
            # REASONING
            # ----------------------------------------------------------

            self._transition(
                state,
                AgentStatus.REASONING,
            )

            reasoning_output = self._reason(state)

            if reasoning_output is None:

                self._terminate(
                    state,
                    AgentStatus.FAILED,
                    "Reasoner returned no output.",
                    DecisionStatus.INSUFFICIENT_DATA,
                )

                break

            if self.canonicalizer is not None:

                reasoning_output = self._canonicalize(
                    reasoning_output
                )

                if reasoning_output is None:

                    self._terminate(
                        state,
                        AgentStatus.FAILED,
                        (
                            "Reasoning output could not "
                            "be canonicalized."
                        ),
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

            state.reasoning_outputs.append(
                reasoning_output
            )

            self._update_identified_information(
                state,
                reasoning_output,
            )

            # ----------------------------------------------------------
            # REASONING VALIDATION
            # ----------------------------------------------------------

            self._transition(
                state,
                AgentStatus.VALIDATING,
            )

            validation_status = (
                self._validate_reasoning(
                    state,
                    reasoning_output,
                )
            )

            self._record(
                state,
                "reasoning_validated",
                validation_status=validation_status,
            )

            if validation_status == "INVALID":

                self._terminate(
                    state,
                    AgentStatus.INVALID,
                    "Reasoning validation failed.",
                    DecisionStatus.INSUFFICIENT_DATA,
                )

                break

            if validation_status == "INSUFFICIENT_CONTEXT":

                self._transition(
                    state,
                    AgentStatus.NEEDS_RETRIEVAL,
                )

                retrieval_result = (
                    self._retrieve_for_unresolved(
                        state
                    )
                )

                if state.is_terminal():
                    break

                if not retrieval_result:

                    self._terminate(
                        state,
                        AgentStatus.INSUFFICIENT_CONTEXT,
                        (
                            "Required regulatory context "
                            "could not be acquired."
                        ),
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

                continue

            if validation_status == "INSUFFICIENT_DATA":

                self._transition(
                    state,
                    AgentStatus.NEEDS_RETRIEVAL,
                )

                retrieval_result = (
                    self._retrieve_for_unresolved(
                        state
                    )
                )

                if state.is_terminal():
                    break

                if not retrieval_result:

                    self._terminate(
                        state,
                        AgentStatus.INSUFFICIENT_DATA,
                        (
                            "Required test data or evidence "
                            "is unavailable."
                        ),
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

                continue

            # ----------------------------------------------------------
            # VERIFICATION GATE
            # ----------------------------------------------------------

            if not self._verification_gate(state):

                self._transition(
                    state,
                    AgentStatus.NEEDS_RETRIEVAL,
                )

                retrieval_result = (
                    self._retrieve_for_unresolved(
                        state
                    )
                )

                if state.is_terminal():
                    break

                if not retrieval_result:

                    self._terminate(
                        state,
                        AgentStatus.INSUFFICIENT_DATA,
                        (
                            "Verification gate could not "
                            "be satisfied."
                        ),
                        DecisionStatus.INSUFFICIENT_DATA,
                    )

                    break

                continue

            self._transition(
                state,
                AgentStatus.READY_FOR_VERIFICATION,
            )

            # ----------------------------------------------------------
            # VERIFICATION
            # ----------------------------------------------------------

            self._transition(
                state,
                AgentStatus.VERIFYING,
            )

            decision = self._verify(
                state,
                reasoning_output,
            )

            if decision is None:

                self._terminate(
                    state,
                    AgentStatus.FAILED,
                    (
                        "Verification did not produce "
                        "a valid decision."
                    ),
                    DecisionStatus.INSUFFICIENT_DATA,
                )

                break

            self._terminate(
                state,
                AgentStatus.COMPLETED,
                "Verification completed.",
                decision,
            )

            break

        return self._result(state)

    # ==================================================================
    # ACTION EXECUTION BOUNDARY
    # ==================================================================

    def _execute_action(
        self,
        state: AgentState,
        action: AgentAction,
    ) -> Any:
        """
        Route one agent action through the deterministic action
        validation/execution boundary.

        The controller supplies the execution callback, but the
        ActionExecutor and ActionValidator decide whether the action
        is allowed to execute.

        This boundary does not grant the LLM compliance authority.
        Compliance remains determined by M3/M7.
        """

        known_clause_ids = set(
            state.identified_requirements
        )

        known_parameter_ids = set(
            state.identified_parameters
        )

        known_evidence_ids = set(
            state.identified_evidence
        )

        result = self.action_executor.execute(
            action=action,
            state=state,
            executor=self._execute_validated_action,
            known_clause_ids=known_clause_ids,
            known_parameter_ids=known_parameter_ids,
            known_evidence_ids=known_evidence_ids,
            verification_ready=(
                self._verification_gate(state)
            ),
            stop_allowed=(
                self._verification_gate(state)
            ),
        )

        if result.terminal:
            self._record(
                state,
                "action_execution_terminal",
                action_type=(
                    action.action_type.value
                ),
                reason=getattr(
                    result,
                    "execution_error",
                    None,
                ),
            )

        return result

    def _execute_validated_action(
        self,
        action: AgentAction,
        state: AgentState,
    ) -> Any:
        """
        Execute an action that has already passed deterministic
        validation.

        This method intentionally contains no compliance authority.
        It only dispatches to existing controller operations.
        """

        if action.action_type.value == "retrieve":
            plan = RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID_SEARCH,
                reason=action.reason,
                query=action.query or "",
                clause_ids=action.clause_ids,
                parameter_ids=action.parameter_ids,
                evidence_ids=action.evidence_ids,
            )

            return self._execute_retrieval(
                state,
                plan,
            )

        if action.action_type.value == "expand":
            plan = RetrievalPlan(
                strategy=RetrievalStrategy.RELATIONSHIP_EXPANSION,
                reason=action.reason,
                query=action.query or "",
                clause_ids=action.clause_ids,
                parameter_ids=action.parameter_ids,
                evidence_ids=action.evidence_ids,
            )

            return self._execute_retrieval(
                state,
                plan,
            )

        if action.action_type.value == "inspect_data":
            plan = RetrievalPlan(
                strategy=RetrievalStrategy.DATA_INSPECTION,
                reason=action.reason,
                query=action.query or "",
                clause_ids=action.clause_ids,
                parameter_ids=action.parameter_ids,
                evidence_ids=action.evidence_ids,
            )

            return self._execute_retrieval(
                state,
                plan,
            )

        if action.action_type.value == "reason":
            self._transition(
                state,
                AgentStatus.REASONING,
            )

            return self._reason(state)

        if action.action_type.value == "verify":
            return self._verify(
                state,
                (
                    state.reasoning_outputs[-1]
                    if state.reasoning_outputs
                    else None
                ),
            )

        if action.action_type.value == "stop":
            return None

        if action.action_type.value == "fail":
            self._terminate(
                state,
                AgentStatus.FAILED,
                action.reason,
                DecisionStatus.INSUFFICIENT_DATA,
            )

            return None

        return None

    # ==================================================================
    # ACTION-DRIVEN LOOP
    # ==================================================================

    def _run_action_loop(
        self,
        query: str,
        case: Any,
        actions: list[AgentAction],
    ) -> AgentRunResult:
        """
        Execute a controlled sequence of AgentAction proposals.

        This is the M6.13 action-driven orchestration boundary.

        The loop deliberately does not interpret actions itself as
        trusted commands. Every action is routed through
        ActionExecutor, which performs deterministic validation before
        invoking the controller execution callback.

        This method is intentionally separate from the established
        _run_loop() until the action-driven architecture has been
        validated independently.
        """

        run_id = str(uuid4())

        state = AgentState(
            run_id=run_id,
            case=case,
            query=query,
        )

        self._trace = []

        self._record(
            state,
            "action_loop_started",
            query=query,
            action_count=len(actions),
        )

        try:

            for action in actions:

                if state.is_terminal():
                    break

                self._record(
                    state,
                    "action_proposed",
                    action_type=(
                        action.action_type.value
                    ),
                    reason=action.reason,
                )

                result = self._execute_action(
                    state,
                    action,
                )

                if result.terminal:
                    break

            if not state.is_terminal():

                self._record(
                    state,
                    "action_loop_completed",
                )

            return self._result(state)

        except Exception as exc:

            state.add_error(str(exc))

            self._terminate(
                state,
                AgentStatus.FAILED,
                "Unhandled action-loop error.",
                DecisionStatus.INSUFFICIENT_DATA,
            )

            return self._result(state)

    # ==================================================================
    # INITIAL RETRIEVAL
    # ==================================================================

    def _initial_plan(
        self,
        state: AgentState,
    ) -> RetrievalPlan:

        return RetrievalPlan(
            strategy=RetrievalStrategy.HYBRID_SEARCH,
            reason="Initial regulatory retrieval.",
            query=state.query,
        )

    # ==================================================================
    # TARGETED RETRIEVAL
    # ==================================================================

    def _retrieve_for_unresolved(
        self,
        state: AgentState,
    ) -> bool:

        if hasattr(
            self.retrieval_planner,
            "plan_all",
        ):

            plans = self.retrieval_planner.plan_all(
                state.unresolved_items,
                state,
            )

        elif hasattr(
            self.retrieval_planner,
            "plan",
        ):

            plan = self.retrieval_planner.plan(
                state.unresolved_items,
                state,
            )

            plans = (
                [plan]
                if plan is not None
                else []
            )

        else:

            return False

        if not plans:
            return False

        for plan in plans:

            result = self._execute_retrieval(
                state,
                plan,
            )

            if state.is_terminal():
                return False

            if result:
                return True

        return False

    def _execute_retrieval(
        self,
        state: AgentState,
        plan: RetrievalPlan,
    ) -> bool:

        if (
            state.retrieval_calls
            >= self.max_retrieval_calls
        ):

            self._terminate(
                state,
                AgentStatus.BUDGET_EXCEEDED,
                "Maximum retrieval-call budget exceeded.",
                DecisionStatus.INSUFFICIENT_DATA,
            )

            return False

        fingerprint = plan.fingerprint()

        if state.has_retrieval_fingerprint(
            fingerprint
        ):

            self._record(
                state,
                "retrieval_skipped_duplicate",
                fingerprint=fingerprint,
            )

            return False

        state.retrieval_calls += 1

        self._transition(
            state,
            AgentStatus.RETRIEVING,
        )

        self._record(
            state,
            "retrieval_started",
            strategy=plan.strategy.value,
            query=plan.query,
            clause_ids=list(
                plan.clause_ids
            ),
            parameter_ids=list(
                plan.parameter_ids
            ),
            evidence_ids=list(
                plan.evidence_ids
            ),
        )

        try:

            result = self._execute_plan(
                state,
                plan,
            )

        except Exception as exc:

            state.add_error(str(exc))

            state.add_retrieval_history(
                RetrievalHistoryEntry(
                    iteration=state.iteration,
                    strategy=plan.strategy.value,
                    query=plan.query,
                    requested_clause_ids=(
                        plan.clause_ids
                    ),
                    returned_clause_ids=(),
                    result_count=0,
                    outcome="FAILED",
                )
            )

            self._record(
                state,
                "retrieval_failed",
                error=str(exc),
            )

            return False

        items = self._normalize_result(
            result
        )

        existing = {
            self._context_key(item)
            for item in state.retrieved_context
        }

        added = 0
        returned_clause_ids = []

        for item in items:

            key = self._context_key(
                item
            )

            if key not in existing:

                state.retrieved_context.append(
                    item
                )

                existing.add(key)
                added += 1

            clause_id = self._get_value(
                item,
                "clause_id",
            )

            if clause_id:
                returned_clause_ids.append(
                    str(clause_id)
                )

        state.add_retrieval_history(
            RetrievalHistoryEntry(
                iteration=state.iteration,
                strategy=plan.strategy.value,
                query=plan.query,
                requested_clause_ids=(
                    plan.clause_ids
                ),
                returned_clause_ids=tuple(
                    sorted(
                        set(
                            returned_clause_ids
                        )
                    )
                ),
                result_count=len(items),
                outcome=(
                    "SUCCESS"
                    if items
                    else "EMPTY"
                ),
            )
        )

        self._record(
            state,
            "retrieval_completed",
            result_count=len(items),
            added_context=added,
        )

        return bool(items)

    def _execute_plan(
        self,
        state: AgentState,
        plan: RetrievalPlan,
    ) -> Any:

        if (
            plan.strategy
            == RetrievalStrategy.DATA_INSPECTION
        ):
            return self._inspect_data(
                state,
                plan,
            )

        if (
            plan.strategy
            == RetrievalStrategy.RELATIONSHIP_EXPANSION
        ):

            if self.relationship_expander is None:
                return []

            if hasattr(
                self.relationship_expander,
                "expand",
            ):

                return (
                    self.relationship_expander.expand(
                        plan.clause_ids
                    )
                )

            if callable(
                self.relationship_expander
            ):

                return (
                    self.relationship_expander(
                        plan.clause_ids
                    )
                )

            return []

        if plan.strategy in {
            RetrievalStrategy.DIRECT_CLAUSE,
            RetrievalStrategy.HYBRID_SEARCH,
        }:

            if self.retriever is None:
                return []

            if hasattr(
                self.retriever,
                "retrieve",
            ):

                try:

                    return self.retriever.retrieve(
                        query=plan.query,
                        clause_ids=plan.clause_ids,
                    )

                except TypeError:

                    return self.retriever.retrieve(
                        plan.query
                    )

            if callable(
                self.retriever
            ):

                return self.retriever(
                    plan.query
                )

            return []

        return []

    def _inspect_data(
        self,
        state: AgentState,
        plan: RetrievalPlan,
    ) -> list[Any]:

        case = state.case

        test_data = self._get_value(
            case,
            "test_data",
            {},
        )

        evidence = self._get_value(
            case,
            "evidence",
            {},
        )

        result = []

        if isinstance(
            test_data,
            dict,
        ):

            for parameter_id in (
                plan.parameter_ids
            ):

                if parameter_id in test_data:

                    result.append(
                        {
                            "type": "parameter",
                            "parameter_id": (
                                parameter_id
                            ),
                            "value": test_data[
                                parameter_id
                            ],
                        }
                    )

        if isinstance(
            evidence,
            dict,
        ):

            for evidence_id in (
                plan.evidence_ids
            ):

                if evidence_id in evidence:

                    result.append(
                        {
                            "type": "evidence",
                            "evidence_id": (
                                evidence_id
                            ),
                            "value": evidence[
                                evidence_id
                            ],
                        }
                    )

        return result

    # ==================================================================
    # REASONING
    # ==================================================================

    def _reason(
        self,
        state: AgentState,
    ) -> Any:

        if self.reasoner is None:
            return None

        if hasattr(
            self.reasoner,
            "reason",
        ):

            return self.reasoner.reason(
                query=state.query,
                case=state.case,
                retrieved_context=(
                    state.retrieved_context
                ),
            )

        if callable(
            self.reasoner
        ):

            return self.reasoner(
                state.query,
                state.case,
                state.retrieved_context,
            )

        return None

    def _canonicalize(
        self,
        reasoning_output: Any,
    ) -> Any:

        if hasattr(
            self.canonicalizer,
            "canonicalize",
        ):

            return (
                self.canonicalizer.canonicalize(
                    reasoning_output
                )
            )

        if callable(
            self.canonicalizer
        ):

            return self.canonicalizer(
                reasoning_output
            )

        return reasoning_output

    # ==================================================================
    # INFORMATION EXTRACTION
    # ==================================================================

    def _update_identified_information(
        self,
        state: AgentState,
        reasoning_output: Any,
    ) -> None:

        requirements = self._get_value(
            reasoning_output,
            "requirements",
            [],
        )

        if not isinstance(
            requirements,
            list,
        ):
            return

        for requirement in requirements:

            clause_id = self._get_value(
                requirement,
                "clause_id",
            )

            if clause_id:
                clause_id = str(clause_id)

                if clause_id not in (
                    state.identified_requirements
                ):

                    state.identified_requirements.append(
                        clause_id
                    )

            parameters = self._get_value(
                requirement,
                "required_parameters",
                [],
            )

            if isinstance(
                parameters,
                list,
            ):

                for parameter in parameters:

                    parameter = str(parameter)

                    if parameter not in (
                        state.identified_parameters
                    ):

                        state.identified_parameters.append(
                            parameter
                        )

            evidence = self._get_value(
                requirement,
                "required_evidence",
                [],
            )

            if isinstance(
                evidence,
                list,
            ):

                for evidence_id in evidence:

                    evidence_id = str(
                        evidence_id
                    )

                    if evidence_id not in (
                        state.identified_evidence
                    ):

                        state.identified_evidence.append(
                            evidence_id
                        )

        unresolved = self._get_value(
            reasoning_output,
            "unresolved_items",
            [],
        )

        if isinstance(
            unresolved,
            list,
        ):

            state.unresolved_items = list(
                unresolved
            )

    # ==================================================================
    # VERIFICATION GATE
    # ==================================================================

    def _verification_gate(
        self,
        state: AgentState,
    ) -> bool:

        if not state.reasoning_outputs:
            return False

        if not state.retrieved_context:
            return False

        if state.unresolved_items:
            return False

        reasoning_output = (
            state.reasoning_outputs[-1]
        )

        if not self._has_executable_verification(
            reasoning_output
        ):
            return False

        return True

    def _has_executable_verification(
        self,
        reasoning_output: Any,
    ) -> bool:

        requirements = self._get_value(
            reasoning_output,
            "requirements",
            [],
        )

        if not isinstance(
            requirements,
            list,
        ):
            return False

        for requirement in requirements:

            calculations = self._get_value(
                requirement,
                "calculations",
                [],
            )

            criteria = self._get_value(
                requirement,
                "criteria",
                [],
            )

            if (
                isinstance(
                    calculations,
                    list,
                )
                and calculations
            ):

                return True

            if (
                isinstance(
                    criteria,
                    list,
                )
                and criteria
            ):

                return True

        return False

    # ==================================================================
    # VERIFICATION
    # ==================================================================

    def _verify(
        self,
        state: AgentState,
        reasoning_output: Any,
    ) -> Optional[DecisionStatus]:

        if self.evidence_verifier is not None:

            try:

                if hasattr(
                    self.evidence_verifier,
                    "verify",
                ):

                    evidence_result = (
                        self.evidence_verifier.verify(
                            state.case,
                            reasoning_output,
                        )
                    )

                elif callable(
                    self.evidence_verifier
                ):

                    evidence_result = (
                        self.evidence_verifier(
                            state.case,
                            reasoning_output,
                        )
                    )

                else:

                    evidence_result = False

            except Exception as exc:

                state.add_error(str(exc))

                return DecisionStatus.INSUFFICIENT_DATA

            if not self._verification_result_is_true(
                evidence_result
            ):

                self._record(
                    state,
                    "evidence_verification_failed",
                )

                return DecisionStatus.INSUFFICIENT_DATA

        requirements = self._get_value(
            reasoning_output,
            "requirements",
            [],
        )

        if not isinstance(
            requirements,
            list,
        ):
            return None

        saw_evaluation = False
        saw_unresolved = False
        saw_failure = False

        for requirement in requirements:

            calculations = self._get_value(
                requirement,
                "calculations",
                [],
            )

            criteria = self._get_value(
                requirement,
                "criteria",
                [],
            )

            if isinstance(
                calculations,
                list,
            ):

                for calculation in calculations:

                    saw_evaluation = True

                    result = self._evaluate_item(
                        state,
                        calculation,
                    )

                    normalized = (
                        self._normalize_evaluation_result(
                            result
                        )
                    )

                    self._record(
                        state,
                        "calculation_evaluated",
                        result=normalized,
                    )

                    if normalized == "UNRESOLVED":
                        saw_unresolved = True

                    elif normalized == "FALSE":
                        saw_failure = True

            if isinstance(
                criteria,
                list,
            ):

                for criterion in criteria:

                    saw_evaluation = True

                    result = self._evaluate_item(
                        state,
                        criterion,
                    )

                    normalized = (
                        self._normalize_evaluation_result(
                            result
                        )
                    )

                    self._record(
                        state,
                        "criterion_evaluated",
                        result=normalized,
                    )

                    if normalized == "UNRESOLVED":
                        saw_unresolved = True

                    elif normalized == "FALSE":
                        saw_failure = True

        if not saw_evaluation:
            return None

        if saw_unresolved:
            return DecisionStatus.INSUFFICIENT_DATA

        if saw_failure:
            return DecisionStatus.FAIL

        return DecisionStatus.PASS

    def _evaluate_item(
        self,
        state: AgentState,
        item: Any,
    ) -> Any:

        if self.evaluator is None:
            return None

        try:

            if hasattr(
                self.evaluator,
                "evaluate",
            ):

                return self.evaluator.evaluate(
                    item,
                    state.case,
                )

            if callable(
                self.evaluator
            ):

                return self.evaluator(
                    item,
                    state.case,
                )

        except TypeError:

            try:

                if hasattr(
                    self.evaluator,
                    "evaluate",
                ):

                    return self.evaluator.evaluate(
                        item
                    )

                if callable(
                    self.evaluator
                ):

                    return self.evaluator(
                        item
                    )

            except Exception as exc:

                state.add_error(str(exc))
                return None

        except Exception as exc:

            state.add_error(str(exc))
            return None

        return None

    def _verification_result_is_true(
        self,
        result: Any,
    ) -> bool:

        if isinstance(
            result,
            bool,
        ):
            return result

        if hasattr(
            result,
            "value",
        ):

            value = result.value

            if isinstance(
                value,
                bool,
            ):
                return value

            if isinstance(
                value,
                str,
            ):

                return value.upper() == "TRUE"

        if isinstance(
            result,
            str,
        ):

            return result.upper() in {
                "TRUE",
                "PASS",
                "VALID",
            }

        return bool(result)

    def _normalize_evaluation_result(
        self,
        result: Any,
    ) -> str:

        if result is None:
            return "UNRESOLVED"

        if isinstance(
            result,
            bool,
        ):

            return (
                "TRUE"
                if result
                else "FALSE"
            )

        value = getattr(
            result,
            "value",
            result,
        )

        if isinstance(
            value,
            str,
        ):

            normalized = value.upper()

            if normalized in {
                "TRUE",
                "FALSE",
                "UNRESOLVED",
            }:

                return normalized

            if normalized == "PASS":
                return "TRUE"

            if normalized == "FAIL":
                return "FALSE"

        return (
            "TRUE"
            if bool(value)
            else "FALSE"
        )

    # ==================================================================
    # VALIDATION
    # ==================================================================

    def _validate_reasoning(
        self,
        state: AgentState,
        reasoning_output: Any,
    ) -> str:

        if self.reasoning_validator is None:
            return "VALID"

        try:

            if hasattr(
                self.reasoning_validator,
                "validate",
            ):

                result = (
                    self.reasoning_validator.validate(
                        reasoning_output
                    )
                )

            elif callable(
                self.reasoning_validator
            ):

                result = (
                    self.reasoning_validator(
                        reasoning_output
                    )
                )

            else:

                return "INVALID"

        except Exception as exc:

            state.add_error(str(exc))
            return "INVALID"

        return self._normalize_validation_status(
            result
        )

    def _normalize_validation_status(
        self,
        result: Any,
    ) -> str:

        value = getattr(
            result,
            "status",
            result,
        )

        if hasattr(
            value,
            "value",
        ):

            value = value.value

        normalized = str(
            value
        ).upper()

        aliases = {
            "VALID": "VALID",
            "READY": "VALID",
            "INVALID": "INVALID",
            "INSUFFICIENT_CONTEXT": (
                "INSUFFICIENT_CONTEXT"
            ),
            "INSUFFICIENT_DATA": (
                "INSUFFICIENT_DATA"
            ),
        }

        return aliases.get(
            normalized,
            normalized,
        )

    # ==================================================================
    # STATE / TRACE HELPERS
    # ==================================================================

    def _transition(
        self,
        state: AgentState,
        status: AgentStatus,
    ) -> None:

        state.status = status

        self._record(
            state,
            "state_transition",
            status=status.value,
        )

    def _terminate(
        self,
        state: AgentState,
        status: AgentStatus,
        reason: str,
        decision: Optional[DecisionStatus] = None,
    ) -> None:

        state.terminate(
            status,
            reason,
            decision,
        )

        self._record(
            state,
            "run_terminated",
            iteration=state.iteration,
            status=status.value,
            decision=(
                decision.value
                if decision is not None
                else None
            ),
            reason=reason,
        )

    def _record(
        self,
        state: AgentState,
        event: str,
        **details: Any,
    ) -> None:

        entry = {
            "event": event,
            **details,
        }

        self._trace.append(
            entry
        )

    def _result(
        self,
        state: AgentState,
    ) -> AgentRunResult:

        return AgentRunResult(
            run_id=state.run_id,
            status=state.status,
            decision=state.decision,
            terminal_reason=state.terminal_reason,
            state=state,
            trace=list(
                self._trace
            ),
        )

    # ==================================================================
    # GENERIC DATA HELPERS
    # ==================================================================

    @staticmethod
    def _get_value(
        obj: Any,
        key: str,
        default: Any = None,
    ) -> Any:

        if isinstance(
            obj,
            dict,
        ):

            return obj.get(
                key,
                default,
            )

        return getattr(
            obj,
            key,
            default,
        )

    @classmethod
    def _context_key(
        cls,
        item: Any,
    ) -> tuple[str, str]:

        clause_id = cls._get_value(
            item,
            "clause_id",
            "",
        )

        unit_id = cls._get_value(
            item,
            "unit_id",
            "",
        )

        return (
            str(clause_id),
            str(unit_id),
        )

    @classmethod
    def _normalize_result(
        cls,
        result: Any,
    ) -> list[Any]:

        if result is None:
            return []

        if isinstance(
            result,
            list,
        ):

            return result

        if isinstance(
            result,
            tuple,
        ):

            return list(result)

        if isinstance(
            result,
            set,
        ):

            return list(result)

        return [result]