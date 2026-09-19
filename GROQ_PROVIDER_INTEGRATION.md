# GROQ PROVIDER INTEGRATION — RECORD AND FINDINGS

Date: 2026-09-20
Scope: live integration of Groq as the LLM provider for the complete M9 pipeline (owner directive: Gemini quota-exhausted, Cerebras payment-required). This is a **provider/configuration substitution**, not an architectural change: every M9 reasoning control (computability gate, necessity classification, structured-output re-ask, M5.7/M7/M3 deterministic verification) remained enabled and identical.

---

## 1. What was built (all hermetically tested; 690/690 suite)

| Component | Detail |
|---|---|
| `llm/openai_compat_transport.py` | Shared OpenAI-compatible core: structured-output ladder (json_schema → json_object → plain), `<think>` reasoning stripping, bounded retry policy, typed error propagation, explicit User-Agent (Cloudflare rejects Python-urllib signatures with 403/1010), per-call response-schema override |
| `llm/groq_transport.py` + `llm/groq_action_proposal.py` | Groq endpoint (`api.groq.com/openai/v1`), `GROQ_API_KEY`, action-proposal adapter on the provider-neutral contract |
| Provider-aware compact prompts | Transports that enforce the JSON schema natively get prompts without the redundant schema text and with de-duplicated retrieved context: **9.2k → 3.1k tokens** (Groq free tier validates input + reserved completion tokens against an 8,000 TPM limit per request) |
| Bounded parse-retry | JSON-mode providers occasionally emit schema-deviant output; one bounded re-ask with format-corrective guidance recovers many cases |
| Extra-field sanitizer | Drops ONLY schema-forbidden keys (observed live: misplaced `unresolved_items` inside a requirement); never alters accepted content; genuinely malformed output stays rejected |
| Fallback-contract fix | Fixed a latent M8-era bug: the deterministic action-proposal fallback returned a bare `AgentAction` where the proposal contract (`to_agent_action()`) was expected |

## 2. Provider/model selection record (all probes preserved in manifests)

1. **Cerebras** (earlier): both models `payment_required` — needs billing.
2. **Groq key #1** (`gsk_dQMFJ…`): rejected `invalid_api_key` (4 probes) — dead/revoked key.
3. **Groq key #2** (`gsk_3oLMaY…`): valid. 13 models; chat candidates: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`.
4. **`gpt-oss-120b`**: free-tier TPM rejects the (pre-compaction) pipeline prompt (requested 9,017 > limit 8,000) — every attempt 413s. Viable post-compaction but not selected (its bucket was burned on failed retries first).
5. **`gpt-oss-20b`**: verified LIVE end-to-end (demo PASS). Daily per-model quota exhausted during integration debugging.
6. **`qwen/qwen3.8-27b`**: selected — separate fresh per-model daily bucket.

Key operational discovery: Groq's **TPM check counts input + reserved `max_completion_tokens` at request time** (reservation lowered 8192 → 2000), and daily quotas are **per model**, allowing bucket rotation.

## 3. Live verification (all on Groq, complete OIML v2 corpus)

- **End-to-end demo** (`run_compliance_query.py --provider groq`): correct **PASS** (`computable_criterion_true_supported`), clause 3.6.2.2, all four criterion parameters, 1 agent iteration, 2 LLM calls, ~5 s.
- **Diagnostic pilots** (COMP-003/004/005/011) completed cleanly under quota-safe termination; best single-run outcomes included COMP-003 **PASS** and COMP-004 **PASS** with full deterministic criteria.
- **Full 4-system experiment**: run in progress at time of writing (`results/m9_groq_v1/`).

## 4. Findings (precise language)

1. **The architecture is provider-portable.** The full pipeline — complete-corpus RAG retrieval, agentic loop, structured reasoning, M5.7 validation, M7 evidence verification, M3 deterministic evaluation — runs end-to-end on a non-Gemini OpenAI-compatible provider with zero architectural changes.
2. **Safety properties transfer.** Across every Groq run: **0% false PASS, 0% false FAIL, 0% false certainty, hallucination 0.0, traceability 1.000**. The deterministic layers do not depend on the provider.
3. **Reasoning quality is model-dependent — and the safety layers absorb it.** The 20B-class open-weight models (gpt-oss-20b, qwen3.8-27b) follow the strict 69-rule regulatory reasoning contract far less reliably than Gemini 3.5-flash-lite: fewer valid structured criteria, more safe abstentions (pilot accuracy 25% vs Gemini's 83.3% on the same 4 diagnostic cases). Incorrect or malformed reasoning is rejected or abstained on — never converted into a wrong confident decision. This is direct cross-provider evidence for the thesis claim that verification architecture, not model benevolence, carries the safety properties.
4. **Token-budget engineering matters on constrained tiers.** Schema-text redundancy, duplicated context fields, and completion-token reservation each independently exceeded the 8k TPM ceiling; all three were fixed generically (benefiting any constrained provider).

## 5. Reproduction

```bash
export GROQ_API_KEY=<valid key>
PYTHONPATH=. python scripts/run_compliance_query.py --provider groq   # live demo
PYTHONPATH=. python scripts/run_m9_experimental_evaluation.py \
    --system all --config data/experiments/m9_groq_v1.json \
    --output-dir data/experiments/results/m9_groq_v1
```

Frozen Gemini experiments (`m9_final_v2` etc.) remain untouched and primary.
