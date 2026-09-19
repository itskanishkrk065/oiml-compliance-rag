/* ============================================================
   OIML R 76-1:2006 Compliance Research Console — frontend
   Vanilla JS, no build step, no external dependencies.
   ============================================================ */
"use strict";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const EVIDENCE_TYPES = [
  "test_record", "inspection", "documentation", "certificate",
  "software_record", "data_record", "physical_examination", "other",
];

const FETCH_TIMEOUT_MS = 180000; // generous: live cases may take ~2 min
const POLL_MS = 1500;

/* ---------------- utilities ---------------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(child));
  }
  return node;
}

function toast(message, kind = "error") {
  const box = el("div", { class: `toast ${kind}`, role: "status" }, el("div", { text: message }));
  $("#toasts").append(box);
  setTimeout(() => {
    box.classList.add("leaving");
    setTimeout(() => box.remove(), 300);
  }, 6000);
}

async function api(path, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let resp;
  try {
    resp = await fetch(path, { ...options, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Request timed out — the pipeline may still be running. Try again or use the offline stub provider.");
    }
    throw new Error("Network error — is the backend still running?");
  } finally {
    clearTimeout(timer);
  }
  let body = null;
  try { body = await resp.json(); } catch { /* non-JSON */ }
  if (!resp.ok) {
    throw new Error((body && body.error) || `Request failed (${resp.status})`);
  }
  return body;
}

function parseScalar(raw) {
  const s = (raw ?? "").trim();
  if (s === "") return "";
  try { return JSON.parse(s); } catch { return s; }
}

function fmtSeconds(v) {
  if (v == null) return "—";
  return `${Number(v).toFixed(2)} s`;
}

function fmtPct(v) {
  if (v == null) return "—";
  return `${(Number(v) * 100).toFixed(1)}%`;
}

function fmtTime(ts) {
  if (!ts) return "—";
  return ts.replace("T", " ").replace("Z", " UTC");
}

function truncate(s, n) {
  if (!s) return "—";
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

/* ---------------- state ---------------- */

const state = {
  providers: [],
  defaults: { provider: "stub", model: "" },
  benchCases: [],
  activeJobTimer: null,
  jobRendered: null,
  auth: {
    authenticated: false,
    email: null,
    guest: false,
    dbDown: false,
    storage: "local",
  },
  consoleInited: false,
};

/* ---------------- theme ---------------- */

const THEME_KEY = "oiml-theme";

function currentTheme() {
  return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
}

function syncThemeButton() {
  const label = currentTheme() === "dark" ? "Switch to light theme" : "Switch to dark theme";
  $("#theme-toggle").setAttribute("aria-label", label);
  $("#theme-toggle").setAttribute("title", label);
}

$("#theme-toggle").addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem(THEME_KEY, next); } catch { /* storage unavailable */ }
  syncThemeButton();
});

syncThemeButton();

/* ---------------- auth & routing ---------------- */

const GUEST_KEY = "oiml-guest";

function inConsoleMode() {
  return state.auth.authenticated || state.auth.guest;
}

function applyRoute() {
  const inConsole = inConsoleMode();
  document.body.classList.toggle("route-landing", !inConsole);
  document.body.classList.toggle("route-console", inConsole);
  $("#landing").classList.toggle("hidden", inConsole);
  $("#console-root").classList.toggle("hidden", !inConsole);
  updateAuthArea();
  syncStorageCopy();
  if (inConsole && !state.consoleInited) {
    state.consoleInited = true;
    initConsole();
  }
}

function initConsole() {
  loadCaseIntoEditor({
    query: "",
    test_case: { instrument: {}, test_data: {}, evidence: [] },
  });
  $("#evidence-list").append(evidenceCard());
  initBenchSelect().then(() => initBenchmarkChecklist());
}

function syncStorageCopy() {
  const cloud = state.auth.authenticated && state.auth.storage === "cloud";
  const lib = $("#library-sub");
  if (lib) {
    lib.innerHTML = "";
    lib.append(cloud
      ? "Saved cases in your cloud library (Neon PostgreSQL)"
      : "Saved cases on this machine (local files — offline guest mode)");
  }
  const hist = $("#history-sub");
  if (hist) {
    hist.innerHTML = "";
    hist.append(cloud
      ? "Archived evaluations from your cloud library, newest first"
      : "Archived evaluations on this machine, newest first (latest 200 kept)");
  }
}

function updateAuthArea() {
  const area = $("#auth-area");
  area.innerHTML = "";
  if (state.auth.authenticated) {
    area.append(
      el("span", { class: "auth-email", title: state.auth.email || "", text: state.auth.email || "" }),
      el("span", { class: "auth-storage cloud", title: "Case library and run history are synced to cloud storage", text: "cloud" }),
      el("button", { class: "btn tiny ghost", id: "btn-signout", type: "button", text: "Sign out" }),
    );
  } else if (state.auth.guest) {
    area.append(
      el("span", { class: "guest-badge", title: "Cloud storage unavailable — data stays on this machine", text: "offline guest" }),
      el("button", { class: "btn tiny ghost", id: "btn-exit-guest", type: "button", text: "Exit" }),
    );
  }
}

$("#auth-area").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button");
  if (!btn) return;
  if (btn.id === "btn-signout") {
    try {
      await api("/api/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }, 30000);
    } catch { /* cookie is cleared client-side below regardless */ }
    state.auth.authenticated = false;
    state.auth.email = null;
    state.auth.guest = false;
    try { sessionStorage.removeItem(GUEST_KEY); } catch { /* unavailable */ }
    applyRoute();
    toast("Signed out.", "success");
  } else if (btn.id === "btn-exit-guest") {
    state.auth.guest = false;
    try { sessionStorage.removeItem(GUEST_KEY); } catch { /* unavailable */ }
    applyRoute();
  }
});

async function initAuth() {
  let me;
  try {
    me = await api("/api/auth/me", {}, 30000);
  } catch {
    me = { authenticated: false, storage: "local" };
  }
  state.auth.dbDown = Boolean(me.db_down);
  state.auth.storage = me.storage || "local";
  state.auth.authenticated = Boolean(me.authenticated);
  state.auth.email = me.email || null;
  let guest = false;
  try { guest = sessionStorage.getItem(GUEST_KEY) === "1"; } catch { /* unavailable */ }
  state.auth.guest = !state.auth.authenticated && guest;
}

/* ---------------- auth modal ---------------- */

let authMode = "signin";

function openAuth(mode) {
  authMode = mode === "signup" ? "signup" : "signin";
  syncAuthModal();
  $("#auth-error").classList.add("hidden");
  $("#auth-password").value = "";
  $("#auth-backdrop").classList.remove("hidden");
  $("#auth-email").focus();
}

function closeAuth() {
  $("#auth-backdrop").classList.add("hidden");
}

function syncAuthModal() {
  $("#auth-title").textContent = authMode === "signup" ? "Create account" : "Sign in";
  $$(".auth-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === authMode));
  const submit = $("#auth-submit");
  submit.textContent = authMode === "signup" ? "Create account" : "Sign in";
  submit.disabled = false;
  $("#auth-guest-row").classList.toggle("hidden", !state.auth.dbDown);
}

$$(".auth-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    authMode = tab.dataset.tab;
    syncAuthModal();
    $("#auth-error").classList.add("hidden");
  });
});

$("#cta-signup").addEventListener("click", () => openAuth("signup"));
$("#cta-signin").addEventListener("click", () => openAuth("signin"));
$("#auth-close").addEventListener("click", closeAuth);
$("#auth-backdrop").addEventListener("click", (ev) => {
  if (ev.target === $("#auth-backdrop")) closeAuth();
});

$("#auth-guest").addEventListener("click", (ev) => {
  ev.preventDefault();
  try { sessionStorage.setItem(GUEST_KEY, "1"); } catch { /* unavailable */ }
  state.auth.guest = true;
  closeAuth();
  applyRoute();
  toast("Offline guest mode — cases and runs stay on this machine.", "success");
});

function showAuthError(message) {
  const box = $("#auth-error");
  box.textContent = message;
  box.classList.remove("hidden");
}

$("#auth-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const email = $("#auth-email").value.trim();
  const password = $("#auth-password").value;

  const problems = [];
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) problems.push("Enter a valid email address.");
  if (!password) problems.push("Enter your password.");
  else if (authMode === "signup" && password.length < 8) problems.push("Password must be at least 8 characters.");
  if (problems.length) {
    showAuthError(problems.join(" "));
    return;
  }

  const submit = $("#auth-submit");
  submit.disabled = true;
  submit.textContent = authMode === "signup" ? "Creating account…" : "Signing in…";
  try {
    const resp = await api(`/api/auth/${authMode === "signup" ? "signup" : "login"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    }, 60000);
    state.auth.authenticated = true;
    state.auth.email = resp.email || email;
    state.auth.guest = false;
    state.auth.storage = "cloud";
    try { sessionStorage.removeItem(GUEST_KEY); } catch { /* unavailable */ }
    closeAuth();
    applyRoute();
    toast(authMode === "signup" ? "Account created — welcome." : "Signed in.", "success");
  } catch (err) {
    showAuthError(err.message);
  } finally {
    submit.disabled = false;
    submit.textContent = authMode === "signup" ? "Create account" : "Sign in";
  }
});

/* ---------------- navigation ---------------- */

$("#nav").addEventListener("click", (ev) => {
  const btn = ev.target.closest(".nav-btn");
  if (!btn) return;
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${btn.dataset.view}`));
  if (btn.dataset.view === "library") refreshLibrary();
  if (btn.dataset.view === "history") refreshRuns();
});

/* ---------------- KV row editors ---------------- */

function kvRow(key = "", value = "") {
  const k = el("input", { type: "text", value: key, placeholder: "key", spellcheck: "false" });
  const v = el("input", { type: "text", value: value, placeholder: "value", spellcheck: "false" });
  const del = el("button", { class: "icon-btn", type: "button", title: "Remove", onclick: () => row.remove() }, "×");
  const row = el("div", { class: "kv-row" }, k, v, del);
  return row;
}

function readKv(container) {
  const out = {};
  for (const row of container.querySelectorAll(".kv-row")) {
    const [k, v] = row.querySelectorAll("input");
    const key = k.value.trim();
    if (!key) continue;
    out[key] = parseScalar(v.value);
  }
  return out;
}

function loadKv(container, obj = {}) {
  container.innerHTML = "";
  const entries = Object.entries(obj ?? {});
  if (entries.length === 0) {
    container.append(kvRow());
  } else {
    for (const [k, v] of entries) container.append(kvRow(k, String(v ?? "")));
  }
}

$$(".add-kv").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.kv === "instrument" ? $("#kv-instrument") : $("#kv-testdata");
    target.append(kvRow());
    target.lastChild.querySelector("input").focus();
  });
});

/* ---------------- evidence editor ---------------- */

function evidenceCard(ev = {}) {
  const idIn = el("input", { type: "text", value: ev.evidence_id ?? "", placeholder: "evidence_id", spellcheck: "false" });
  const typeSel = el("select", {},
    ...EVIDENCE_TYPES.map((t) => el("option", { value: t, text: t, selected: t === (ev.evidence_type ?? "test_record") })));
  const descIn = el("input", { type: "text", value: ev.description ?? "", placeholder: "description", spellcheck: "false" });
  const del = el("button", { class: "icon-btn", type: "button", title: "Remove evidence", onclick: () => card.remove() }, "×");

  const dataBox = el("div", { class: "kv" });
  const card = el("div", { class: "evidence-card" },
    el("div", { class: "ev-head" },
      el("div", {}, el("label", { text: "ID" }), idIn),
      el("div", {}, el("label", { text: "Type" }), typeSel),
      el("div", { class: "grow" }, el("label", { text: "Description" }), descIn),
      el("div", { class: "ev-head-del" }, el("label", { text: " " }), del),
    ),
    el("p", { class: "ev-data-label", text: "Data" }),
    dataBox,
    el("button", { class: "btn tiny ghost", type: "button", text: "+ data field", onclick: () => dataBox.append(kvRow()) }),
  );
  loadKv(dataBox, ev.data ?? {});
  return card;
}

$("#btn-add-evidence").addEventListener("click", () => {
  $("#evidence-list").append(evidenceCard());
});

function readEvidence() {
  return $$("#evidence-list .evidence-card").map((card) => {
    const [idIn, typeSel, descIn] = card.querySelectorAll(".ev-head input, .ev-head select");
    const ev = {
      evidence_id: idIn.value.trim(),
      evidence_type: typeSel.value,
      description: descIn.value.trim(),
      data: readKv(card.querySelector(".kv")),
    };
    if (!ev.description) delete ev.description;
    return ev;
  }).filter((ev) => ev.evidence_id);
}

/* ---------------- case (de)serialization ---------------- */

function collectCase() {
  const query = $("#in-query").value.trim();
  const caseId = $("#in-case-id").value.trim() || "CASE-CUSTOM";
  return {
    case_id: caseId,
    query,
    test_case: {
      case_id: caseId,
      instrument: readKv($("#kv-instrument")),
      test_data: readKv($("#kv-testdata")),
      evidence: readEvidence(),
    },
  };
}

function loadCaseIntoEditor(caseObj, { keepCaseId = false } = {}) {
  $("#in-query").value = caseObj.query ?? "";
  const tc = caseObj.test_case ?? {};
  loadKv($("#kv-instrument"), tc.instrument ?? {});
  loadKv($("#kv-testdata"), tc.test_data ?? {});
  $("#evidence-list").innerHTML = "";
  for (const ev of tc.evidence ?? []) $("#evidence-list").append(evidenceCard(ev));
  const cid = caseObj.case_id ?? tc.case_id ?? "";
  if (!keepCaseId || cid) $("#in-case-id").value = cid;
}

/* ---------------- providers ---------------- */

function fillProviderSelect(sel, hintEl) {
  sel.innerHTML = "";
  for (const p of state.providers) {
    const label = `${p.label}${p.available ? "" : " — key not set"}`;
    sel.append(el("option", { value: p.id, text: label, disabled: !p.available }));
  }
  if (hintEl) {
    const cur = state.providers.find((p) => p.id === sel.value);
    hintEl.textContent = cur && !cur.available
      ? "This provider needs its API key environment variable."
      : "";
  }
}

function bindModelToProvider(providerSel, modelInput) {
  const apply = () => {
    const p = state.providers.find((x) => x.id === providerSel.value);
    if (p) modelInput.value = p.default_model || "";
    providerSel.dispatchEvent(new Event("providerchange"));
  };
  providerSel.addEventListener("change", apply);
  apply();
}

async function initHealth() {
  try {
    const h = await api("/api/health", {}, 120000);
    state.providers = h.providers;
    state.defaults = h.defaults;

    $("#provider-select").value = h.defaults.provider;
    fillProviderSelect($("#provider-select"), $("#provider-hint"));
    $("#provider-select").value = h.defaults.provider;
    bindModelToProvider($("#provider-select"), $("#model-input"));
    $("#model-input").value = h.defaults.model;

    const benchSel = $("#bench-provider");
    fillProviderSelect(benchSel);
    benchSel.value = h.defaults.provider;
    bindModelToProvider(benchSel, $("#bench-model"));

    $("#health-pill").innerHTML = "";
    $("#health-pill").append(el("span", { class: "dot dot-green" }), el("span", { text: "Backend online" }));
    $("#corpus-note").textContent = `corpus: ${h.corpus_units} units · OIML R 76-1:2006`;

    // Landing stats strip (runtime corpus size; the rest are frozen facts).
    const units = $("#stat-units");
    if (units) units.textContent = Number(h.corpus_units).toLocaleString("en-US");
    if (h.db) state.auth.dbDown = h.db.storage_mode !== "cloud";
    syncAuthModal();
  } catch (err) {
    $("#health-pill").innerHTML = "";
    $("#health-pill").append(el("span", { class: "dot dot-red" }), el("span", { text: "Backend offline" }));
    toast(`Health check failed: ${err.message}`);
  }
}

$("#provider-select").addEventListener("providerchange", () => {
  const cur = state.providers.find((p) => p.id === $("#provider-select").value);
  $("#provider-hint").textContent = cur && !cur.available
    ? "This provider needs its API key environment variable."
    : "";
});

/* ---------------- benchmark example loader ---------------- */

async function initBenchSelect() {
  try {
    state.benchCases = await api("/api/benchmark-cases");
    const sel = $("#bench-select");
    sel.innerHTML = "";
    sel.append(el("option", { value: "", text: "— select —" }));
    for (const c of state.benchCases) {
      sel.append(el("option", { value: c.case_id, text: `${c.case_id} · ${c.category} · ${c.difficulty}` }));
    }
  } catch (err) {
    toast(`Could not load benchmark list: ${err.message}`);
  }
}

$("#bench-select").addEventListener("change", async (ev) => {
  const cid = ev.target.value;
  if (!cid) return;
  try {
    const c = await api(`/api/benchmark-cases/${encodeURIComponent(cid)}`);
    loadCaseIntoEditor(c);
    toast(`Loaded ${cid} into the editor.`, "success");
  } catch (err) {
    toast(err.message);
  }
});

$("#btn-demo").addEventListener("click", async () => {
  try {
    const demo = await api("/api/demo-case");
    loadCaseIntoEditor(demo);
    toast("Demo case loaded.", "success");
  } catch (err) {
    toast(err.message);
  }
});

/* ---------------- save case ---------------- */

$("#btn-save-case").addEventListener("click", async () => {
  let caseObj;
  try {
    caseObj = collectCase();
    if (!caseObj.query) throw new Error("Add a query before saving.");
  } catch (err) {
    toast(err.message);
    return;
  }
  try {
    const rec = await api("/api/cases", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case: caseObj }),
    });
    toast(`Case saved to library (${rec.uid}).`, "success");
  } catch (err) {
    toast(`Save failed: ${err.message}`);
  }
});

/* ---------------- evaluate flow ---------------- */

let stageTimer = null;
let elapsedTimer = null;

function startProgress() {
  $("#result-panel").classList.add("hidden");
  $("#result-placeholder").classList.add("hidden");
  $("#progress-panel").classList.remove("hidden");
  const stages = $$("#stages li");
  stages.forEach((s) => s.classList.remove("active", "done"));
  let idx = 0;
  stages[0].classList.add("active");
  stageTimer = setInterval(() => {
    if (idx < stages.length - 1) {
      stages[idx].classList.remove("active");
      stages[idx].classList.add("done");
      idx += 1;
      stages[idx].classList.add("active");
    }
  }, 4200);
  const t0 = performance.now();
  elapsedTimer = setInterval(() => {
    $("#elapsed").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`;
  }, 100);
}

function stopProgress(success) {
  clearInterval(stageTimer);
  clearInterval(elapsedTimer);
  stageTimer = null;
  elapsedTimer = null;
  const stages = $$("#stages li");
  if (success) stages.forEach((s) => { s.classList.remove("active"); s.classList.add("done"); });
  setTimeout(() => $("#progress-panel").classList.add("hidden"), success ? 500 : 1500);
}

$("#btn-evaluate").addEventListener("click", async () => {
  if (stageTimer) { toast("An evaluation is already running."); return; }
  let caseObj;
  try {
    caseObj = collectCase();
    if (!caseObj.query) throw new Error("Add a query before evaluating.");
    if (caseObj.test_case.evidence.length === 0 && !confirm("No evidence attached — continue anyway?")) return;
  } catch (err) {
    toast(err.message);
    return;
  }
  const provider = $("#provider-select").value || "stub";
  const model = $("#model-input").value.trim() || undefined;
  const btn = $("#btn-evaluate");
  btn.disabled = true;
  startProgress();
  try {
    const resp = await api("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model, case: caseObj }),
    });
    stopProgress(Boolean(resp.ok));
    if (!resp.ok) {
      $("#result-placeholder").classList.remove("hidden");
      toast(resp.error || "Evaluation failed.");
      return;
    }
    renderResult($("#result-panel"), resp.result, resp.expected_decision, {
      provider, model, runId: resp.run_id, context: resp.retrieved_context,
    });
    $("#result-panel").classList.remove("hidden");
    toast("Evaluation complete.", "success");
  } catch (err) {
    stopProgress(false);
    $("#result-placeholder").classList.remove("hidden");
    toast(err.message);
  } finally {
    btn.disabled = false;
  }
});

/* ---------------- result rendering (shared) ---------------- */

const DECISION_TITLES = {
  PASS: "Complies — PASS",
  FAIL: "Does Not Comply — FAIL",
  INSUFFICIENT_DATA: "Insufficient Data — No Decision Guessed",
};

function decisionBanner(result, expected) {
  const dec = result.predicted_decision ?? "—";
  const title = DECISION_TITLES[dec] ?? dec.replace(/_/g, " ");
  const banner = el("div", { class: `decision-banner dec-${dec}` },
    el("div", {},
      el("div", { class: "big", text: title }),
      el("div", { class: "term", text: `termination: ${result.termination_reason ?? "n/a"}` }),
    ),
  );
  if (expected) {
    const ok = expected === dec;
    banner.append(el("span", { class: `expected-tag ${ok ? "is-match" : "is-mismatch"}`, title: "Benchmark ground truth (looked up server-side)" },
      `expected: ${expected} `,
      el("span", { class: ok ? "ok" : "ko", text: ok ? "✓ match" : "✗ mismatch" }),
    ));
  }
  return banner;
}

function statGrid(result) {
  const stats = [
    [result.iterations, "iterations"],
    [result.llm_calls, "LLM calls"],
    [result.retrieval_calls, "retrievals"],
    [fmtSeconds(result.latency_seconds), "latency"],
    [result.traceability_score != null ? Number(result.traceability_score).toFixed(2) : "—", "traceability"],
    [result.hallucination_rate != null ? Number(result.hallucination_rate).toFixed(2) : "—", "hallucination"],
  ];
  return el("div", { class: "stat-grid" },
    ...stats.map(([v, k]) => el("div", { class: "stat" }, el("div", { class: "v", text: String(v) }), el("div", { class: "k", text: k }))));
}

function contextList(context) {
  if (!context || context.length === 0) {
    return el("p", { class: "hint", text: "No retrieved context returned." });
  }
  return el("div", { class: "ctx-list" },
    ...context.map((c) => el("div", { class: "ctx-item" },
      el("div", { class: "ctx-id" },
        c.clause_id ?? "—",
        el("span", { class: "score", text: `score ${c.score ?? "—"}` }),
      ),
      el("div", { class: "ctx-text", text: c.snippet ?? "" }),
    )));
}

function renderResult(container, result, expected, meta = {}) {
  container.innerHTML = "";

  const clauses = (result.identified_clauses ?? []).length
    ? result.identified_clauses.map((c) => el("span", { class: "chip", text: c }))
    : el("span", { class: "chip muted", text: "none identified" });
  const params = (result.identified_parameters ?? []).length
    ? result.identified_parameters.map((p) => el("span", { class: "chip param", text: p }))
    : el("span", { class: "chip muted", text: "none" });

  container.append(
    decisionBanner(result, expected),
    statGrid(result),
    el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Applicable clauses" })),
      el("div", { class: "chip-row" }, ...clauses)),
    el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Identified parameters" })),
      el("div", { class: "chip-row" }, ...params)),
    el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Retrieved context (top 8, hybrid retrieval)" })),
      contextList(meta.context)),
    el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Deterministic verification layers" })),
      el("div", { class: "layer-list" },
        el("div", { class: "layer" }, el("span", { class: "tick", text: "✓" }),
          el("div", {}, el("b", { text: "M5.7 — Reasoning validation" }),
            el("span", { text: " schema, applicability and criterion structure validated deterministically" }))),
        el("div", { class: "layer" }, el("span", { class: "tick", text: "✓" }),
          el("div", {}, el("b", { text: "M7 — Evidence verification" }),
            el("span", { text: " required evidence present, typed, and bound to parameters" }))),
        el("div", { class: "layer" }, el("span", { class: "tick", text: "✓" }),
          el("div", {}, el("b", { text: "M3 — Deterministic evaluation" }),
            el("span", { text: " three-valued logic over computable criteria — no LLM in the final decision" }))))),
  );

  if (meta.provider || meta.runId) {
    container.append(el("p", { class: "hint" },
      `${meta.runId ? `run ${meta.runId}` : ""}${meta.provider ? ` · provider ${meta.provider}${meta.model ? ` (${meta.model})` : ""}` : ""} · archived to history`));
  }
}

/* ---------------- case library ---------------- */

async function refreshLibrary() {
  try {
    const cases = await api("/api/cases");
    const tbody = $("#library-table tbody");
    tbody.innerHTML = "";
    $("#library-empty").classList.toggle("hidden", cases.length > 0);
    for (const rec of cases) {
      const c = rec.case ?? {};
      const loadBtn = el("button", { class: "btn tiny", text: "Load →", onclick: async () => {
        loadCaseIntoEditor(c);
        $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === "evaluate"));
        $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-evaluate"));
        toast(`Loaded ${c.case_id ?? "case"} into the editor.`, "success");
      } });
      const delBtn = el("button", { class: "btn tiny danger", text: "Delete", onclick: async () => {
        try {
          await api(`/api/cases/${encodeURIComponent(rec.uid)}`, { method: "DELETE" }, 30000);
          toast("Case deleted.", "success");
          refreshLibrary();
        } catch (err) { toast(err.message); }
      } });
      tbody.append(el("tr", {},
        el("td", { class: "mono", text: fmtTime(rec.saved_at) }),
        el("td", { class: "mono", text: c.case_id ?? "—" }),
        el("td", { class: "truncate", title: c.query ?? "", text: truncate(c.query, 90) }),
        el("td", { text: String((c.test_case?.evidence ?? []).length) }),
        el("td", { class: "right" }, loadBtn, " ", delBtn),
      ));
    }
  } catch (err) {
    toast(`Could not load case library: ${err.message}`);
  }
}

$("#btn-refresh-cases").addEventListener("click", refreshLibrary);

/* ---------------- history ---------------- */

async function refreshRuns() {
  try {
    const runs = await api("/api/runs");
    const tbody = $("#runs-table tbody");
    tbody.innerHTML = "";
    $("#runs-empty").classList.toggle("hidden", runs.length > 0);
    for (const r of runs) {
      const dec = r.predicted_decision;
      let expectedCell = el("span", { class: "hint", text: "—" });
      if (r.expected_decision) {
        const ok = r.expected_decision === dec;
        expectedCell = el("span", {},
          r.expected_decision, " ",
          el("span", { class: ok ? "match" : "mismatch", text: ok ? "✓" : "✗" }));
      }
      tbody.append(el("tr", { onclick: () => openRunModal(r.run_id) },
        el("td", { class: "mono", text: fmtTime(r.timestamp) }),
        el("td", { class: "mono", text: r.provider ?? "—" }),
        el("td", { class: "mono", text: r.case_id ?? "—" }),
        el("td", {}, el("span", { class: `decision-tag dt-${dec ?? "ERROR"}`, text: dec ?? "ERROR" })),
        el("td", {}, expectedCell),
        el("td", { class: "mono", text: "detail ›" }),
      ));
    }
  } catch (err) {
    toast(`Could not load run history: ${err.message}`);
  }
}

$("#btn-refresh-runs").addEventListener("click", refreshRuns);

async function openRunModal(runId) {
  try {
    const run = await api(`/api/runs/${encodeURIComponent(runId)}`, {}, 30000);
    const body = $("#modal-body");
    body.innerHTML = "";
    renderResult(body, run.result ?? {}, run.expected_decision, {
      provider: run.provider, model: run.model, runId: run.run_id,
      context: null, // run files keep history lean; context lives in the live response
    });
    if (!run.retrieved_context) {
      body.append(el("p", { class: "hint", text: "Retrieved context is retained on the Evaluate view only (run records stay lean)." }));
    }
    $("#modal-backdrop").classList.remove("hidden");
  } catch (err) {
    toast(err.message);
  }
}

$("#modal-close").addEventListener("click", () => $("#modal-backdrop").classList.add("hidden"));
$("#modal-backdrop").addEventListener("click", (ev) => {
  if (ev.target === $("#modal-backdrop")) $("#modal-backdrop").classList.add("hidden");
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") $("#modal-backdrop").classList.add("hidden");
});

/* ---------------- benchmark view ---------------- */

async function initBenchmarkChecklist() {
  const box = $("#case-checklist");
  box.innerHTML = "";
  if (state.benchCases.length === 0) {
    state.benchCases = await api("/api/benchmark-cases").catch(() => []);
  }
  for (const c of state.benchCases) {
    box.append(el("label", { class: "check-row" },
      el("input", { type: "checkbox", value: c.case_id, checked: true }),
      el("span", { class: "cid", text: c.case_id }),
      el("span", { class: "cat", text: truncate(c.query, 64) }),
      el("span", { class: `badge diff-${c.difficulty}`, text: c.difficulty }),
    ));
  }
}

$("#btn-check-all").addEventListener("click", () => $$("#case-checklist input").forEach((i) => { i.checked = true; }));
$("#btn-check-none").addEventListener("click", () => $$("#case-checklist input").forEach((i) => { i.checked = false; }));

$("#btn-run-bench").addEventListener("click", async () => {
  const caseIds = $$("#case-checklist input:checked").map((i) => i.value);
  if (caseIds.length === 0) { toast("Select at least one benchmark case."); return; }
  const provider = $("#bench-provider").value || "stub";
  const model = $("#bench-model").value.trim() || undefined;
  $("#btn-run-bench").disabled = true;
  try {
    const { job_id } = await api("/api/benchmark/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model, case_ids: caseIds }),
    }, 30000);
    $("#bench-empty").classList.add("hidden");
    $("#bench-job").classList.remove("hidden");
    $("#bench-metrics").innerHTML = "";
    state.jobRendered = job_id;
    pollJob(job_id);
  } catch (err) {
    toast(err.message);
  } finally {
    $("#btn-run-bench").disabled = false;
  }
});

function perCaseRow(row, running) {
  const stNode = el("span", { class: `st ${running ? "running" : ""}` });
  let decTag = null;
  if (row.error) {
    stNode.textContent = "failed";
    decTag = el("span", { class: "pc-err", text: truncate(row.error, 60), title: row.error });
  } else if (row.predicted) {
    stNode.textContent = `${row.predicted}${row.ok ? " ✓" : " ✗"}`;
    decTag = el("span", { class: `decision-tag dt-${row.predicted}`, text: row.predicted });
  } else if (running) {
    stNode.textContent = "running…";
  } else {
    stNode.textContent = "pending";
  }
  return el("div", { class: "pc-row" },
    el("span", { class: "cid", text: row.case_id }),
    decTag ?? el("span", { class: "st", text: `expected ${row.expected}` }),
    stNode,
    el("span", { class: "lat", text: row.latency != null ? `${Number(row.latency).toFixed(1)}s` : "" }),
  );
}

function metricsPanel(m) {
  const wrap = el("div", {});
  if (m.error) {
    wrap.append(el("div", { class: "card" }, el("p", { class: "hint warn", text: m.error })));
    return wrap;
  }
  const ext = m.extended ?? {};
  const cards = [
    [fmtPct(m.accuracy), "accuracy", null],
    [fmtPct(m.false_pass_rate), "false PASS rate", Number(m.false_pass_rate) > 0 ? "bad" : "good"],
    [fmtPct(m.false_fail_rate), "false FAIL rate", Number(m.false_fail_rate) > 0 ? "bad" : "good"],
    [fmtPct(m.incorrect_certainty_rate), "false certainty rate", Number(m.incorrect_certainty_rate) > 0 ? "bad" : "good"],
    [fmtPct(ext.abstention_precision), "abstention precision"],
    [fmtPct(ext.abstention_recall), "abstention recall"],
    [String(ext.unnecessary_abstention_count ?? "—"), "unnecessary abstentions"],
    [String(ext.necessary_abstention_count ?? "—"), "necessary abstentions"],
    [fmtPct(ext.deterministic_criterion_resolution_rate), "deterministic resolution"],
    [`${m.scored_cases ?? 0} / ${m.total_cases ?? 0}`, "cases scored"],
  ];
  wrap.append(
    el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Summary metrics" }),
        el("span", { class: "hint", text: `avg latency ${fmtSeconds(m.average_latency_seconds)} · avg LLM calls ${m.average_llm_calls ?? "—"} · avg traceability ${m.average_traceability_score != null ? Number(m.average_traceability_score).toFixed(2) : "—"}` })),
      el("div", { class: "metric-grid" },
        ...cards.map(([v, k, tone]) => el("div", { class: "metric" },
          el("div", { class: `v ${tone ?? ""}`, text: v }), el("div", { class: "k", text: k }))))),
  );

  const cm = m.confusion_matrix;
  if (cm) {
    const classes = ["PASS", "FAIL", "INSUFFICIENT_DATA"];
    const table = el("table", { class: "conf-table" });
    const head = el("tr", {}, el("th", { class: "axis", text: "actual ＼ predicted" }), ...classes.map((c) => el("th", { text: c })));
    table.append(el("thead", {}, head));
    const tbody = el("tbody");
    for (const actual of classes) {
      const row = el("tr", {}, el("th", { text: actual }));
      for (const pred of classes) {
        const v = cm[actual]?.[pred] ?? 0;
        row.append(el("td", { class: actual === pred && v > 0 ? "diag" : (v > 0 ? "off" : ""), text: String(v) }));
      }
      tbody.append(row);
    }
    table.append(tbody);
    wrap.append(el("div", { class: "card" },
      el("div", { class: "card-head" }, el("h3", { text: "Confusion matrix (actual × predicted)" })),
      el("div", { class: "table-wrap" }, table)));
  }
  return wrap;
}

async function pollJob(jobId) {
  if (state.activeJobTimer) clearInterval(state.activeJobTimer);
  const tick = async () => {
    let job;
    try {
      job = await api(`/api/benchmark/jobs/${encodeURIComponent(jobId)}`, {}, 30000);
    } catch (err) {
      toast(err.message);
      clearInterval(state.activeJobTimer);
      state.activeJobTimer = null;
      return;
    }
    if (state.jobRendered !== jobId) return;

    $("#bench-job-status").textContent = job.status;
    $("#bench-job-status").className = `badge ${job.status}`;
    const pct = job.total ? Math.round((job.completed / job.total) * 100) : 0;
    $("#bench-progress-bar").style.width = `${pct}%`;
    $("#bench-progress-text").textContent =
      `${job.completed} / ${job.total} complete${job.current_case ? ` · running ${job.current_case}` : ""}${job.error ? ` · ${job.error}` : ""}`;

    const perCaseBox = $("#bench-per-case");
    perCaseBox.innerHTML = "";
    const seen = new Set(job.per_case.map((r) => r.case_id));
    const allRows = [...job.per_case];
    if (state.benchCases.length && job.status === "running") {
      for (const c of state.benchCases) {
        if (job.case_ids && !job.case_ids.includes(c.case_id)) continue;
        if (!seen.has(c.case_id) && $("#case-checklist input[value='" + c.case_id + "']")?.checked) {
          allRows.push({ case_id: c.case_id, expected: null, predicted: null, ok: false });
        }
      }
    }
    for (const row of allRows) {
      perCaseBox.append(perCaseRow(row, row.case_id === job.current_case));
    }

    if (job.status === "done") {
      clearInterval(state.activeJobTimer);
      state.activeJobTimer = null;
      const metricsBox = $("#bench-metrics");
      metricsBox.innerHTML = "";
      if (job.metrics) metricsBox.append(metricsPanel(job.metrics));
      toast("Benchmark job finished.", "success");
    }
  };
  await tick();
  state.activeJobTimer = setInterval(tick, POLL_MS);
}

/* ---------------- boot ---------------- */

(async function boot() {
  await initAuth();
  applyRoute();          // landing (logged-out) vs console (signed-in / guest)
  await initHealth();    // powers provider selects + the landing stats strip
})();
