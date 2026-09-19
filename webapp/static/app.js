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

const KEY_PROVIDERS = [
  { id: "groq", name: "Groq", hint: "Groq keys usually start with gsk_" },
  { id: "cerebras", name: "Cerebras", hint: "Cerebras keys usually start with csk-" },
  { id: "gemini", name: "Gemini", hint: "Gemini keys usually start with AIza" },
];

const FETCH_TIMEOUT_MS = 180000; // generous: live cases may take ~2 min
const POLL_MS = 1500;

const ICON_LOAD = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h11M12.5 6.5 18 12l-5.5 5.5"/></svg>';
const ICON_TRASH = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.5 7h15M9.5 7V5.2A1.2 1.2 0 0 1 10.7 4h2.6a1.2 1.2 0 0 1 1.2 1.2V7M6.8 7l.9 12.2A1.4 1.4 0 0 0 9.1 20.5h5.8a1.4 1.4 0 0 0 1.4-1.3L17.2 7"/></svg>';

/* ---------------- utilities ---------------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, ""); // boolean attrs: presence = on
    else if (v !== false) node.setAttribute(k, v); // false → attribute omitted
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(child));
  }
  return node;
}

function toast(message, kind = "error") {
  let box = null;
  const dismiss = () => {
    if (box && !box.isConnected) return;
    if (box) box.classList.add("leaving");
    setTimeout(() => { if (box) box.remove(); }, 300);
  };
  const close = el("button", {
    class: "toast-close", type: "button", "aria-label": "Dismiss notification",
    title: "Dismiss", text: "×", onclick: dismiss,
  });
  box = el("div", { class: `toast ${kind}`, role: "status" },
    el("div", { class: "toast-msg", text: message }), close);
  $("#toasts").append(box);
  setTimeout(dismiss, 6000);
}

async function apiMeta(path, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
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
  return { data: body, storage: resp.headers.get("X-OIML-Storage") };
}

async function api(path, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const { data } = await apiMeta(path, options, timeoutMs);
  return data;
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
  keys: { auth: false, loaded: false, entries: [] },
  libraryCases: [],
  runCases: [],
  storage: { cases: null, runs: null },
  filters: { library: "", history: "" },
  modelFetch: { eval: 0, bench: 0 },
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
  syncEvidenceCount();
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
    state.auth.storage = "local";
    state.keys = { auth: false, loaded: true, entries: [] };
    // Clear console state: no stale library/run caches, no stale models.
    state.libraryCases = [];
    state.runCases = [];
    state.storage = { cases: null, runs: null };
    state.filters = { library: "", history: "" };
    if ($("#library-search")) $("#library-search").value = "";
    if ($("#history-search")) $("#history-search").value = "";
    const libBody = $("#library-table tbody");
    if (libBody) libBody.innerHTML = "";
    const runsBody = $("#runs-table tbody");
    if (runsBody) runsBody.innerHTML = "";
    if ($("#library-count")) $("#library-count").textContent = "—";
    if ($("#history-count")) $("#history-count").textContent = "—";
    clearModelOptions();
    try { sessionStorage.removeItem(GUEST_KEY); } catch { /* unavailable */ }
    applyRoute();
    renderSettings();
    // Availability + model lists are per-user: refetch for the guest view.
    document.dispatchEvent(new CustomEvent("oiml:keys-changed"));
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

function authCopy(mode) {
  return mode === "signup"
    ? { title: "Create your account", submit: "Create account", loading: "Creating account…" }
    : { title: "Welcome back", submit: "Sign in", loading: "Signing in…" };
}

function clearFieldError(input, errEl) {
  errEl.classList.add("hidden");
  errEl.textContent = "";
  input.classList.remove("invalid");
}

function setFieldError(input, errEl, message) {
  errEl.textContent = message;
  errEl.classList.remove("hidden");
  input.classList.add("invalid");
}

function clearAuthErrors() {
  clearFieldError($("#auth-email"), $("#auth-email-err"));
  clearFieldError($("#auth-password"), $("#auth-password-err"));
  const box = $("#auth-error");
  box.textContent = "";
  box.classList.add("hidden");
}

function showAuthError(message) {
  const box = $("#auth-error");
  box.textContent = message;
  box.classList.remove("hidden");
}

function syncAuthModal() {
  const copy = authCopy(authMode);
  $("#auth-title").textContent = copy.title;
  $("#auth-submit-label").textContent = copy.submit;
  $$(".auth-tab").forEach((t) => {
    const active = t.dataset.tab === authMode;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", active ? "true" : "false");
  });
  const pw = $("#auth-password");
  pw.setAttribute("autocomplete", authMode === "signup" ? "new-password" : "current-password");
  $("#auth-guest-row").classList.toggle("hidden", !state.auth.dbDown);
}

function resetAuthPasswordVisibility() {
  $("#auth-password").type = "password";
  $("#auth-pw-toggle").classList.remove("revealed");
  $("#auth-pw-toggle").setAttribute("aria-label", "Show password");
}

function openAuth(mode) {
  authMode = mode === "signup" ? "signup" : "signin";
  syncAuthModal();
  clearAuthErrors();
  resetAuthPasswordVisibility();
  $("#auth-password").value = "";
  $("#auth-backdrop").classList.remove("hidden");
  setTimeout(() => $("#auth-email").focus(), 40);
}

function closeAuth() {
  $("#auth-backdrop").classList.add("hidden");
}

$$(".auth-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    authMode = tab.dataset.tab === "signup" ? "signup" : "signin";
    syncAuthModal();
    clearAuthErrors();
  });
});

$("#cta-signup").addEventListener("click", () => openAuth("signup"));
$("#cta-signin").addEventListener("click", () => openAuth("signin"));
$("#auth-close").addEventListener("click", closeAuth);
$("#auth-backdrop").addEventListener("click", (ev) => {
  if (ev.target === $("#auth-backdrop")) closeAuth();
});

$("#auth-pw-toggle").addEventListener("click", () => {
  const input = $("#auth-password");
  const btn = $("#auth-pw-toggle");
  const reveal = input.type === "password";
  input.type = reveal ? "text" : "password";
  btn.classList.toggle("revealed", reveal);
  btn.setAttribute("aria-label", reveal ? "Hide password" : "Show password");
  input.focus();
});

$("#auth-guest").addEventListener("click", (ev) => {
  ev.preventDefault();
  try { sessionStorage.setItem(GUEST_KEY, "1"); } catch { /* unavailable */ }
  state.auth.guest = true;
  closeAuth();
  applyRoute();
  toast("Offline guest mode — cases and runs stay on this machine.", "success");
});

$("#auth-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  clearAuthErrors();
  const email = $("#auth-email").value.trim();
  const password = $("#auth-password").value;

  let firstBad = null;
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    setFieldError($("#auth-email"), $("#auth-email-err"), "Enter a valid email address.");
    firstBad = firstBad || $("#auth-email");
  }
  if (!password) {
    setFieldError($("#auth-password"), $("#auth-password-err"), "Enter your password.");
    firstBad = firstBad || $("#auth-password");
  } else if (authMode === "signup" && password.length < 8) {
    setFieldError($("#auth-password"), $("#auth-password-err"), "Password must be at least 8 characters.");
    firstBad = firstBad || $("#auth-password");
  }
  if (firstBad) {
    firstBad.focus();
    return;
  }

  const submit = $("#auth-submit");
  const label = $("#auth-submit-label");
  const copy = authCopy(authMode);
  submit.disabled = true;
  submit.classList.add("loading");
  label.textContent = copy.loading;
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
    await loadKeys();
    updateProviderHints();
    // Availability + model lists change with the account: refetch now.
    document.dispatchEvent(new CustomEvent("oiml:keys-changed"));
    toast(authMode === "signup" ? "Account created — welcome." : "Signed in.", "success");
  } catch (err) {
    showAuthError(err.message);
  } finally {
    submit.disabled = false;
    submit.classList.remove("loading");
    label.textContent = copy.submit;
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
  if (btn.dataset.view === "settings") renderSettings();
});

/* ---------------- KV row editors ---------------- */

function kvRow(key = "", value = "") {
  const k = el("input", { type: "text", value: key, placeholder: "key", spellcheck: "false" });
  const v = el("input", { type: "text", value: value, placeholder: "value", spellcheck: "false" });
  const del = el("button", { class: "icon-btn danger", type: "button", title: "Remove", onclick: () => row.remove() }, "×");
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

function syncEvidenceCount() {
  const note = $("#evidence-count");
  if (!note) return;
  const n = $$("#evidence-list .evidence-card").length;
  note.textContent = n ? `${n} entr${n === 1 ? "y" : "ies"}` : "";
}

function evidenceCard(ev = {}) {
  const idIn = el("input", { type: "text", value: ev.evidence_id ?? "", placeholder: "evidence_id", spellcheck: "false" });
  const typeSel = el("select", {},
    ...EVIDENCE_TYPES.map((t) => el("option", { value: t, text: t, selected: t === (ev.evidence_type ?? "test_record") })));
  const descIn = el("input", { type: "text", value: ev.description ?? "", placeholder: "description", spellcheck: "false" });
  const del = el("button", { class: "icon-btn danger", type: "button", title: "Remove evidence", onclick: () => { card.remove(); syncEvidenceCount(); } }, "×");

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
    el("button", { class: "link-add", type: "button", text: "+ data field", onclick: () => dataBox.append(kvRow()) }),
  );
  loadKv(dataBox, ev.data ?? {});
  return card;
}

$("#btn-add-evidence").addEventListener("click", () => {
  $("#evidence-list").append(evidenceCard());
  syncEvidenceCount();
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

/* ==== pure case serialization (no DOM access) ========================
   buildCasePayload(form) turns a plain snapshot of the editor —

     { query, caseId,
       instrument: { named: { instrument_type, accuracy_class, Max, e, n,
                              maximum_additive_tare_effect }, extra: {…} },
       testData:   { named: { load, observed_error, MPE,
                              applied_load_per_support },   extra: {…} },
       evidence: [ … ] }

   into the case object posted to /api/evaluate. Rules:
   · a named key ships only when its field holds a non-empty value
     (maximum_additive_tare_effect empty → omitted, never zero-filled);
   · instrument_type / accuracy_class always ship (selects have defaults);
   · numeric fields serialize as numbers, not strings;
   · additional-parameter rows merge on top; rows with an empty value are
     skipped, and string values are acceptable there.
   The block is delimited so the exact helper can be exercised in-process
   (node) and mirrors what the DOM glue below collects. */

const CASE_SELECT_DEFAULTS = {
  instrument_type: "non_automatic_weighing_instrument",
  accuracy_class: "III",
};

function coerceNamedValue(raw) {
  const n = Number(raw);
  return Number.isFinite(n) ? n : raw; // "III" stays a string, "0.01" becomes 0.01
}

function mergeSection(section, defaults = {}) {
  const named = (section && section.named) || {};
  const extra = (section && section.extra) || {};
  const out = {};
  const keys = new Set([...Object.keys(defaults), ...Object.keys(named)]);
  for (const key of keys) {
    const own = named[key] == null ? "" : String(named[key]).trim();
    const fallback = defaults[key] == null ? "" : String(defaults[key]).trim();
    const value = own !== "" ? own : fallback;
    if (value === "") continue;
    out[key] = coerceNamedValue(value);
  }
  for (const [key, value] of Object.entries(extra)) {
    if (value === "" || value == null) continue;
    out[key] = value;
  }
  return out;
}

function buildCasePayload(form) {
  const query = String((form && form.query) ?? "").trim();
  const caseId = String((form && form.caseId) ?? "").trim() || "CASE-CUSTOM";
  return {
    case_id: caseId,
    query,
    test_case: {
      case_id: caseId,
      instrument: mergeSection(form && form.instrument, CASE_SELECT_DEFAULTS),
      test_data: mergeSection(form && form.testData),
      evidence: form && Array.isArray(form.evidence) ? form.evidence : [],
    },
  };
}

/* exposed for console debugging (window) and in-process tests (node) */
if (typeof window !== "undefined") window.buildCasePayload = buildCasePayload;
if (typeof module !== "undefined" && module.exports) module.exports = { buildCasePayload };
/* ==== end pure case serialization ==== */

/* named-field grid → {key: rawStringValue} (selects always carry a value) */
function readNamedValues(grid) {
  const out = {};
  if (!grid) return out;
  for (const ctl of grid.querySelectorAll("[data-named]")) {
    out[ctl.dataset.named] = ctl.value;
  }
  return out;
}

function readForm() {
  return {
    query: $("#in-query").value,
    caseId: $("#in-case-id").value,
    instrument: {
      named: readNamedValues($("#instrument-fields")),
      extra: readKv($("#kv-instrument")),
    },
    testData: {
      named: readNamedValues($("#testdata-fields")),
      extra: readKv($("#kv-testdata")),
    },
    evidence: readEvidence(),
  };
}

function collectCase() {
  return buildCasePayload(readForm());
}

/* Populate the named-field grid from a case dict. Every field is reset
   first, so loading a second case never leaves stale values behind.
   Returns the keys NOT covered by named fields (plus any select value
   outside its option list) for the additional-parameters rows. */
function loadNamedFields(grid, obj = {}) {
  const known = new Set();
  const extras = {};
  if (!grid) return extras;
  for (const ctl of grid.querySelectorAll("[data-named]")) {
    const key = ctl.dataset.named;
    known.add(key);
    const value = obj ? obj[key] : undefined;
    if (ctl.tagName === "SELECT") {
      const wanted = value == null ? "" : String(value);
      const hasOption = wanted !== "" && Array.from(ctl.options).some((o) => o.value === wanted);
      ctl.value = hasOption ? wanted : (ctl.dataset.default || ctl.value);
      if (!hasOption && wanted !== "") extras[key] = value;
    } else {
      ctl.value = value == null ? "" : String(value);
    }
  }
  for (const [key, value] of Object.entries(obj ?? {})) {
    if (!known.has(key)) extras[key] = value;
  }
  return extras;
}

function loadCaseIntoEditor(caseObj, { keepCaseId = false } = {}) {
  $("#in-query").value = caseObj.query ?? "";
  const tc = caseObj.test_case ?? {};
  loadKv($("#kv-instrument"), loadNamedFields($("#instrument-fields"), tc.instrument ?? {}));
  loadKv($("#kv-testdata"), loadNamedFields($("#testdata-fields"), tc.test_data ?? {}));
  $("#evidence-list").innerHTML = "";
  for (const ev of tc.evidence ?? []) $("#evidence-list").append(evidenceCard(ev));
  if ((tc.evidence ?? []).length === 0) $("#evidence-list").append(evidenceCard());
  const cid = caseObj.case_id ?? tc.case_id ?? "";
  if (!keepCaseId || cid) $("#in-case-id").value = cid;
  syncEvidenceCount();
}

/* ---------------- provider keys (settings) ---------------- */

async function loadKeys() {
  if (!state.auth.authenticated) {
    state.keys = { auth: false, loaded: true, entries: [] };
    return;
  }
  try {
    const entries = await api("/api/keys", {}, 30000);
    state.keys = { auth: true, loaded: true, entries: Array.isArray(entries) ? entries : [] };
  } catch (err) {
    state.keys = { auth: false, loaded: true, entries: [] };
    if (!/sign in/i.test(String(err.message))) {
      toast(`Could not load provider keys: ${err.message}`);
    }
  }
}

function keyEntryFor(pid) {
  return state.keys.entries.find((e) => e.provider === pid) || null;
}

function renderSettings() {
  const grid = $("#keys-grid");
  if (!grid) return;
  const guest = !state.auth.authenticated;
  const note = $("#settings-guest-note");
  if (note) note.classList.toggle("hidden", !guest);
  grid.innerHTML = "";
  for (const meta of KEY_PROVIDERS) {
    const entry = keyEntryFor(meta.id);
    const saved = Boolean(entry && entry.set);
    const envSet = Boolean(entry && entry.env_set);

    let dotCls = "kdot";
    let srcText = "not set";
    let srcCls = "key-src";
    if (saved) { dotCls += " ok"; srcText = "your saved key"; srcCls += " ok"; }
    else if (envSet) { dotCls += " env"; srcText = "server environment"; }

    const input = el("input", {
      type: "password", placeholder: guest ? "sign in to save a key" : "paste new key",
      spellcheck: "false", autocomplete: "off", "data-provider": meta.id,
    });
    const saveBtn = el("button", { class: "btn tiny", type: "button", text: "Save" });
    const removeBtn = el("button", { class: "btn tiny ghost", type: "button", text: "Remove" });

    const masked = saved
      ? el("span", { class: "key-masked", text: entry.masked || "••••" })
      : el("span", { class: "key-masked unset", text: envSet ? "no saved key — using server environment" : "not set" });
    const updated = saved && entry.updated_at
      ? el("span", { class: "key-updated", text: `updated ${fmtTime(entry.updated_at)}` })
      : el("span", { class: "key-updated", text: "" });

    if (guest) {
      input.disabled = true;
      saveBtn.disabled = true;
      removeBtn.disabled = true;
    } else {
      saveBtn.addEventListener("click", () => saveProviderKey(meta.id, input, saveBtn));
      removeBtn.addEventListener("click", () => removeProviderKey(meta.id, removeBtn));
      if (!saved) removeBtn.disabled = true;
    }

    grid.append(el("div", { class: "key-card" },
      el("div", { class: "key-head" },
        el("span", { class: "key-name" }, el("span", { class: dotCls }), meta.name),
        el("span", { class: srcCls, text: srcText }),
      ),
      el("div", { class: "key-masked-row" }, masked, updated),
      el("div", { class: "key-form-row" }, input, saveBtn, removeBtn),
      el("p", { class: "key-hint", text: `${meta.hint} · stored encrypted, shown masked` }),
    ));
  }
}

async function saveProviderKey(pid, input, btn) {
  const value = input.value;
  if (!value.trim()) {
    toast("Paste a key first.");
    return;
  }
  btn.disabled = true;
  try {
    const resp = await api("/api/keys", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: pid, key: value }),
    }, 60000);
    if (resp.validated === false && resp.warning) {
      // Saved but the provider was unreachable for verification.
      input.value = "";
      await loadKeys();
      renderSettings();
      updateProviderHints();
      document.dispatchEvent(new CustomEvent("oiml:keys-changed"));
      toast(resp.warning, "warn");
      return;
    }
    input.value = "";
    await loadKeys();
    renderSettings();
    updateProviderHints();
    document.dispatchEvent(new CustomEvent("oiml:keys-changed"));
    const count = resp.model_count ? ` — verified, ${resp.model_count} models available` : "";
    toast(`Key saved for ${pid} — ${resp.masked}${count}.`, "success");
  } catch (err) {
    // Rejected key: keep the input value so the user can fix the typo.
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

async function removeProviderKey(pid, btn) {
  btn.disabled = true;
  try {
    await api(`/api/keys/${encodeURIComponent(pid)}`, { method: "DELETE" }, 30000);
    await loadKeys();
    renderSettings();
    updateProviderHints();
    document.dispatchEvent(new CustomEvent("oiml:keys-changed"));
    toast(`Key removed for ${pid} — falling back to the server environment (if set).`, "success");
  } catch (err) {
    toast(err.message);
    btn.disabled = false;
  }
}

/* ---------------- providers ---------------- */

function providerHintText(pid) {
  if (!pid || pid === "stub") return "";
  const entry = keyEntryFor(pid);
  if (entry && entry.set) return "Using your saved key — encrypted at rest.";
  if (state.keys.loaded && !state.keys.auth) {
    const p = state.providers.find((x) => x.id === pid);
    if (p && p.available) return "Using a key from the server environment.";
  } else if (entry && entry.env_set) {
    return "Using a key from the server environment.";
  }
  return "No key set — add one in Settings to use this provider.";
}

function updateProviderHints() {
  const evalHint = $("#provider-hint");
  if (evalHint) evalHint.textContent = providerHintText($("#provider-select")?.value);
  const benchHint = $("#bench-provider-hint");
  if (benchHint) benchHint.textContent = providerHintText($("#bench-provider")?.value);
}

function fillProviderSelect(sel, hintEl) {
  sel.innerHTML = "";
  for (const p of state.providers) {
    const label = `${p.label}${p.available ? "" : " — key not set"}`;
    sel.append(el("option", { value: p.id, text: label, disabled: !p.available }));
  }
  if (hintEl) hintEl.textContent = providerHintText(sel.value);
}

/* ---- model discovery: input + datalist per run panel -----------------
   The fetch only fills the dropdown, the placeholder and a quiet
   status line — evaluation is never blocked by it. */
const MODEL_CONTROLS = {
  eval: { sel: "#provider-select", input: "#model-input", list: "#model-options-eval", status: "#eval-model-status" },
  bench: { sel: "#bench-provider", input: "#bench-model", list: "#model-options-bench", status: "#bench-model-status" },
};

function clearModelOptions() {
  for (const which of Object.keys(MODEL_CONTROLS)) {
    const ctl = MODEL_CONTROLS[which];
    const list = $(ctl.list);
    const status = $(ctl.status);
    if (list) list.innerHTML = "";
    if (status) { status.textContent = ""; status.title = ""; status.classList.remove("loading"); }
  }
}

async function refreshModels(which) {
  const ctl = MODEL_CONTROLS[which];
  const sel = $(ctl.sel);
  const input = $(ctl.input);
  const list = $(ctl.list);
  const status = $(ctl.status);
  if (!sel || !input || !list || !status) return;
  const provider = sel.value || "stub";
  const token = ++state.modelFetch[which];
  list.innerHTML = ""; // drop the previous provider's options immediately
  status.textContent = "loading models…";
  status.title = "";
  status.classList.add("loading");
  try {
    const resp = await api(`/api/models?provider=${encodeURIComponent(provider)}`, {}, 20000);
    if (token !== state.modelFetch[which]) return; // superseded by a newer request
    for (const m of resp.models || []) list.append(el("option", { value: m }));
    if (!input.value.trim() && resp.default) input.placeholder = resp.default;
    status.textContent = "";
    status.classList.remove("loading");
  } catch (err) {
    if (token !== state.modelFetch[which]) return;
    status.textContent = "type a model id manually";
    status.title = err.message;
    status.classList.remove("loading");
  }
}

function onProviderSelectionChanged(which) {
  const ctl = MODEL_CONTROLS[which];
  const sel = $(ctl.sel);
  const input = $(ctl.input);
  if (!sel || !input) return;
  // Never keep a model id from the previous provider in the input.
  const p = state.providers.find((x) => x.id === sel.value);
  input.value = (p && p.default_model) || "";
  updateProviderHints();
  refreshModels(which);
}

/* Rebuild one provider select, preserving the current selection when it
   is still valid+available and falling back to the preferred default. */
function syncProviderSelect(which) {
  const ctl = MODEL_CONTROLS[which];
  const sel = $(ctl.sel);
  if (!sel) return;
  const previous = sel.value;
  fillProviderSelect(sel, $(which === "eval" ? "#provider-hint" : "#bench-provider-hint"));
  let next = null;
  if (previous && state.providers.some((p) => p.id === previous && p.available)) {
    next = previous;
  } else {
    const preferred = state.providers.find((p) => p.id === state.defaults.provider && p.available);
    next = (preferred && preferred.id)
      || ((state.providers.find((p) => p.available) || {}).id)
      || "";
  }
  sel.value = next;
  if (next !== previous) onProviderSelectionChanged(which);
}

function renderProviderControls() {
  syncProviderSelect("eval");
  syncProviderSelect("bench");
  updateProviderHints();
}

for (const which of Object.keys(MODEL_CONTROLS)) {
  const selEl = $(MODEL_CONTROLS[which].sel);
  if (selEl) selEl.addEventListener("change", () => onProviderSelectionChanged(which));
}

function applyHealth(h) {
  state.providers = Array.isArray(h.providers) ? h.providers : [];
  state.defaults = h.defaults || { provider: "stub", model: "" };
  renderProviderControls();
  const units = $("#stat-units");
  if (units) units.textContent = Number(h.corpus_units).toLocaleString("en-US");
  if (h.db) state.auth.dbDown = h.db.storage_mode !== "cloud";
  syncAuthModal();
}

/* Minimum backend build this frontend expects (YYYYMMDDHHMM, the
   server's start time). An older build means a stale server process:
   it serves this NEW frontend from disk but runs OLD backend code in
   memory — the cause of "Unknown endpoint" and legacy error messages.
   Bump when backend.py changes behavior. */
const MIN_BACKEND_BUILD = "202609200500";

function checkBackendFreshness(h) {
  const banner = $("#stale-server-banner");
  if (!banner) return;
  const build = String(h.build || "");
  if (build && build < MIN_BACKEND_BUILD) {
    banner.hidden = false;
    $("#stale-server-detail").textContent =
      `server build ${build} is older than required ${MIN_BACKEND_BUILD}`;
  } else {
    banner.hidden = true;
  }
}

async function initHealth() {
  try {
    const h = await api("/api/health", {}, 120000);
    applyHealth(h);
    checkBackendFreshness(h);
    $("#health-pill").innerHTML = "";
    $("#health-pill").append(el("span", { class: "dot dot-green" }), el("span", { text: "Backend online" }));
    $("#corpus-note").textContent = `corpus: ${h.corpus_units} units · OIML R 76-1:2006`;
  } catch (err) {
    $("#health-pill").innerHTML = "";
    $("#health-pill").append(el("span", { class: "dot dot-red" }), el("span", { text: "Backend offline" }));
    toast(`Health check failed: ${err.message}`);
  }
}

/* Key changes (Settings save/remove, sign in, sign out) flip provider
   availability and model visibility per user — refetch immediately, no
   page reload. */
document.addEventListener("oiml:keys-changed", () => {
  initHealth().then(() => {
    // The selection may be unchanged (same provider, new key): refetch
    // the model lists regardless so the source is current.
    refreshModels("eval");
    refreshModels("bench");
  });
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
  let caseObj;  try {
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
  const startedAt = Date.now();
  startProgress();
  try {
    const resp = await api("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model, case: caseObj }),
    }, 900000);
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
    const aborted = err.name === "AbortError" || /abort/i.test(String(err.message));
    if (aborted) {
      // The server keeps running after a browser-side timeout; live
      // evaluations can take many minutes under provider rate limits.
      // Watch History and render the result when it lands.
      stopProgress(false);
      toast(
        "Still processing on the server — live evaluations can take several " +
        "minutes under rate limits. The result will appear here and in " +
        "History when it finishes.", "warn");
      watchRunCompletion(caseObj.case_id, provider, model, startedAt);
    } else {
      stopProgress(false);
      $("#result-placeholder").classList.remove("hidden");
      toast(err.message);
    }
  } finally {
    btn.disabled = false;
  }
});

/* After a timed-out evaluation, poll History until the server-side run
   completes, then render it automatically (self-healing UX). */
let runWatcher = null;
function watchRunCompletion(caseId, provider, modelHint, startedAtMs) {
  if (runWatcher) clearInterval(runWatcher);
  const deadline = Date.now() + 12 * 60 * 1000; // watch up to 12 minutes
  runWatcher = setInterval(async () => {
    if (Date.now() > deadline) {
      clearInterval(runWatcher);
      runWatcher = null;
      toast("The run is taking unusually long — check the History tab.", "warn");
      return;
    }
    try {
      const runs = await api("/api/runs", {}, 30000);
      const match = (runs || []).find((r) =>
        r.case_id === caseId && r.provider === provider &&
        Date.parse(r.timestamp + "Z") >= startedAtMs - 60000);
      if (!match) return;
      clearInterval(runWatcher);
      runWatcher = null;
      const full = await api(`/api/runs/${encodeURIComponent(match.run_id)}`, {}, 30000);
      const res = full.result || full;
      renderResult($("#result-panel"), res, full.expected_decision ?? match.expected_decision, {
        provider: match.provider, model: match.model || modelHint,
        runId: match.run_id, context: full.retrieved_context || [],
      });
      $("#result-panel").classList.remove("hidden");
      toast("Evaluation complete (recovered from History).", "success");
    } catch (_) { /* transient polling errors are ignored */ }
  }, 10000);
}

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

function verifyCard(title, text) {
  return el("div", { class: "verify-card" },
    el("span", { class: "tick", text: "✓" }),
    el("b", { text: title }),
    el("span", { text }),
  );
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
    el("div", { class: "result-cols" },
      el("div", { class: "col-stack" },
        el("div", { class: "card" },
          el("div", { class: "card-head" }, el("h3", { text: "Applicable clauses" })),
          el("div", { class: "chip-row" }, ...clauses)),
        el("div", { class: "card" },
          el("div", { class: "card-head" }, el("h3", { text: "Identified parameters" })),
          el("div", { class: "chip-row" }, ...params)),
      ),
      el("div", { class: "card" },
        el("div", { class: "card-head" }, el("h3", { text: "Retrieved context" }),
          el("span", { class: "card-note", text: "top 8 · hybrid retrieval · clause ids" })),
        contextList(meta.context)),
    ),
    el("div", { class: "verify-grid" },
      verifyCard("M5.7 — Reasoning validation", "Schema, applicability and criterion structure validated deterministically."),
      verifyCard("M7 — Evidence verification", "Required evidence present, typed, and bound to parameters."),
      verifyCard("M3 — Deterministic evaluation", "Three-valued logic over computable criteria — no LLM in the final decision.")),
  );

  if (meta.provider || meta.runId) {
    container.append(el("p", { class: "hint" },
      `${meta.runId ? `run ${meta.runId}` : ""}${meta.provider ? ` · provider ${meta.provider}${meta.model ? ` (${meta.model})` : ""}` : ""} · archived to history`));
  }
}

/* ---------------- case library ---------------- */

function skeletonRows(tbody, cols, rows = 4) {
  tbody.innerHTML = "";
  const widths = ["w-60", "w-80", "w-100", "w-80"];
  for (let i = 0; i < rows; i++) {
    const tr = el("tr", { class: "skel-row" });
    for (let c = 0; c < cols; c++) {
      tr.append(el("td", {}, el("span", { class: `skel ${widths[(i + c) % widths.length]}` })));
    }
    tbody.append(tr);
  }
}

function renderLibrary() {
  const filter = (state.filters.library || "").trim().toLowerCase();
  const all = state.libraryCases || [];
  const cases = filter
    ? all.filter((rec) => {
        const c = rec.case ?? {};
        return `${c.case_id ?? ""} ${c.query ?? ""}`.toLowerCase().includes(filter);
      })
    : all;
  const tbody = $("#library-table tbody");
  tbody.innerHTML = "";
  $("#library-empty").classList.toggle("hidden", cases.length > 0);
  $("#library-count").textContent = `${cases.length} case${cases.length === 1 ? "" : "s"}`;
  for (const rec of cases) {
    const c = rec.case ?? {};
    const loadBtn = el("button", {
      class: "icon-btn", type: "button", title: "Load into editor", html: ICON_LOAD,
      onclick: async () => {
        loadCaseIntoEditor(c);
        $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === "evaluate"));
        $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-evaluate"));
        toast(`Loaded ${c.case_id ?? "case"} into the editor.`, "success");
      },
    });
    const delBtn = el("button", {
      class: "icon-btn danger", type: "button", title: "Delete case", html: ICON_TRASH,
      onclick: async () => {
        try {
          await api(`/api/cases/${encodeURIComponent(rec.uid)}`, { method: "DELETE" }, 30000);
          toast("Case deleted.", "success");
          refreshLibrary();
        } catch (err) { toast(err.message); }
      },
    });
    tbody.append(el("tr", {},
      el("td", { class: "mono", text: fmtTime(rec.saved_at) }),
      el("td", { class: "mono", text: c.case_id ?? "—" }),
      el("td", { class: "truncate", title: c.query ?? "", text: truncate(c.query, 90) }),
      el("td", { class: "mono", text: String((c.test_case?.evidence ?? []).length) }),
      el("td", { class: "right" }, loadBtn, " ", delBtn),
    ));
  }
}

async function refreshLibrary() {
  const tbody = $("#library-table tbody");
  skeletonRows(tbody, 5);
  $("#library-empty").classList.add("hidden");
  $("#library-count").textContent = "…";
  try {
    const { data: cases, storage } = await apiMeta("/api/cases");
    state.libraryCases = Array.isArray(cases) ? cases : [];
    state.storage.cases = storage;
    renderLibrary();
  } catch (err) {
    tbody.innerHTML = "";
    $("#library-count").textContent = "—";
    toast(`Could not load case library: ${err.message}`);
  }
}

$("#btn-refresh-cases").addEventListener("click", refreshLibrary);
$("#library-search").addEventListener("input", (ev) => {
  state.filters.library = ev.target.value;
  renderLibrary();
});

/* ---------------- history ---------------- */

function renderRuns() {
  const filter = (state.filters.history || "").trim().toLowerCase();
  const all = state.runCases || [];
  const runs = filter
    ? all.filter((r) => `${r.case_id ?? ""} ${r.provider ?? ""} ${r.predicted_decision ?? ""}`.toLowerCase().includes(filter))
    : all;
  const tbody = $("#runs-table tbody");
  tbody.innerHTML = "";
  $("#runs-empty").classList.toggle("hidden", runs.length > 0);
  $("#history-count").textContent = `${runs.length} run${runs.length === 1 ? "" : "s"}`;
  const src = state.storage.runs
    || (state.auth.authenticated && state.auth.storage === "cloud" ? "cloud" : "local");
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
      el("td", {}, el("span", { class: `src-chip ${src}`, title: `Archived to ${src} storage`, text: src })),
    ));
  }
}

async function refreshRuns() {
  const tbody = $("#runs-table tbody");
  skeletonRows(tbody, 6);
  $("#runs-empty").classList.add("hidden");
  $("#history-count").textContent = "…";
  try {
    const { data: runs, storage } = await apiMeta("/api/runs");
    state.runCases = Array.isArray(runs) ? runs : [];
    state.storage.runs = storage;
    renderRuns();
  } catch (err) {
    tbody.innerHTML = "";
    $("#history-count").textContent = "—";
    toast(`Could not load run history: ${err.message}`);
  }
}

$("#btn-refresh-runs").addEventListener("click", refreshRuns);
$("#history-search").addEventListener("input", (ev) => {
  state.filters.history = ev.target.value;
  renderRuns();
});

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
  if (ev.key === "Escape") {
    $("#modal-backdrop").classList.add("hidden");
    closeAuth();
  }
});

/* ---------------- benchmark view ---------------- */

async function initBenchmarkChecklist() {
  const box = $("#case-checklist");
  box.innerHTML = "";
  if (state.benchCases.length === 0) {
    state.benchCases = await api("/api/benchmark-cases").catch(() => []);
  }
  $("#bench-count").textContent = `${state.benchCases.length} cases`;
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
  if (state.activeJobTimer) {
    toast("A benchmark job is already running — wait for it to finish.");
    return;
  }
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
    pollJob(job_id).catch(() => { $("#btn-run-bench").disabled = false; });
  } catch (err) {
    toast(err.message);
    $("#btn-run-bench").disabled = false;
  }
});

function perCaseHeader() {
  return el("div", { class: "pc-header" },
    el("span", {}),
    el("span", { text: "case" }),
    el("span", { text: "expected" }),
    el("span", { text: "predicted" }),
    el("span", { class: "r", text: "time" }),
  );
}

function perCaseRow(row, running) {
  let stateCls = "";
  let pred = el("span", { class: "hint", text: "pending" });
  if (row.error) {
    stateCls = "is-error";
    pred = el("span", { class: "pc-err", text: truncate(row.error, 46), title: row.error });
  } else if (row.predicted) {
    stateCls = "is-done";
    pred = el("span", { class: `decision-tag dt-${row.predicted}` },
      row.predicted,
      row.ok ? " " : el("span", { class: "mismatch", text: " ✗" }),
    );
  } else if (running) {
    stateCls = "is-running";
    pred = el("span", { class: "hint", text: "running…" });
  }
  return el("div", { class: `pc-row ${stateCls}` },
    el("span", { class: "pc-dot" }),
    el("span", { class: "cid", text: row.case_id }),
    el("span", { class: "exp", text: row.expected ? `expected ${row.expected}` : "—" }),
    pred,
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
  if (state.activeJobTimer) {
    clearInterval(state.activeJobTimer);
    state.activeJobTimer = null;
  }
  const timer = { id: null };
  // Stop ONLY this poller's interval: a late tick from an old job must
  // never clear a newer job's timer, and the run button unlocks only
  // when no job is being polled any more.
  const stop = () => {
    if (timer.id != null && state.activeJobTimer === timer.id) {
      clearInterval(timer.id);
      state.activeJobTimer = null;
    }
    if (state.activeJobTimer == null) {
      const runBtn = $("#btn-run-bench");
      if (runBtn) runBtn.disabled = false;
    }
  };
  const tick = async () => {
    let job;
    try {
      job = await api(`/api/benchmark/jobs/${encodeURIComponent(jobId)}`, {}, 30000);
    } catch (err) {
      if (state.jobRendered === jobId) toast(err.message);
      stop();
      return false;
    }
    if (state.jobRendered !== jobId) { // superseded by a newer job
      stop();
      return false;
    }

    $("#bench-job-status").textContent = job.status;
    $("#bench-job-status").className = `badge ${job.status}`;
    const pct = job.total ? Math.round((job.completed / job.total) * 100) : 0;
    $("#bench-progress-bar").style.width = `${pct}%`;
    $("#bench-progress-text").textContent =
      `${job.completed} / ${job.total} complete${job.current_case ? ` · running ${job.current_case}` : ""}${job.error ? ` · ${job.error}` : ""}`;

    const perCaseBox = $("#bench-per-case");
    perCaseBox.innerHTML = "";
    perCaseBox.append(perCaseHeader());
    const seen = new Set(job.per_case.map((r) => r.case_id));
    const allRows = [...job.per_case];
    if (state.benchCases.length && job.status === "running") {
      for (const c of state.benchCases) {
        if (!seen.has(c.case_id) && $("#case-checklist input[value='" + c.case_id + "']")?.checked) {
          allRows.push({ case_id: c.case_id, expected: null, predicted: null, ok: false });
        }
      }
    }
    for (const row of allRows) {
      perCaseBox.append(perCaseRow(row, row.case_id === job.current_case));
    }

    if (job.status === "done") {
      stop();
      const metricsBox = $("#bench-metrics");
      metricsBox.innerHTML = "";
      if (job.metrics) metricsBox.append(metricsPanel(job.metrics));
      toast("Benchmark job finished.", "success");
      return false;
    }
    return true;
  };
  const stillRunning = await tick();
  if (stillRunning && state.jobRendered === jobId) {
    timer.id = setInterval(tick, POLL_MS);
    state.activeJobTimer = timer.id;
  }
}

/* ---------------- boot ---------------- */

(async function boot() {
  await initAuth();
  applyRoute();          // landing (logged-out) vs console (signed-in / guest)
  await initHealth();    // powers provider selects + the landing stats strip
  await loadKeys();      // per-user provider keys (guests get env-only hints)
  updateProviderHints();
})();
