"use strict";
/* ========== 1. CONFIG ========== */
const API_BASE_URL = "http://127.0.0.1:8000";
let USE_LIVE_API = false;
const RISK_BANDS = { lowMax: 0.08, moderateMax: 0.15 }; // Low < 8%, Moderate 8-15%, Elevated >= 15%
const TIMEOUT_MS = 5000;

/* ========== API CONTRACT (all keys snake_case) ==========
GET /health   -> { "status": "ok" }

GET /metrics  -> {
  "cohort_size": 69987, "readmit_rate": 0.0898, "roc_auc": 0.65, "pr_auc": 0.16,
  "model_version": "model_v1",
  "feature_importance": [ { "feature": "num_lab_procedures", "importance": 0.11 } ],
  "diagnosis_groups":   [ { "group": "Circulatory", "count": 21389 } ]
}

POST /predict
Request: {
  "age_num": 65, "time_in_hospital": 4, "num_lab_procedures": 43, "num_medications": 15,
  "number_inpatient": 0, "number_emergency": 0, "number_outpatient": 0, "number_diagnoses": 7,
  "discharge_disposition": "1", "diag_1_group": "Circulatory", "insulin": "Steady",
  "change": "No", "diabetesMed": "Yes", "A1Cresult": "Not Tested", "max_glu_serum": "Not Tested"
}
Response: {
  "probability": 0.142, "risk_band": "Moderate",
  "top_factors": [ { "feature": "number_inpatient", "direction": "increases", "impact": 0.8 } ],
  "model_version": "model_v1"
}
direction is "increases" or "decreases".

CORS: the FastAPI backend must allow the frontend origin:
  from fastapi.middleware.cors import CORSMiddleware
  app.add_middleware(CORSMiddleware,
      allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
      allow_methods=["*"], allow_headers=["*"])
*/

/* ========== 2. API SERVICES ========== */
let apiBase = API_BASE_URL;

async function request(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(apiBase + path, { ...options, signal: controller.signal });
    if (!res.ok) throw new Error(`Server returned HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}
const getHealth = () => request("/health");
const getMetrics = () => request("/metrics");
const postPredict = (body) => request("/predict", {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
});

// The browser hides CORS details from JavaScript, so we list the likely causes.
function explainError(err) {
  if (err.name === "AbortError") return "The request timed out after 5 seconds.";
  if (err instanceof TypeError) return `Could not connect. Check that the backend is running, the URL is correct, and CORS allows ${location.origin} (add it to CORSMiddleware).`;
  return err.message;
}

/* ========== 3. DEMO DATA ========== */
const toList = (obj, key, value) => Object.entries(obj).map(([k, v]) => ({ [key]: k, [value]: v }));
const DEMO_DATA = {
  cohort_size: 69987, readmit_rate: 0.0898, roc_auc: 0.65, pr_auc: 0.16, // pr_auc is a placeholder
  model_version: "demo_heuristic",
  feature_importance: toList({ num_lab_procedures: 0.11, num_medications: 0.09, time_in_hospital: 0.08,
    discharge_disposition: 0.07, age_num: 0.06, number_inpatient: 0.055, number_diagnoses: 0.055,
    diag_1_group: 0.04, number_emergency: 0.02, insulin: 0.015 }, "feature", "importance"),
  diagnosis_groups: toList({ Circulatory: 21389, Other: 12124, Respiratory: 9491, Digestive: 6488,
    Diabetes: 5748, Injury: 4694, Musculoskeletal: 4064, Genitourinary: 3441, Neoplasms: 2538,
    Unknown: 10 }, "group", "count")
};

/* ========== 4. HEURISTIC (illustrative demo, not a trained model) ========== */
function demoPredict(d) {
  const discharge = { "1": -0.3, "6": 0.1, "3": 0.4, "2": 0.4, "5": 0.9, "22": 1.2, Other: 0 };
  const terms = {
    number_inpatient: 0.25 * Math.min(d.number_inpatient, 5),
    number_emergency: 0.08 * Math.min(d.number_emergency, 5),
    time_in_hospital: 0.04 * (d.time_in_hospital - 4),
    num_medications: 0.01 * (d.num_medications - 15),
    number_diagnoses: 0.03 * (d.number_diagnoses - 7),
    age_num: 0.01 * (Math.min(d.age_num, 85) - 50),
    insulin: d.insulin === "Up" || d.insulin === "Down" ? 0.2 : 0,
    discharge_disposition: discharge[d.discharge_disposition] ?? 0
  };
  const logit = Object.values(terms).reduce((sum, t) => sum + t, Math.log(0.09 / 0.91));
  const probability = Math.min(0.6, Math.max(0.02, 1 / (1 + Math.exp(-logit))));
  const top_factors = Object.entries(terms)
    .filter(([, v]) => v !== 0)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 3)
    .map(([feature, v]) => ({ feature, direction: v > 0 ? "increases" : "decreases", impact: Math.abs(v) }));
  return { probability, top_factors, model_version: DEMO_DATA.model_version };
}

/* ========== 5. RENDER ========== */
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 1) => (x * 100).toFixed(digits) + "%";

function showMessage(id, text) {
  $(id).textContent = text;
  $(id).hidden = !text;
}
function setBadge(text, cls = "") {
  $("badge").textContent = text;
  $("badge").className = "badge " + cls;
}
function renderBars(id, items, labelKey, valueKey) {
  const max = Math.max(...items.map((i) => i[valueKey]), 0) || 1;
  $(id).replaceChildren(...items.map((item) => {
    const li = document.createElement("li");
    const label = document.createElement("span");
    const track = document.createElement("span");
    const bar = document.createElement("span");
    const value = document.createElement("span");
    label.textContent = item[labelKey];
    bar.className = "bar";
    bar.style.width = (100 * item[valueKey] / max) + "%";
    value.textContent = item[valueKey].toLocaleString("en-US", { maximumFractionDigits: 3 });
    track.append(bar);
    li.append(label, track, value);
    return li;
  }));
}
function renderMetrics(m, title, source) {
  $("kpiTitle").textContent = title;
  $("kCohort").textContent = m.cohort_size.toLocaleString("en-US");
  $("kRate").textContent = pct(m.readmit_rate, 2);
  $("kRoc").textContent = m.roc_auc.toFixed(2);
  $("kPr").textContent = m.pr_auc.toFixed(2);
  $("source").textContent = "Chart source: " + source;
  renderBars("featureChart", m.feature_importance, "feature", "importance");
  renderBars("diagChart", m.diagnosis_groups, "group", "count");
}
const showDemoMetrics = () => renderMetrics(DEMO_DATA, "Sample / Demo Metrics", "demo data (illustrative sample values)");

function bandFor(p) {
  if (p < RISK_BANDS.lowMax) return "Low";
  return p < RISK_BANDS.moderateMax ? "Moderate" : "Elevated";
}
function renderResult(r) {
  const band = r.risk_band || bandFor(r.probability);
  $("prob").textContent = pct(r.probability);
  $("band").textContent = band + " risk";
  $("band").className = "band " + String(band).toLowerCase();
  const position = (p) => Math.min(100, (p / 0.6) * 100) + "%";
  $("marker").style.left = position(r.probability);
  $("baseline").style.left = position(DEMO_DATA.readmit_rate);
  const factors = Array.isArray(r.top_factors) ? r.top_factors : [];
  $("factorsBox").hidden = factors.length === 0;
  $("factors").replaceChildren(...factors.map((f) => {
    const li = document.createElement("li");
    li.textContent = `${f?.feature} ${f?.direction} estimated risk`;
    return li;
  }));
  $("version").textContent = "Model version: " + (r.model_version || "not provided");
  $("output").hidden = false;
  $("empty").hidden = true;
}
function clearResult() {
  $("output").hidden = true;
  $("empty").hidden = false;
  showMessage("banner", "");
}

/* ========== 6. VALIDATION ========== */
function validateMetrics(m) {
  const num = (v) => Number.isFinite(v) && v >= 0;
  const list = (a, label, value) => Array.isArray(a) && a.length > 0 &&
    a.every((i) => i && typeof i[label] === "string" && num(i[value]));
  const ok = m && ["cohort_size", "readmit_rate", "roc_auc", "pr_auc"].every((k) => num(m[k])) &&
    list(m.feature_importance, "feature", "importance") && list(m.diagnosis_groups, "group", "count");
  if (!ok) throw new Error("The data does not match the GET /metrics shape.");
  return m;
}
function readForm() {
  const data = Object.fromEntries(new FormData($("form")));
  // Convert numeric fields to numbers. Other values stay as strings.
  $("form").querySelectorAll("input[type=number], input[type=range]")
    .forEach((el) => { data[el.name] = Number(el.value); });
  return data;
}

/* ========== 7. EVENT HANDLERS ========== */
// Counters ignore late replies after the user changes mode or URL.
let connectionId = 0;
let predictId = 0;

async function testConnection() {
  const id = ++connectionId;
  setBadge("Testing…");
  try {
    const health = await getHealth();
    if (health?.status !== "ok") throw new Error("/health did not return status ok.");
    if (id !== connectionId) return false;
    setBadge("FastAPI Connected", "ok");
    showMessage("notice", USE_LIVE_API ? "" : "Backend is reachable. Turn on the switch to use it.");
    return true;
  } catch (err) {
    if (id !== connectionId) return false;
    setBadge("API Offline - Fallback to Demo", "off");
    showMessage("notice", explainError(err));
    return false;
  }
}
async function loadLiveMetrics() {
  await testConnection();
  const id = connectionId;
  try {
    const metrics = validateMetrics(await getMetrics());
    if (id === connectionId) renderMetrics(metrics, "Live FastAPI Metrics", "GET /metrics");
  } catch (err) {
    if (id !== connectionId) return;
    showDemoMetrics();
    showMessage("notice", "Live metrics unavailable, showing demo data. " + explainError(err));
  }
}
function resetConnection() {
  connectionId++;
  predictId++;
  setLoading(false);
  clearResult();
  showMessage("notice", "");
  showDemoMetrics();
  if (USE_LIVE_API) loadLiveMetrics();
  else setBadge("Demo Mode");
}
function setLoading(on) {
  $("spinner").hidden = !on;
  $("predictBtn").disabled = on;
}
async function handlePredict(event) {
  event.preventDefault(); // the browser has already checked min, max and required
  const id = ++predictId;
  const data = readForm();
  clearResult();
  if (!USE_LIVE_API) return renderResult(demoPredict(data));
  setLoading(true);
  $("empty").hidden = true;
  let result;
  try {
    result = await postPredict(data);
    const p = result?.probability;
    if (!Number.isFinite(p) || p < 0 || p > 1) throw new Error("Invalid probability in response.");
    if (id !== predictId) return;
    setBadge("FastAPI Connected", "ok");
  } catch (err) {
    if (id !== predictId) return;
    result = demoPredict(data);
    setBadge("API Offline - Fallback to Demo", "off");
    showMessage("banner", "Backend unreachable - showing demo estimate. " + explainError(err));
  }
  setLoading(false);
  renderResult(result);
}
async function handleFile(event) {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const metrics = validateMetrics(JSON.parse(await file.text()));
    connectionId++; // stop a pending live request from replacing the file data
    renderMetrics(metrics, "Metrics from uploaded file", file.name);
    showMessage("notice", "");
    if (USE_LIVE_API) testConnection();
    else setBadge("Demo Mode");
  } catch (err) {
    showMessage("notice", "Could not load this file. " + err.message);
  }
  event.target.value = ""; // lets the same file be chosen again
}

/* ========== START ========== */
$("apiUrl").value = API_BASE_URL;
$("liveToggle").checked = USE_LIVE_API;
$("liveToggle").addEventListener("change", (e) => { USE_LIVE_API = e.target.checked; resetConnection(); });
$("apiUrl").addEventListener("change", (e) => {
  apiBase = e.target.value.trim().replace(/\/+$/, "") || API_BASE_URL;
  resetConnection();
});
$("testBtn").addEventListener("click", testConnection);
$("metricsFile").addEventListener("change", handleFile);
$("age_num").addEventListener("input", (e) => { $("ageOut").textContent = e.target.value; });
$("form").addEventListener("submit", handlePredict);
// An old estimate must not stay beside changed inputs.
$("form").addEventListener("input", () => { predictId++; setLoading(false); clearResult(); });
resetConnection();