"use strict";
/* The page talks to the FastAPI backend. When the backend serves this page (port 8000)
   the address is simply "same site"; otherwise fall back to the default local address. */
const API_BASE = location.port === "8000" ? "" : "http://127.0.0.1:8000";
const TIMEOUT_MS = 10000;
const DIAL_MAX = 0.5;        // the dial shows 0-50%
const DIAL_LENGTH = 270.18;  // length of the dial arc (pi * 86)

let OPTS = null;     // dropdown values, defaults and ranges from GET /options
let METRICS = null;  // model metrics from GET /metrics
let currentId = null;

/* ---------- API ---------- */
async function request(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
        const res = await fetch(API_BASE + path, { ...options, signal: controller.signal });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) {
            const details = Array.isArray(body.details) ? " " + body.details.join("; ") : "";
            throw new Error((body.error || `Request failed (${res.status})`) + details);
        }
        return body;
    } finally {
        clearTimeout(timer);
    }
}
const sendJson = (method, path, body) => request(path, {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
});

/* ---------- wording ---------- */
const LABELS = {
    age_num: "Age", time_in_hospital: "Days in hospital", num_lab_procedures: "Lab tests",
    num_procedures: "Procedures", num_medications: "Medications given", number_diagnoses: "Diagnoses recorded",
    number_inpatient: "Inpatient visits last year", number_emergency: "Emergency visits last year",
    number_outpatient: "Outpatient visits last year", total_prior_visits: "Total visits last year",
    num_drugs_used: "Diabetes drugs in use", num_drug_changes: "Diabetes drug dose changes",
    discharge_disposition: "Discharged to", admission_type: "Admission type", admission_source: "Admitted from",
    diag_1: "Main diagnosis", diag_2: "Second diagnosis", diag_3: "Third diagnosis",
    medical_specialty: "Medical specialty", payer_code: "Payer", race: "Race", gender: "Gender",
    A1Cresult: "A1C blood test", max_glu_serum: "Glucose serum test", change: "Diabetes medication changed",
    diabetesMed: "On diabetes medication", insulin: "Insulin"
};
const label = (f) => LABELS[f] || (f.charAt(0).toUpperCase() + f.slice(1));

const DRUG_TEXT = { No: "Not taking", Steady: "Taking, steady dose", Up: "Dose increased", Down: "Dose decreased" };
const OPTION_TEXT = {
    A1Cresult: { "Not tested": "Not tested", Norm: "Normal", ">7": "Above 7%", ">8": "Above 8%" },
    max_glu_serum: { "Not tested": "Not tested", Norm: "Normal", ">200": "Above 200", ">300": "Above 300" },
    change: { No: "No", Ch: "Yes, it was changed" },
    diabetesMed: { Yes: "Yes", No: "No" }
};
const DIAG_TEXT = { V_code: "Supplementary factors (V codes)", E_code: "External causes (E codes)" };

function optionText(field, value) {
    if (OPTION_TEXT[field] && OPTION_TEXT[field][value]) return OPTION_TEXT[field][value];
    if (/^diag_/.test(field)) return DIAG_TEXT[value] || value;
    if (OPTS && OPTS.drug_columns.includes(field)) return DRUG_TEXT[value] || value;
    let text = String(value);
    if (field === "discharge_disposition") {
        text = text.replace(/^Discharged\/transferred\/referred (to|another)\s*/i, "Referred to ")
            .replace(/^Discharged\/transferred (to|within this institution to)\s*/i, "Transferred to ")
            .replace(/^Discharged to /i, "Home – ").replace(/\s+\.$/, "");
        if (text === "Home – home") text = "Home";
    }
    return text.length > 64 ? text.slice(0, 61) + "…" : text;
}

/* ---------- helpers ---------- */
const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
};

/* ---------- form ---------- */
// Fields in these groups are only sent when the user changed them, so the backend can say
// which factors were just assumed.
const SKIPPABLE = new Set(["gender", "race", "medical_specialty", "payer_code", "diag_2", "diag_3",
    "admission_type", "admission_source"]);

function makeSelect(field, values, selected) {
    const wrap = el("div", "field");
    const lab = el("label", "", label(field));
    const sel = document.createElement("select");
    lab.htmlFor = sel.id = sel.name = field;
    for (const v of values) {
        const o = el("option", "", optionText(field, v));
        o.value = v;
        o.selected = v === selected;
        sel.append(o);
    }
    wrap.append(lab, sel);
    return wrap;
}

function buildForm() {
    const d = OPTS.defaults;
    for (const name of OPTS.numeric_inputs) {
        const input = $(name);
        const [lo, hi] = OPTS.ranges[name];
        input.min = lo; input.max = hi; input.value = d[name];
        const hint = document.querySelector(`[data-range="${name}"]`);
        if (hint) hint.textContent = `(${lo}–${hi})`;
    }
    $("ageOut").textContent = $("age_num").value;

    const fromOptions = (f) => OPTS.options[f];
    const flags = { change: ["No", "Ch"], diabetesMed: ["Yes", "No"] };
    const build = (fields) => fields.map((f) => makeSelect(f, flags[f] || fromOptions(f), d[f]));

    $("dxFields").replaceChildren(...build(["diag_1", "discharge_disposition", "admission_type", "admission_source"]));
    $("txFields").replaceChildren(...build(["insulin", "diabetesMed", "change", "A1Cresult", "max_glu_serum"]));
    const otherDrugs = OPTS.drug_columns.filter((f) => f !== "insulin");
    $("moreFields").replaceChildren(...build(["gender", "race", "medical_specialty", "payer_code", "diag_2", "diag_3", ...otherDrugs]));
    OPTS.drug_columns.forEach((f) => { if (f !== "insulin") SKIPPABLE.add(f); });
}

function readForm() {
    const data = Object.fromEntries(new FormData($("form")));
    $("form").querySelectorAll("input[type=number], input[type=range]")
        .forEach((i) => { data[i.name] = Number(i.value); });
    for (const name of Object.keys(data)) {
        if (SKIPPABLE.has(name) && data[name] === OPTS.defaults[name]) delete data[name];
    }
    return data;
}

function fillForm(inputs) {
    buildForm();   // start from typical values, then apply what was saved
    for (const [name, value] of Object.entries(inputs)) {
        const control = $(name);
        if (control) control.value = value;
    }
    $("ageOut").textContent = $("age_num").value;
}

/* ---------- readout ---------- */
function setDial(prob) {
    const frac = Math.min(prob / DIAL_MAX, 1);
    $("dialFill").style.strokeDashoffset = DIAL_LENGTH * (1 - frac);
}
function placeAverageTick(rate) {
    const theta = Math.PI * (1 - Math.min(rate / DIAL_MAX, 1));
    const at = (r) => [100 + r * Math.cos(theta), 104 - r * Math.sin(theta)];
    const [x1, y1] = at(77), [x2, y2] = at(95);
    const tick = $("avgTick");
    tick.setAttribute("x1", x1); tick.setAttribute("y1", y1);
    tick.setAttribute("x2", x2); tick.setAttribute("y2", y2);
}

function factorLine(f) {
    const li = el("li");
    li.append(el("span", `arrow ${f.direction === "increases" ? "up" : "down"}`, f.direction === "increases" ? "▲" : "▼"));
    const value = typeof f.value === "number" ? f.value : optionText(f.feature, f.value);
    li.append(el("span", "", `${label(f.feature)}: ${value}`));
    const why = f.direction === "increases" ? "Raises the estimate" : "Lowers the estimate";
    li.append(el("span", "why", f.assumed ? `${why} (typical value assumed – not entered)` : why));
    return li;
}

function renderContributionChart(containerId, factors, emptyMessage) {
    const container = $(containerId);
    container.replaceChildren();
    if (!Array.isArray(factors) || !factors.length) {
        container.append(el("p", "chart-empty", emptyMessage));
        return;
    }
    const max = Math.max(...factors.map((f) => Math.abs(Number(f.signed_impact ?? f.impact ?? 0))), 0.000001);
    for (const f of factors) {
        const value = Number(f.signed_impact ?? ((f.direction === "increases" ? 1 : -1) * Number(f.impact || 0)));
        const row = el("div", "contribution-row");
        const title = el("div", "contribution-title");
        title.append(el("strong", "", label(f.feature)));
        const displayValue = typeof f.value === "number" ? f.value : optionText(f.feature, f.value);
        title.append(el("span", "", `${displayValue}${f.assumed ? " · typical value assumed" : ""}`));
        const track = el("div", "contribution-track");
        const bar = el("span", `contribution-bar ${value >= 0 ? "positive" : "negative"}`);
        bar.style.width = `${Math.max(2, Math.abs(value) / max * 48)}%`;
        if (value >= 0) bar.style.left = "50%";
        else { bar.style.right = "50%"; }
        track.append(bar);
        const direction = el("span", `contribution-direction ${value >= 0 ? "positive-text" : "negative-text"}`,
            value >= 0 ? "↑ increases" : "↓ decreases");
        row.append(title, track, direction);
        container.append(row);
    }
}

function renderResult(record) {
    const r = record.result;
    const los = record.los_result;
    if (los) {
        $("losDays").textContent = Number(los.predicted_days).toFixed(1);
        $("losRounded").textContent = `Rounded estimate: ${los.predicted_days_rounded} day(s) · ${los.model}`;
        $("losResult").dataset.ready = "true";
    } else {
        $("losDays").textContent = "–";
        $("losRounded").textContent = "Length-of-stay model result was not returned.";
        $("losResult").dataset.ready = "false";
    }
    $("readout").dataset.band = r.risk_band.toLowerCase();
    $("prob").textContent = pct(r.probability);
    $("verdict").textContent = `${r.risk_band} risk`;
    setDial(r.probability);
    const avg = METRICS ? pct(METRICS.readmit_rate) : "9%";
    $("flag").textContent = (r.high_risk
        ? "The model flags this patient as high risk. "
        : "The model does not flag this patient as high risk. ") + `The average patient is at ${avg}.`;
    $("factors").replaceChildren(...r.top_factors.map(factorLine));
    renderContributionChart("readmissionFactors", r.top_factors, "No per-patient explanation was returned by this model.");
    renderContributionChart("losFactors", los && los.top_factors, "The LOS model did not provide per-patient feature contributions. Prediction is still available.");
    $("losExplanationNote").textContent = los && los.explanation_available
        ? "The strongest positive and negative feature contributions for this patient's estimated stay."
        : "To enable this chart, the saved LOS estimator must support LightGBM pred_contrib explanations.";
    $("patientExplanations").hidden = false;
    $("version").textContent = `Assessment ${record.id} · model ${r.model_version}`;
    $("detail").hidden = false;
}

function setCurrent(record) {
    currentId = record.id;
    $("updateBtn").hidden = false;
    renderResult(record);
}

/* ---------- metrics and charts ---------- */
function renderBars(id, items, labelKey, valueKey, nameFn, format) {
    const max = Math.max(...items.map((i) => i[valueKey]), 0) || 1;
    $(id).replaceChildren(...items.map((item) => {
        const li = el("li");
        const track = el("span", "track");
        const bar = el("span", "bar");
        bar.style.width = (100 * item[valueKey] / max) + "%";
        track.append(bar);
        li.append(el("span", "", nameFn(item[labelKey])), track, el("span", "", format(item[valueKey])));
        return li;
    }));
}
function renderMetrics(m) {
    $("kCohort").textContent = m.cohort_size.toLocaleString("en-US");
    $("kRate").textContent = pct(m.readmit_rate);
    $("kRoc").textContent = m.roc_auc.toFixed(2);
    $("kPrec").textContent = pct(m.precision_at_threshold, 0);
    placeAverageTick(m.readmit_rate);
    renderBars("featureChart", m.feature_importance, "feature", "importance", label, (v) => pct(v, 1));
    renderBars("diagChart", m.diagnosis_groups.filter((g) => g.count > 50), "group", "count",
        (g) => DIAG_TEXT[g] || g, (v) => v.toLocaleString("en-US"));
}

/* ---------- recent assessments ---------- */
function renderHistory(list) {
    if (list.length === 0) {
        $("history").replaceChildren(el("li", "empty", "Nothing yet. Estimates you run appear here until the server restarts."));
        return;
    }
    $("history").replaceChildren(...list.map((rec) => {
        const r = rec.result;
        const li = el("li", rec.id === currentId ? "active" : "");
        li.append(el("span", "pct", pct(r.probability)));
        li.append(el("span", `chip ${r.risk_band.toLowerCase()}`, r.risk_band));
        const i = rec.inputs;
        const bits = [i.age_num !== undefined ? `Age ${i.age_num}` : null,
        i.time_in_hospital !== undefined ? `${i.time_in_hospital} days in hospital` : null,
        rec.created_at.replace("T", " ").slice(11, 16) + " UTC"].filter(Boolean);
        li.append(el("span", "meta", bits.join(" · ")));
        const open = el("button", "ghost", "Open");
        open.type = "button";
        open.addEventListener("click", () => openAssessment(rec.id));
        li.append(open);
        return li;
    }));
}
async function refreshHistory() {
    try { renderHistory((await request("/predictions")).predictions); } catch { /* shown by connect() */ }
}

/* ---------- actions ---------- */
function showFormError(text) { $("formError").textContent = text; $("formError").hidden = !text; }
function busy(on) {
    $("readout").classList.toggle("spin", on);
    $("predictBtn").disabled = on;
    $("updateBtn").disabled = on;
    $("predictBtn").textContent = on ? "Predicting both…" : "Predict both targets";
}

async function run(call) {
    showFormError("");
    if (!$("form").reportValidity()) return;
    busy(true);
    try {
        setCurrent(await call());
        await refreshHistory();
    } catch (err) {
        showFormError(err.name === "TypeError" ? "Lost connection to the estimator. Check that the server is still running." : err.message);
    }
    busy(false);
}
const estimate = (e) => { e.preventDefault(); run(() => sendJson("POST", "/predict", readForm())); };
const updateCurrent = () => run(() => sendJson("PUT", "/predictions/" + currentId, readForm()));

async function openAssessment(id) {
    try {
        const record = await request("/predictions/" + id);
        fillForm(record.inputs);
        setCurrent(record);
        await refreshHistory();
        $("estimate").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
        showFormError(err.message);
    }
}

async function connect() {
    $("offline").hidden = true;
    try {
        [OPTS, METRICS] = await Promise.all([request("/options"), request("/metrics")]);
        buildForm();
        renderMetrics(METRICS);
        $("predictBtn").disabled = false;
        await refreshHistory();
    } catch (err) {
        OPTS = null;
        $("predictBtn").disabled = true;
        $("offline").hidden = false;
    }
}

/* ---------- start ---------- */
$("age_num").addEventListener("input", (e) => { $("ageOut").textContent = e.target.value; });
$("form").addEventListener("submit", estimate);
$("updateBtn").addEventListener("click", updateCurrent);
$("retryBtn").addEventListener("click", connect);
connect();