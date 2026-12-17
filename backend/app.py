"""
Hospital readmission API (FastAPI).

Run:
    python backend/build_assets.py                      # once, creates models/app_assets.json
    uvicorn app:app --reload --port 8000 --app-dir backend
    (or: python backend/app.py)

Then open http://127.0.0.1:8000  -> the website (served from /frontend)
         http://127.0.0.1:8000/docs -> interactive API docs

Routes
    GET  /                      list of routes
    GET  /health                is the server up?
    GET  /options               dropdown values, defaults, allowed ranges
    GET  /metrics               model metrics for the dashboard
    POST /predict               create a prediction (saved in memory)
    GET  /predictions           list saved predictions (newest first)
    GET  /predictions/<id>      one saved prediction
    PUT  /predictions/<id>      change some inputs and re-run the model
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS = BASE_DIR / "models"

# ---------- load model files once, when the server starts ----------
model = joblib.load(MODELS / "readmission_lgbm.joblib")
encoder = joblib.load(MODELS / "ordinal_encoder.joblib")
meta = json.load(open(MODELS / "model_meta.json"))

# Second model from 3_target_a.ipynb: regression for length of stay (days).
los_model = joblib.load(MODELS / "los_lgbm.joblib")
los_encoder = joblib.load(MODELS / "los_encoder.joblib")
los_meta = json.load(open(MODELS / "los_meta.json"))
try:
    assets = json.load(open(MODELS / "app_assets.json"))
except FileNotFoundError:
    raise SystemExit("models/app_assets.json not found. Run:  python backend/build_assets.py")

FEATURES = meta["feature_order"]
CAT_COLS = meta["categorical_columns"]
THRESHOLD = meta["threshold"]
DEFAULTS = assets["defaults"]
RANGES = assets["ranges"]
OPTIONS = assets["options"]
DRUGS = assets["drug_columns"]
NUMERIC = assets["numeric_inputs"]
CAL_X, CAL_Y = assets["calibration"]["x"], assets["calibration"]["y"]

# fields the client may send (everything the form can set)
ALLOWED_INPUTS = set(NUMERIC) | set(CAT_COLS) | {"change", "diabetesMed"}

app = FastAPI(title="Hospital readmission API")
# lets the frontend (another port) call this API
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PREDICTIONS = {}  # id -> record. In memory only: cleared when the server restarts.


# ---------- helpers ----------
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_flag(value, true_word, false_word):
    """'Ch'/'No', 'Yes'/'No', true/false, 1/0  ->  1 or 0 (as in the training data)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if value == true_word:
        return 1
    if value == false_word:
        return 0
    raise ValueError(f"must be '{true_word}' or '{false_word}'")


def build_patient(inputs):
    """Merge user inputs with defaults, validate, clip, and add derived features.
    Returns (patient_dict, errors_list)."""
    errors = []
    unknown = sorted(set(inputs) - ALLOWED_INPUTS)
    if unknown:
        errors.append(f"unknown field(s): {', '.join(unknown)}")

    p = {**DEFAULTS, **{k: v for k, v in inputs.items() if k in ALLOWED_INPUTS}}

    # numbers: must be numeric, clipped to the range seen in training
    raw_numbers = {}
    for c in NUMERIC:
        v = p[c]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            errors.append(f"{c}: must be a number")
            continue
        raw_numbers[c] = v
        lo, hi = RANGES[c]
        p[c] = int(min(max(round(v), lo), hi))

    # categories: must be a value the encoder knows
    for c in CAT_COLS:
        if p[c] not in OPTIONS[c]:
            errors.append(f"{c}: '{p[c]}' is not valid. Use one of /options -> options.{c}")

    # binary flags
    for c, (yes, no) in {"change": ("Ch", "No"), "diabetesMed": ("Yes", "No")}.items():
        try:
            p[c] = to_flag(p[c], yes, no)
        except ValueError as e:
            errors.append(f"{c}: {e}")

    if errors:
        return None, errors

    # derived features (same formulas as notebook 1)
    p["num_drugs_used"] = sum(p[d] != "No" for d in DRUGS)
    p["num_drug_changes"] = sum(p[d] in ("Up", "Down") for d in DRUGS)
    visits = sum(round(raw_numbers[c]) for c in ("number_outpatient", "number_emergency", "number_inpatient"))
    p["total_prior_visits"] = min(visits, assets["total_prior_visits_cap"])
    return p, []


def band_for(prob):
    if prob < 0.08:
        return "Low"
    return "Moderate" if prob < 0.15 else "Elevated"


def run_model(patient, given):
    row = pd.DataFrame([patient])
    encoded = pd.DataFrame(encoder.transform(row[CAT_COLS]), columns=CAT_COLS)
    X = pd.concat([row.drop(columns=CAT_COLS), encoded], axis=1)[FEATURES].astype(float)

    score = float(model.predict_proba(X)[0, 1])               # raw model score
    estimated = float(np.interp(score, CAL_X, CAL_Y))        # calibrated ~ real-life rate

    # per-feature push on this prediction (log-odds), built into LightGBM
    contrib = model.predict(X, pred_contrib=True)[0][:-1]
    order = np.argsort(-np.abs(contrib))[:6]
    top_factors = [{
        "feature": FEATURES[i],
        "value": patient[FEATURES[i]],
        "direction": "increases" if contrib[i] > 0 else "decreases",
        "impact": round(float(abs(contrib[i])), 3),
        "signed_impact": round(float(contrib[i]), 6),
        # True when the user did not send this field and we filled in a typical value
        "assumed": FEATURES[i] in ALLOWED_INPUTS and FEATURES[i] not in given,
    } for i in order]

    return {
        "probability": round(estimated, 4),
        "risk_band": band_for(estimated),
        "raw_score": round(score, 4),
        "threshold": round(THRESHOLD, 4),
        "high_risk": score >= THRESHOLD,
        "top_factors": top_factors,
        "model_version": assets["model_version"],
    }


def run_los_model(patient):
    """Predict length of stay using the feature order saved by 3_target_a.ipynb."""
    feature_order = los_meta["feature_order"]
    missing = [column for column in feature_order if column not in patient]
    if missing:
        raise ApiError(
            "The length-of-stay model is missing input features.",
            500,
            [f"Missing feature columns: {', '.join(missing)}",
             "Check that both notebooks use the same cleaned-data schema and that backend defaults cover every model feature."]
        )

    row = pd.DataFrame([{column: patient[column] for column in feature_order}])
    los_cat_cols = los_meta["categorical_columns"]
    if los_cat_cols:
        row[los_cat_cols] = los_encoder.transform(
            row[los_cat_cols].fillna("Missing").astype(str)
        )

    prediction = float(los_model.predict(row[feature_order])[0])
    low, high = los_meta.get("clip_range", [1, 14])
    prediction = float(np.clip(prediction, low, high))

    # LightGBM per-row contributions explain how each feature moves the model output
    # away from its baseline. Keep this optional so prediction still works if the
    # saved estimator does not expose LightGBM's pred_contrib interface.
    top_factors = []
    explanation_available = False
    try:
        contributions = np.asarray(los_model.predict(row[feature_order], pred_contrib=True))[0][:-1]
        order = np.argsort(-np.abs(contributions))[:6]
        top_factors = [{
            "feature": feature_order[i],
            "value": str(patient.get(feature_order[i], "Unknown")),
            "direction": "increases" if contributions[i] > 0 else "decreases",
            "impact": round(float(abs(contributions[i])), 3),
            "signed_impact": round(float(contributions[i]), 6),
        } for i in order]
        explanation_available = True
    except (TypeError, ValueError, AttributeError, IndexError):
        pass

    return {
        "predicted_days": round(prediction, 1),
        "predicted_days_rounded": int(np.clip(np.rint(prediction), low, high)),
        "model": "Tuned LightGBM Regressor",
        "target": los_meta.get("target", "time_in_hospital"),
        "top_factors": top_factors,
        "explanation_available": explanation_available,
    }


class ApiError(Exception):
    def __init__(self, message, status=400, details=None):
        self.message, self.status, self.details = message, status, details


@app.exception_handler(ApiError)
async def api_error_handler(_, exc: ApiError):
    body = {"error": exc.message}
    if exc.details:
        body["details"] = exc.details
    return JSONResponse(body, status_code=exc.status)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_, exc):
    msg = {404: "Route not found", 405: "Method not allowed for this route"}.get(exc.status_code, str(exc.detail))
    return JSONResponse({"error": msg}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_handler(_, exc):
    return JSONResponse({"error": "Send a JSON object as the request body."}, status_code=400)


def checked_patient(inputs):
    patient, errors = build_patient(inputs)
    if errors:
        raise ApiError("Invalid input", 400, errors)
    return patient


# ---------- routes ----------
@app.get("/api")
def index():
    return {
        "name": "Hospital readmission API",
        "routes": ["GET /health", "GET /options", "GET /metrics", "POST /predict (readmission + length of stay)",
                   "GET /predictions", "GET /predictions/{id}", "PUT /predictions/{id}"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    return {
        "options": OPTIONS,
        "defaults": {k: v for k, v in DEFAULTS.items() if k in ALLOWED_INPUTS},
        "ranges": RANGES,
        "numeric_inputs": NUMERIC,
        "drug_columns": DRUGS,
    }


@app.get("/metrics")
def metrics():
    return {**assets["metrics"], "model_version": assets["model_version"]}


@app.post("/predict", status_code=201)
def predict(inputs: dict = Body(...)):
    patient = checked_patient(inputs)
    record = {
        "id": uuid.uuid4().hex[:8],
        "created_at": now(),
        "updated_at": now(),
        "inputs": inputs,
        "result": run_model(patient, inputs),
        "los_result": run_los_model(patient),
    }
    PREDICTIONS[record["id"]] = record
    return record


@app.get("/predictions")
def list_predictions():
    records = sorted(PREDICTIONS.values(), key=lambda r: r["created_at"], reverse=True)
    return {"count": len(records), "predictions": records}


@app.get("/predictions/{pid}")
def get_prediction(pid: str):
    if pid not in PREDICTIONS:
        raise ApiError("Prediction not found", 404)
    return PREDICTIONS[pid]


@app.put("/predictions/{pid}")
def update_prediction(pid: str, changes: dict = Body(...)):
    record = PREDICTIONS.get(pid)
    if not record:
        raise ApiError("Prediction not found", 404)
    merged = {**record["inputs"], **changes}
    patient = checked_patient(merged)
    record["inputs"] = merged
    record["result"] = run_model(patient, merged)
    record["los_result"] = run_los_model(patient)
    record["updated_at"] = now()
    return record


# The website itself. Mounted last so the API routes above win.
app.mount("/", StaticFiles(directory=BASE_DIR / "frontend", html=True), name="site")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)