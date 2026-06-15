"""
Smart Credit Checker v2.0 — FastAPI Backend
============================================
Run:
    pip install fastapi uvicorn joblib scikit-learn pandas numpy
    uvicorn api:app --reload --port 8000

Endpoints:
    POST /api/predict   — credit decision
    GET  /api/health    — model info
    GET  /api/metadata  — full model metadata
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
MODEL_PATH    = BASE_DIR / "credit_checker_output" / "credit_model_pipeline.pkl"
METADATA_PATH = BASE_DIR / "credit_checker_output" / "model_metadata.json"

# ─── App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Credit Checker API",
    description="GradientBoosting credit risk model — v2.0",
    version="2.0.0",
)

# Allow React dev server (localhost:3000) and any origin in dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load model once at startup ───────────────────────────────────
model    = None
metadata = None

@app.on_event("startup")
def load_model():
    global model, metadata
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}\n"
            "Run Smart_Credit_Checker_v2.py first to train and save the model."
        )
    model    = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    print(f"  [OK] Model loaded: {metadata['model_type']}  "
          f"ROC-AUC={metadata['roc_auc']:.4f}  "
          f"Threshold={metadata['threshold']:.4f}")


# ─── Request / Response Schemas ───────────────────────────────────
class LoanApplication(BaseModel):
    person_age:                  float = Field(..., ge=18, le=75,       description="Age (18–75)")
    person_income:               float = Field(..., ge=1000,            description="Annual income ($)")
    person_home_ownership:       str   = Field(...,                     description="RENT | OWN | MORTGAGE | OTHER")
    person_emp_length:           float = Field(..., ge=0, le=60,        description="Employment length (years)")
    loan_intent:                 str   = Field(...,                     description="PERSONAL | EDUCATION | MEDICAL | VENTURE | HOMEIMPROVEMENT | DEBTCONSOLIDATION")
    loan_grade:                  str   = Field(...,                     description="A–G")
    loan_amnt:                   float = Field(..., ge=100,             description="Loan amount ($)")
    loan_int_rate:               float = Field(..., ge=0.1, le=35,      description="Interest rate (%)")
    loan_percent_income:         float = Field(..., ge=0, le=1,         description="Loan amount / annual income")
    cb_person_default_on_file:   str   = Field(...,                     description="Y | N")
    cb_person_cred_hist_length:  int   = Field(..., ge=1, le=30,        description="Credit history length (years)")

    @field_validator("person_home_ownership")
    @classmethod
    def validate_ownership(cls, v):
        allowed = {"RENT", "OWN", "MORTGAGE", "OTHER"}
        if v.upper() not in allowed:
            raise ValueError(f"Must be one of {allowed}")
        return v.upper()

    @field_validator("loan_intent")
    @classmethod
    def validate_intent(cls, v):
        allowed = {"PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"}
        if v.upper() not in allowed:
            raise ValueError(f"Must be one of {allowed}")
        return v.upper()

    @field_validator("loan_grade")
    @classmethod
    def validate_grade(cls, v):
        if v.upper() not in list("ABCDEFG"):
            raise ValueError("Must be A–G")
        return v.upper()

    @field_validator("cb_person_default_on_file")
    @classmethod
    def validate_default(cls, v):
        if v.upper() not in {"Y", "N"}:
            raise ValueError("Must be Y or N")
        return v.upper()


class RiskDriver(BaseModel):
    factor:      str
    value:       float
    score_delta: float
    reason:      str

class CreditDecisionResponse(BaseModel):
    timestamp:    str
    decision:     str          # APPROVED | MANUAL_REVIEW | REJECTED
    credit_score: int          # 300–850
    grade:        str          # AAA | AA | A | BBB | BB | B | C
    grade_desc:   str
    probability:  float        # 0.0–1.0
    threshold:    float
    message:      str
    warnings:     list[str]
    explanations: list[RiskDriver]
    monthly_payment_est: float
    dti_ratio:    float


# ─── Feature Engineering (mirrors Smart_Credit_Checker_v2.py) ─────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dti_ratio"]           = df["loan_amnt"] / (df["person_income"] + 1)
    df["income_per_emp_year"] = df["person_income"] / (df["person_emp_length"] + 1)

    r = df["loan_int_rate"] / 100 / 12
    df["monthly_payment_est"] = np.where(
        r > 0,
        df["loan_amnt"] * r / (1 - (1 + r) ** -36),
        df["loan_amnt"] / 36,
    )
    df["payment_to_income"] = (df["monthly_payment_est"] * 12) / (df["person_income"] + 1)

    grade_map = {"A":1,"B":2,"C":3,"D":4,"E":5,"F":6,"G":7}
    df["loan_grade_risk"] = df["loan_grade"].map(grade_map).fillna(4).astype(float)
    df["high_risk_flag"]  = int(
        float(df["loan_grade_risk"].iloc[0]) >= 5 and
        float(df["loan_percent_income"].iloc[0]) > 0.4 and
        df["cb_person_default_on_file"].iloc[0] == "Y"
    )
    return df


# ─── Scorecard + Grade ────────────────────────────────────────────
def probability_to_score(probability: float) -> int:
    factor = 20 / np.log(2)
    offset = 600 - factor * np.log(1 / 9)
    odds   = (1 - probability) / (probability + 1e-9)
    score  = offset + factor * np.log(odds)
    return int(np.clip(score, 300, 850))

def score_to_grade(score: int) -> tuple[str, str]:
    if   score >= 750: return "AAA", "Excellent — Very low risk, premium terms eligible"
    elif score >= 700: return "AA",  "Very Good — Low risk, standard terms"
    elif score >= 650: return "A",   "Good — Moderate-low risk"
    elif score >= 600: return "BBB", "Fair — Moderate risk, extra review recommended"
    elif score >= 550: return "BB",  "Below Average — High risk, collateral may be needed"
    elif score >= 500: return "B",   "Poor — Very high risk, likely rejection"
    else:              return "C",   "Very Poor — Extreme risk, auto-reject"


# ─── Rule Engine ──────────────────────────────────────────────────
def run_rule_engine(data: dict) -> tuple[bool, str | list]:
    dti = data["loan_amnt"] / (data["person_income"] + 1)
    if data["person_income"] < 12_000:
        return False, "KO_RULE: Annual income below minimum ($12,000)."
    if dti > 0.85:
        return False, f"KO_RULE: DTI {dti*100:.1f}% exceeds maximum (85%)."

    warnings = []
    if data["cb_person_default_on_file"] == "Y":
        warnings.append("Prior default on file — extra scrutiny required")
    if data["loan_grade"] in ["F", "G"]:
        warnings.append("Loan grade F/G — very high risk tier")
    if data["person_emp_length"] < 1:
        warnings.append("Employment < 1 year — income stability uncertain")
    if data["loan_percent_income"] > 0.5:
        warnings.append(f"Loan is {data['loan_percent_income']*100:.0f}% of annual income")
    return True, warnings


# ─── SHAP-like Explanations ───────────────────────────────────────
def explain_decision(applicant_df: pd.DataFrame, feature_importances: dict) -> list[dict]:
    risk_factors = {
        "loan_int_rate":             ("Interest Rate",          "high", 8.0,   14.0),
        "loan_percent_income":       ("Loan % of Income",       "high", 0.1,   0.4),
        "loan_grade_risk":           ("Loan Grade Risk",         "high", 1,     4),
        "dti_ratio":                 ("Debt-to-Income Ratio",   "high", 0.05,  0.3),
        "person_income":             ("Annual Income",           "low",  30000, 80000),
        "cb_person_cred_hist_length":("Credit History Length",  "low",  3,     8),
        "person_emp_length":         ("Employment Length",       "low",  2,     10),
    }
    explanations = []
    for col, (label, direction, lo, hi) in risk_factors.items():
        if col not in applicant_df.columns:
            continue
        val  = float(applicant_df[col].iloc[0])
        imp  = feature_importances.get(col, 0.01)
        span = hi - lo + 1e-9
        if direction == "high" and val > hi:
            impact = min(((val - hi) / span) * imp * 100, 25)
            explanations.append({"factor": label, "value": val,
                                  "score_delta": round(-impact, 1),
                                  "reason": f"{label} ({val:.2f}) exceeds typical range (>{hi:.2f})"})
        elif direction == "low" and val < lo:
            impact = min(((lo - val) / span) * imp * 100, 25)
            explanations.append({"factor": label, "value": val,
                                  "score_delta": round(-impact, 1),
                                  "reason": f"{label} ({val:.2f}) is below typical range (<{lo:.2f})"})
    explanations.sort(key=lambda x: x["score_delta"])
    return explanations[:5]


# ─── POST /api/predict ────────────────────────────────────────────
@app.post("/api/predict", response_model=CreditDecisionResponse)
def predict(application: LoanApplication):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    data = application.model_dump()

    # Rule engine
    passed, rule_out = run_rule_engine(data)
    if not passed:
        raise HTTPException(status_code=422, detail=rule_out)

    # Build DataFrame + engineer features
    applicant_df = pd.DataFrame([data])
    applicant_df = engineer_features(applicant_df)

    # Predict
    probability  = float(model.predict_proba(applicant_df)[0][1])
    threshold    = metadata["threshold"]
    credit_score = probability_to_score(probability)
    grade, grade_desc = score_to_grade(credit_score)

    # Decision
    if probability > threshold:
        decision = "REJECTED"
        message  = f"Application rejected — risk {probability*100:.1f}% exceeds threshold {threshold*100:.1f}%."
    elif probability > threshold * 0.6:
        decision = "MANUAL_REVIEW"
        message  = "Borderline profile — manual review required. Additional docs may be requested."
    else:
        decision = "APPROVED"
        message  = "Risk profile within acceptable limits. Application approved."

    explanations = explain_decision(applicant_df, metadata["top_features"])

    return CreditDecisionResponse(
        timestamp    = datetime.now().isoformat(),
        decision     = decision,
        credit_score = credit_score,
        grade        = grade,
        grade_desc   = grade_desc,
        probability  = round(probability, 4),
        threshold    = threshold,
        message      = message,
        warnings     = rule_out if isinstance(rule_out, list) else [],
        explanations = explanations,
        monthly_payment_est = float(applicant_df["monthly_payment_est"].iloc[0]),
        dti_ratio    = float(applicant_df["dti_ratio"].iloc[0]),
    )


# ─── GET /api/health ──────────────────────────────────────────────
@app.get("/api/health")
def health():
    if metadata is None:
        return {"status": "error", "detail": "Model not loaded"}
    return {
        "status":     "ok",
        "model_type": metadata["model_type"],
        "roc_auc":    metadata["roc_auc"],
        "f1_score":   metadata["f1_score"],
        "threshold":  metadata["threshold"],
        "trained_at": metadata["trained_at"],
    }


# ─── GET /api/metadata ────────────────────────────────────────────
@app.get("/api/metadata")
def get_metadata():
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return metadata
