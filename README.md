# Smart Credit Checker v3.0

A hybrid credit risk assessment system combining a rule-based expert engine with a GradientBoosting ML model. Built as a Knowledge-Based Systems course project.

## Overview

Loan applications pass through a two-layer decision pipeline:

1. **Rule Engine** — 9 hard knock-out rules that auto-reject before ML is involved (e.g. negative income, impossible age, prior default combinations). Tier 2 adds loan-type conditional income floors; Tier 3 generates soft warnings for human review.
2. **ML Model** — GradientBoosting classifier trained on 31,000+ records. Outputs a risk probability → credit score (300–850) → final decision.

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.9305 |
| F1 Score | 0.7257 |
| Decision threshold | 0.1614 (cost-sensitive: FN penalty 5× FP) |
| Training set | 20,421 samples |

**Decision classes:** `APPROVED` / `MANUAL_REVIEW` / `REJECTED`

## Tech Stack

- **Backend:** Python, FastAPI, scikit-learn, SHAP, pandas, joblib
- **Frontend:** React 19, Vite

## Project Structure

```
KBS_Project/
├── backend/
│   ├── api.py                    ← FastAPI server (POST /api/predict)
│   ├── smart_credit_checker.py   ← ML training pipeline
│   └── credit_checker_output/    ← Trained model artifacts (generated)
├── frontend/
│   └── src/
│       └── App.jsx               ← React UI (form + results + dashboard)
└── package.json                  ← Root dev script (concurrently)
```

## Setup

### 1. Install Python dependencies

```bash
pip install fastapi uvicorn joblib scikit-learn pandas numpy shap matplotlib
```

### 2. Get the dataset

Download `credit_risk_dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) and place it in `backend/`.

### 3. Train the model

```bash
cd backend && python smart_credit_checker.py
```

This generates `backend/credit_checker_output/credit_model_pipeline.pkl` and `model_metadata.json`.

### 4. Install frontend dependencies

```bash
npm run install:frontend
```

### 5. Start the app

```bash
npm run dev
```

Starts both the backend (http://localhost:8000) and frontend (http://localhost:5173) in parallel.

## API

`POST /api/predict` — accepts an 11-field `LoanApplication` and returns:

```json
{
  "decision": "APPROVED | MANUAL_REVIEW | REJECTED",
  "credit_score": 300-850,
  "risk_probability": 0.0-1.0,
  "rule_violations": [],
  "warnings": [],
  "shap_explanation": {}
}
```

Additional endpoints: `GET /api/health`, `GET /api/metadata`

## Top Risk Factors (SHAP)

| Feature | Importance |
|---------|------------|
| DTI Ratio (debt-to-income) | 1.053 |
| Person Income | 0.482 |
| Loan Grade | 0.377 |
| Payment-to-Income Ratio | 0.283 |
| Home Ownership (RENT) | 0.276 |
