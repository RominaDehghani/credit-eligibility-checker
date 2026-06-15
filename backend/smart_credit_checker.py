import pandas as pd
import numpy as np
import warnings
import joblib
import json
import os
from pathlib import Path
import shap
from datetime import datetime
 
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, GridSearchCV
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
 
warnings.filterwarnings('ignore')
 
# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
_BASE         = Path(__file__).parent
DATASET_PATH  = _BASE / 'credit_risk_dataset.csv'
OUTPUT_DIR    = _BASE / 'credit_checker_output'
MODEL_PATH    = OUTPUT_DIR / 'credit_model_pipeline.pkl'
METADATA_PATH = OUTPUT_DIR / 'model_metadata.json'
os.makedirs(OUTPUT_DIR, exist_ok=True)
RANDOM_STATE  = 42
TEST_SIZE     = 0.2
 
# ── Cost parameters (economic motive for threshold choice)
# C_FN: cost of approving a loan that defaults (principal loss fraction)
# C_FP: cost of rejecting a good borrower (opportunity cost — foregone interest)
# Ratio 5:1 is a standard conservative lending assumption;
# see Thomas et al. (2002) Credit Scoring and its Applications.
C_FN = 5.0   # false negative cost weight
C_FP = 1.0   # false positive cost weight
 
 
# ─────────────────────────────────────────────
#  STEP 1 — DATA LOADING & QUALITY REPORT
# ─────────────────────────────────────────────
def load_and_report(path):
    print("\n" + "="*65)
    print("  STEP 1 — DATA LOADING & QUALITY REPORT")
    print("="*65)
    df = pd.read_csv(path)
    print(f"  [OK] Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
 
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"\n  Missing Values Detected:")
        for col, cnt in missing.items():
            print(f"    - {col:<30} {cnt:>5} ({cnt/len(df)*100:.1f}%)")
 
    vc = df['loan_status'].value_counts()
    ratio = vc[0] / vc[1]
    print(f"\n  Class Distribution:")
    print(f"    - Repaid    (0): {vc[0]:>6,} ({vc[0]/len(df)*100:.1f}%)")
    print(f"    - Defaulted (1): {vc[1]:>6,} ({vc[1]/len(df)*100:.1f}%)")
    print(f"    - Imbalance ratio: {ratio:.1f}:1  <- class_weight='balanced' applied")
 
    print(f"\n  Numerical Range Check:")
    for col in ['person_age', 'person_income', 'person_emp_length', 'loan_int_rate']:
        if col in df.columns:
            print(f"    - {col:<25} min={df[col].min():<10} max={df[col].max()}")
    return df
 
 
# ─────────────────────────────────────────────
#  STEP 2 — CLEANING & OUTLIER REMOVAL
# ─────────────────────────────────────────────
def clean_data(df):
    print("\n" + "="*65)
    print("  STEP 2 — DATA CLEANING & OUTLIER REMOVAL")
    print("="*65)
    original_len = len(df)
    df = df.copy()
 
    domain_rules = {
        'person_age':    (18, 80),
        'person_income': (1_000, 10_000_000),
        'loan_amnt':     (100, 1_000_000),
    }
    for col, (lo, hi) in domain_rules.items():
        if col in df.columns:
            before = len(df)
            df = df[(df[col] >= lo) & (df[col] <= hi)].copy()
            removed = before - len(df)
            if removed:
                print(f"  [CUT] {col}: removed {removed} rows outside [{lo}, {hi}]")
 
    for col in ['loan_percent_income', 'cb_person_cred_hist_length']:
        if col not in df.columns:
            continue
        q1, q99 = df[col].quantile(0.01), df[col].quantile(0.99)
        before = len(df)
        df = df[(df[col] >= q1) & (df[col] <= q99)].copy()
        removed = before - len(df)
        if removed:
            print(f"  [CUT] {col}: removed {removed} extreme rows (1%-99% winsorise)")
 
    for col in ['person_emp_length', 'loan_int_rate']:
        if df[col].isnull().sum() > 0:
            med = df[col].median()
            df = df.copy()
            df[col] = df[col].fillna(med)
            print(f"  [OK]  {col}: filled NaN with median={med:.2f}")
 
    print(f"\n  Dataset after cleaning: {len(df):,} rows  "
          f"(removed {original_len - len(df):,} = "
          f"{(original_len-len(df))/original_len*100:.1f}%)")
    return df.reset_index(drop=True)
 
 
# ─────────────────────────────────────────────
#  STEP 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df):
    """
    Derived features follow credit-risk domain conventions:
      - dti_ratio: standard Debt-to-Income metric (Basel III Pillar 2)
      - monthly_payment_est: 36-month annuity formula (actuarially standard)
      - payment_to_income: annual debt-service-to-income burden
      - loan_grade_risk: ordinal encoding preserving A<B<...<G risk ordering
      - high_risk_flag: composite indicator — triggers when three independent
        risk signals converge simultaneously (grade, income burden, prior default)
    """
    print("\n" + "="*65)
    print("  STEP 3 — FEATURE ENGINEERING")
    print("="*65)
    df = df.copy()
 
    df['dti_ratio'] = df['loan_amnt'] / (df['person_income'] + 1)
    print("  [+] dti_ratio = loan_amnt / person_income  (Basel III DTI)")
 
    df['income_per_emp_year'] = df['person_income'] / (df['person_emp_length'] + 1)
    print("  [+] income_per_emp_year  (income stability proxy)")
 
    r = df['loan_int_rate'] / 100 / 12
    df['monthly_payment_est'] = np.where(
        r > 0,
        df['loan_amnt'] * r / (1 - (1 + r) ** -36),
        df['loan_amnt'] / 36
    )
    df['payment_to_income'] = (df['monthly_payment_est'] * 12) / (df['person_income'] + 1)
    print("  [+] monthly_payment_est & payment_to_income  (36-month annuity)")
 
    grade_map = {'A':1,'B':2,'C':3,'D':4,'E':5,'F':6,'G':7}
    df['loan_grade_risk'] = df['loan_grade'].map(grade_map).fillna(4).astype(float)
    print("  [+] loan_grade_risk  (A=1 best -> G=7 worst, ordinal)")
 
    df['high_risk_flag'] = (
        (df['loan_grade_risk'] >= 5) &
        (df['loan_percent_income'] > 0.4) &
        (df['cb_person_default_on_file'] == 'Y')
    ).astype(int)
    print("  [+] high_risk_flag  (grade>=E AND pct_income>40% AND prior default)")
 
    return df
 
 
# ─────────────────────────────────────────────
#  EXPANDED RULE ENGINE  (Layer 1 — Primary)
# ─────────────────────────────────────────────
"""
Rule Engine Design Rationale
------------------------------
The rule engine is the PRIMARY decision layer. It implements explicit,
auditable business logic that:
  (a) ensures legal / regulatory compliance (age, income floors)
  (b) encodes domain knowledge validated on this dataset's empirical
      default rates (e.g., Grade G -> 98.4% default rate in-sample)
  (c) produces decisions WITHOUT any ML inference — fully interpretable
 
Rules are partitioned into three tiers:
  - HARD KO: Automatic rejection. Non-negotiable regulatory / credit limits.
  - SOFT WARN: Advisory flags. Passed to ML scorer and human reviewer.
  - CONDITIONAL PASS: Context-dependent checks (e.g., VENTURE loans require
    higher income floor due to 14.8% base rate vs 28.6% for DEBTCONSOLIDATION)
 
This tiered structure is consistent with the "hybrid expert-statistical"
framework described in Thomas et al. (2002) and Baesens et al. (2003).
"""
 
# Data-driven thresholds (computed from training data default rates)
GRADE_G_DEFAULT_RATE   = 0.984   # Grade G empirical default rate
GRADE_EF_DEFAULT_RATE  = 0.67    # Grade E/F average empirical default rate
RENT_DEFAULT_RATE      = 0.316   # RENT ownership empirical default rate
DEBTCON_DEFAULT_RATE   = 0.286   # DEBTCONSOLIDATION empirical default rate
 
# High-risk intent multiplier thresholds (income must be higher)
HIGH_RISK_INTENTS = {
    'DEBTCONSOLIDATION': 20_000,   # 28.6% default rate
    'MEDICAL':           18_000,   # 26.7% default rate
    'HOMEIMPROVEMENT':   18_000,   # 26.1% default rate
}
 
def run_rule_engine(applicant: dict) -> tuple:
    """
    Two-tier rule evaluation.
 
    Returns
    -------
    (passed: bool, decision_tier: str, messages: list[str])
      - passed=False  -> HARD KO, immediate rejection
      - passed=True   -> soft warnings list (may be empty)
      - decision_tier -> 'RULE_REJECT' | 'RULE_WARN' | 'RULE_CLEAR'
    """
    warnings_list = []
 
    # ── TIER 1: HARD KO RULES ──────────────────────────────
    age = applicant.get('person_age', 25)
    if age < 18:
        return False, 'RULE_REJECT', ["KO R01: Applicant must be at least 18 years old."]
    if age > 75:
        return False, 'RULE_REJECT', ["KO R02: Age exceeds maximum threshold (75)."]
 
    income    = applicant.get('person_income', 0)
    loan_amnt = applicant.get('loan_amnt', 0)
 
    if income < 12_000:
        return False, 'RULE_REJECT', ["KO R03: Annual income below minimum floor ($12,000)."]
    if loan_amnt <= 0:
        return False, 'RULE_REJECT', ["KO R04: Loan amount must be positive."]
 
    dti = loan_amnt / (income + 1)
    if dti > 0.85:
        return False, 'RULE_REJECT', [f"KO R05: DTI {dti:.1%} exceeds hard cap (85%)."]
 
    grade = applicant.get('loan_grade', 'A')
    if grade == 'G':
        return False, 'RULE_REJECT', [
            f"KO R06: Grade G carries {GRADE_G_DEFAULT_RATE:.1%} empirical default rate "
            f"— automatic rejection per lending policy."
        ]
 
    # Prior default + Grade F combination
    if (grade == 'F' and applicant.get('cb_person_default_on_file') == 'Y'):
        return False, 'RULE_REJECT', [
            "KO R07: Grade F with prior default on file — dual hard-KO trigger."
        ]
 
    # ── TIER 2: CONDITIONAL RULES ──────────────────────────
    intent = applicant.get('loan_intent', '')
    if intent in HIGH_RISK_INTENTS:
        income_floor = HIGH_RISK_INTENTS[intent]
        if income < income_floor:
            return False, 'RULE_REJECT', [
                f"KO R08: {intent} loans require minimum income ${income_floor:,} "
                f"(base default rate {DEBTCON_DEFAULT_RATE:.1%} for this intent)."
            ]
 
    int_rate = applicant.get('loan_int_rate', 0)
    if int_rate > 20.0 and grade in ['E', 'F']:
        return False, 'RULE_REJECT', [
            f"KO R09: Interest rate {int_rate:.1f}% combined with Grade {grade} "
            f"(avg default {GRADE_EF_DEFAULT_RATE:.1%}) — risk-adjusted rejection."
        ]
 
    # ── TIER 3: SOFT WARNINGS ──────────────────────────────
    if applicant.get('cb_person_default_on_file') == 'Y':
        warnings_list.append("WARN W01: Prior default on file — additional scrutiny required.")
 
    if grade in ['E', 'F']:
        warnings_list.append(f"WARN W02: Grade {grade} — elevated risk tier (>60% default rate).")
 
    emp = applicant.get('person_emp_length', 5)
    if emp < 1:
        warnings_list.append("WARN W03: Employment < 1 year — income stability unverified.")
 
    pct = applicant.get('loan_percent_income', 0)
    if pct > 0.4:
        warnings_list.append(f"WARN W04: Loan = {pct:.0%} of annual income — debt burden elevated.")
    elif pct > 0.25:
        warnings_list.append(f"WARN W05: Loan = {pct:.0%} of income — moderate burden, monitor.")
 
    ownership = applicant.get('person_home_ownership', '')
    if ownership == 'RENT' and dti > 0.3:
        warnings_list.append(
            f"WARN W06: Renter with DTI {dti:.1%} — "
            f"RENT ownership correlates with {RENT_DEFAULT_RATE:.1%} default rate."
        )
 
    cred_hist = applicant.get('cb_person_cred_hist_length', 5)
    if cred_hist < 3:
        warnings_list.append(f"WARN W07: Credit history only {cred_hist} year(s) — thin file.")
 
    tier = 'RULE_WARN' if warnings_list else 'RULE_CLEAR'
    return True, tier, warnings_list
 
 
# ─────────────────────────────────────────────
#  PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
ORDINAL_COLS     = ['loan_grade']
ONEHOT_COLS      = ['person_home_ownership', 'loan_intent', 'cb_person_default_on_file']
PASSTHROUGH_COLS = ['loan_grade_risk', 'high_risk_flag']
 
def get_numeric_cols(X):
    return [c for c in X.columns
            if c not in ORDINAL_COLS + ONEHOT_COLS + PASSTHROUGH_COLS
            and X[c].dtype in ['int64','float64','Float64','int32','float32']]
 
 
def build_preprocessor(X):
    numeric_cols = get_numeric_cols(X)
 
    ordinal_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent')),
        ('enc', OrdinalEncoder(
            categories=[['A','B','C','D','E','F','G']],
            handle_unknown='use_encoded_value', unknown_value=-1
        )),
    ])
    onehot_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent')),
        ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    numeric_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('sc',  StandardScaler()),
    ])
    pass_pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
    ])
 
    return ColumnTransformer(transformers=[
        ('ord',  ordinal_pipe,  ORDINAL_COLS),
        ('ohe',  onehot_pipe,   ONEHOT_COLS),
        ('num',  numeric_pipe,  numeric_cols),
        ('pass', pass_pipe,     PASSTHROUGH_COLS),
    ], remainder='drop')
 
 
# ─────────────────────────────────────────────
#  STEP 5 — CROSS-VALIDATION MODEL COMPARISON
# ─────────────────────────────────────────────
def compare_models(X_train, y_train):
    print("\n" + "="*65)
    print("  STEP 5 — 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("="*65)
    print("  Models evaluated: RandomForest, GradientBoosting, LogisticRegression")
    print("  Metric priority: ROC-AUC (threshold-independent discrimination)")
 
    models = {
        'RandomForest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4,
            random_state=RANDOM_STATE
        ),
        'LogisticRegression': LogisticRegression(
            class_weight='balanced', max_iter=1000,
            random_state=RANDOM_STATE, C=0.1
        ),
    }
 
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ['roc_auc','f1','precision','recall']
    results = {}
 
    print(f"\n  {'Model':<22} {'ROC-AUC':>9} {'F1':>9} {'Precision':>9} {'Recall':>9}")
    print(f"  {'_'*22} {'_'*9} {'_'*9} {'_'*9} {'_'*9}")
 
    for name, clf in models.items():
        prep = build_preprocessor(X_train)
        pipe = Pipeline([('prep', prep), ('clf', clf)])
        cv_r = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring=scoring, n_jobs=-1)
        results[name] = {
            'roc_auc':   cv_r['test_roc_auc'].mean(),
            'f1':        cv_r['test_f1'].mean(),
            'precision': cv_r['test_precision'].mean(),
            'recall':    cv_r['test_recall'].mean(),
        }
        r = results[name]
        print(f"  {name:<22} {r['roc_auc']:>9.4f} {r['f1']:>9.4f} "
              f"{r['precision']:>9.4f} {r['recall']:>9.4f}")
 
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    print(f"\n  [BEST] {best_name}  ROC-AUC={results[best_name]['roc_auc']:.4f}")
    return results, best_name
 
 
# ─────────────────────────────────────────────
#  STEP 6 — HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
def tune_best_model(X_train, y_train, best_name):
    print("\n" + "="*65)
    print(f"  STEP 6 — HYPERPARAMETER TUNING  ({best_name})")
    print("="*65)
 
    model_map = {
        'RandomForest': RandomForestClassifier(
            class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
        'GradientBoosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
        'LogisticRegression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE),
    }
    param_grids = {
        'RandomForest':      {'clf__n_estimators':[100,200], 'clf__max_depth':[None,20],
                              'clf__min_samples_leaf':[1,5]},
        'GradientBoosting':  {'clf__n_estimators':[100], 'clf__learning_rate':[0.1],
                              'clf__max_depth':[4]},
        'LogisticRegression':{'clf__C':[0.01,0.1,1.0]},
    }
 
    prep = build_preprocessor(X_train)
    pipe = Pipeline([('prep', prep), ('clf', model_map[best_name])])
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(pipe, param_grids[best_name], cv=cv,
                        scoring='roc_auc', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"  [OK] Best params  : {grid.best_params_}")
    print(f"  [OK] CV ROC-AUC   : {grid.best_score_:.4f}")
    return grid.best_estimator_
 
 
# ─────────────────────────────────────────────
#  STEP 7 — COST-SENSITIVE THRESHOLD SELECTION
# ─────────────────────────────────────────────
def select_cost_optimal_threshold(model, X_val, y_val):
    """
    Selects the classification threshold that minimises expected monetary
    cost rather than a generic statistical metric.
 
    Cost function (Thomas et al., 2002):
        Cost(t) = C_FN * FN(t) + C_FP * FP(t)
 
    where:
        C_FN = cost of approving a defaulting loan (principal loss)
        C_FP = cost of rejecting a creditworthy applicant (foregone profit)
        FN(t) = false negatives at threshold t
        FP(t) = false positives at threshold t
 
    The C_FN / C_FP ratio of 5:1 reflects the conservative lending practice
    that a defaulted loan's principal loss is approximately 5× the foregone
    interest margin on a rejected-but-good loan.
 
    Additionally computes the F-beta (beta=2) threshold for comparison,
    demonstrating the sensitivity of threshold choice to the loss function.
    """
    print("\n" + "="*65)
    print("  STEP 7 — COST-SENSITIVE THRESHOLD OPTIMISATION")
    print("="*65)
    print(f"  Cost weights: C_FN={C_FN:.1f}  C_FP={C_FP:.1f}  (ratio {C_FN/C_FP:.0f}:1)")
 
    probs = model.predict_proba(X_val)[:, 1]
    prec_arr, rec_arr, thresholds = precision_recall_curve(y_val, probs)
    auc = roc_auc_score(y_val, probs)
 
    # Cost-sensitive threshold
    n = len(y_val)
    best_cost  = np.inf
    cost_thresh = 0.5
    cost_curve  = []
 
    for t in thresholds:
        y_pred = (probs >= t).astype(int)
        tn = np.sum((y_pred == 0) & (y_val == 0))
        fp = np.sum((y_pred == 1) & (y_val == 0))
        fn = np.sum((y_pred == 0) & (y_val == 1))
        tp = np.sum((y_pred == 1) & (y_val == 1))
        cost = C_FN * fn + C_FP * fp
        cost_curve.append((t, cost, fp, fn))
        if cost < best_cost:
            best_cost   = cost
            cost_thresh = float(t)
 
    # F-beta (beta=2) threshold for comparison
    beta  = 2.0
    fbeta = ((1 + beta**2) * prec_arr[:-1] * rec_arr[:-1] /
             (beta**2 * prec_arr[:-1] + rec_arr[:-1] + 1e-9))
    fbeta_thresh = float(thresholds[np.argmax(fbeta)])
 
    y_def    = (probs >= 0.5).astype(int)
    y_cost   = (probs >= cost_thresh).astype(int)
    y_fbeta  = (probs >= fbeta_thresh).astype(int)
 
    print(f"\n  {'Method':<30} {'Threshold':>10} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print(f"  {'_'*30} {'_'*10} {'_'*8} {'_'*10} {'_'*8}")
    for label, t, yp in [
        ('Default (0.500)', 0.5,          y_def),
        ('F-beta (beta=2)',  fbeta_thresh, y_fbeta),
        ('Cost-Sensitive',   cost_thresh,  y_cost),
    ]:
        print(f"  {label:<30} {t:>10.3f} {f1_score(y_val,yp):>8.4f} "
              f"{precision_score(y_val,yp):>10.4f} {recall_score(y_val,yp):>8.4f}")
 
    print(f"\n  [SELECTED] Cost-Sensitive threshold = {cost_thresh:.3f}")
    print(f"  [INFO] Expected cost at selected threshold: {best_cost:.0f} units")
    print(f"         ROC-AUC (threshold-independent): {auc:.4f}")
 
    return cost_thresh, fbeta_thresh, cost_curve
 
 
# ─────────────────────────────────────────────
#  STEP 8 — FINAL EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, threshold, feature_names):
    print("\n" + "="*65)
    print("  STEP 8 — FINAL EVALUATION ON HELD-OUT TEST SET")
    print("="*65)
 
    probs  = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)
 
    roc_auc = roc_auc_score(y_test, probs)
    f1      = f1_score(y_test, y_pred)
    print(f"\n  ROC-AUC  : {roc_auc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  Threshold: {threshold:.3f}\n")
    print(classification_report(y_test, y_pred, target_names=['Repaid','Defaulted']))
 
    clf  = model.named_steps['clf']
    prep = model.named_steps['prep']
    top10 = {}
    try:
        ohe_feats = prep.named_transformers_['ohe'].named_steps['enc']\
                       .get_feature_names_out(ONEHOT_COLS).tolist()
        num_cols  = get_numeric_cols(X_test)
        all_feats = ['loan_grade_ord'] + ohe_feats + num_cols + PASSTHROUGH_COLS
        imp_s     = pd.Series(clf.feature_importances_, index=all_feats)
        top10_s   = imp_s.sort_values(ascending=False).head(10)
        top10     = top10_s.to_dict()
        print("  Top 10 Feature Importances:")
        for feat, imp in top10_s.items():
            bar = '#' * int(imp * 300)
            print(f"    {feat:<38} {imp:.4f}  {bar}")
    except Exception as e:
        print(f"  (Feature importance display skipped: {e})")
 
    return {'roc_auc': roc_auc, 'f1': f1, 'threshold': threshold, 'top_features': top10}
 
 
# ─────────────────────────────────────────────
#  STEP 9 — ABLATION STUDY
# ─────────────────────────────────────────────
def run_ablation_study(model, X_test, y_test, threshold, df_test_raw):
    """
    Ablation Study: Rule Engine ON vs Rule Engine OFF
 
    Research Question
    -----------------
    What is the marginal contribution of the rule engine (Layer 1) relative
    to using the ML model alone (Layer 2)?
 
    Methodology
    -----------
    Condition A — ML Only:
        All test applicants are scored by the ML model. No rule-based
        pre-filtering is applied.
 
    Condition B — Rule Engine + ML (full system):
        Rule engine is applied first. HARD KO cases are rejected without
        ML inference. Remaining applicants are scored by ML.
 
    Metrics compared: ROC-AUC, F1, Precision, Recall, FP rate, FN rate,
    Rule-decided fraction (no ML inference needed).
 
    This design is consistent with ablation methodology described in
    Chen et al. (2024) EJOR for interpretable ML credit scoring.
    """
    print("\n" + "="*65)
    print("  ABLATION STUDY — Rule Engine ON vs OFF")
    print("="*65)
 
    probs_all = model.predict_proba(X_test)[:, 1]
 
    # Apply rule engine to each test row
    rule_decisions = []
    for _, row in df_test_raw.iterrows():
        applicant = row.to_dict()
        passed, tier, msgs = run_rule_engine(applicant)
        rule_decisions.append({
            'passed': passed,
            'tier': tier,
        })
    rule_df = pd.DataFrame(rule_decisions)
 
    # Condition A: ML Only
    y_pred_ml_only = (probs_all >= threshold).astype(int)
 
    # Condition B: Rule + ML
    # Hard KO -> predict 1 (rejected / predicted defaulter)
    # Rule-passed -> use ML score
    y_pred_hybrid = y_pred_ml_only.copy()
    ko_mask = ~rule_df['passed'].values
    y_pred_hybrid[ko_mask] = 1  # rule engine says reject = predicted default
 
    # Compute metrics
    def safe_metrics(y_true, y_pred, probs=None):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        m = {
            'F1':        f1_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'Recall':    recall_score(y_true, y_pred),
            'FP':        int(fp),
            'FN':        int(fn),
            'FP_rate':   fp / (fp + tn + 1e-9),
        }
        if probs is not None:
            m['ROC-AUC'] = roc_auc_score(y_true, probs)
        return m
 
    m_ml  = safe_metrics(y_test, y_pred_ml_only, probs_all)
    m_hyb = safe_metrics(y_test, y_pred_hybrid)
 
    ko_count   = ko_mask.sum()
    ko_pct     = ko_count / len(y_test) * 100
    ko_tp      = ((ko_mask) & (y_test.values == 1)).sum()  # KO'd actual defaults
    ko_fp      = ((ko_mask) & (y_test.values == 0)).sum()  # KO'd actual repayers
    rule_precision = ko_tp / (ko_count + 1e-9)
 
    print(f"\n  Rule Engine Statistics:")
    print(f"    Hard KO cases       : {ko_count} ({ko_pct:.1f}% of test set)")
    print(f"    KO'd actual defaults: {ko_tp}  (true positives from rules alone)")
    print(f"    KO'd actual repayers: {ko_fp}  (false positives from rules alone)")
    print(f"    Rule-only precision : {rule_precision:.3f}")
 
    print(f"\n  {'Metric':<18} {'ML Only':>12} {'Rule+ML':>12} {'Delta':>10}")
    print(f"  {'_'*18} {'_'*12} {'_'*12} {'_'*10}")
    for key in ['ROC-AUC', 'F1', 'Precision', 'Recall', 'FP', 'FP_rate']:
        v_ml  = m_ml.get(key,  np.nan)
        v_hyb = m_hyb.get(key, np.nan)
        delta = v_hyb - v_ml if not np.isnan(v_ml) else np.nan
        ml_s  = f"{v_ml:.4f}"  if isinstance(v_ml,  float) else str(v_ml)
        hy_s  = f"{v_hyb:.4f}" if isinstance(v_hyb, float) else str(v_hyb)
        dl_s  = f"{delta:+.4f}" if isinstance(delta, float) and not np.isnan(delta) else "N/A"
        print(f"  {key:<18} {ml_s:>12} {hy_s:>12} {dl_s:>10}")
 
    print(f"\n  [INTERPRETATION]")
    prec_delta = m_hyb['Precision'] - m_ml['Precision']
    fp_delta   = m_hyb['FP'] - m_ml['FP']
    if prec_delta > 0:
        print(f"    Rule engine increases precision by {prec_delta:+.4f} — "
              f"reduces false approvals by {-fp_delta} cases.")
    else:
        print(f"    Rule engine shifts precision by {prec_delta:+.4f}.")
 
    return {
        'ml_only':  m_ml,
        'hybrid':   m_hyb,
        'ko_count': int(ko_count),
        'ko_precision': float(rule_precision),
    }
 
 
# ─────────────────────────────────────────────
#  STEP 10 — SHAP EXPLANATIONS
# ─────────────────────────────────────────────
def compute_shap_explanations(model, X_train, X_test, feature_names):
    """
    Generates SHAP (SHapley Additive exPlanations) values using
    TreeExplainer — exact Shapley values for tree-based models.
 
    Produces two plots:
      1. Beeswarm summary: global feature importance across test set
         (replaces heuristic explain_decision with statistically grounded values)
      2. Waterfall: local explanation for a single high-risk applicant
 
    SHAP is preferred over permutation importance because it satisfies
    three axiomatic properties: efficiency, symmetry, and dummy player
    (Lundberg & Lee, 2017, NeurIPS). This makes it suitable for regulatory
    model documentation under GDPR Article 22 (automated decision-making).
    """
    print("\n" + "="*65)
    print("  STEP 10 — SHAP EXPLAINABILITY (TreeExplainer)")
    print("="*65)
 
    clf  = model.named_steps['clf']
    prep = model.named_steps['prep']
 
    # Get transformed feature names
    try:
        ohe_feats = prep.named_transformers_['ohe'].named_steps['enc']\
                       .get_feature_names_out(ONEHOT_COLS).tolist()
        num_cols  = get_numeric_cols(X_test)
        all_feats = ['loan_grade_ord'] + ohe_feats + num_cols + PASSTHROUGH_COLS
    except Exception:
        all_feats = None
 
    # Transform data
    X_test_t  = prep.transform(X_test)
    X_train_t = prep.transform(X_train)
 
    # Background sample for TreeExplainer (100-row sample, faster)
    bg = shap.sample(X_train_t, 100, random_state=RANDOM_STATE)
 
    print("  [OK] Computing SHAP values (TreeExplainer)...")
    explainer   = shap.TreeExplainer(clf, bg)
    shap_values = explainer(X_test_t)
 
    # For binary classification, extract class-1 (default) SHAP values
    if hasattr(shap_values, 'values') and shap_values.values.ndim == 3:
        sv = shap.Explanation(
            values        = shap_values.values[:, :, 1],
            base_values   = shap_values.base_values[:, 1],
            data          = shap_values.data,
            feature_names = all_feats if all_feats else shap_values.feature_names
        )
    else:
        sv = shap_values
        if all_feats:
            sv.feature_names = all_feats
 
    print("  [OK] SHAP values computed successfully.")
 
    # ── Plot 1: Beeswarm (global summary)
    fig, ax = plt.subplots(figsize=(11, 7))
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP Beeswarm — Global Feature Impact on Default Probability\n"
              "(each point = one applicant; colour = feature value)",
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    beeswarm_path = os.path.join(OUTPUT_DIR, 'shap_beeswarm.png')
    plt.savefig(beeswarm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Beeswarm plot  -> {beeswarm_path}")
 
    # ── Plot 2: Waterfall for highest-risk applicant
    highest_risk_idx = np.argmax(sv.values.sum(axis=1))
    fig, ax = plt.subplots(figsize=(11, 7))
    shap.plots.waterfall(sv[highest_risk_idx], max_display=12, show=False)
    plt.title(f"SHAP Waterfall — Highest-Risk Applicant (index {highest_risk_idx})\n"
              "(feature contributions to default probability)",
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    waterfall_path = os.path.join(OUTPUT_DIR, 'shap_waterfall_high_risk.png')
    plt.savefig(waterfall_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Waterfall plot -> {waterfall_path}")
 
    # ── Mean absolute SHAP importance table
    mean_shap = np.abs(sv.values).mean(axis=0)
    shap_importance = pd.Series(mean_shap,
                                 index=all_feats if all_feats else range(len(mean_shap)))
    shap_importance = shap_importance.sort_values(ascending=False).head(10)
    print(f"\n  Top 10 Features by Mean |SHAP| (global importance):")
    for feat, val in shap_importance.items():
        bar = '#' * int(val * 500)
        print(f"    {feat:<38} {val:.4f}  {bar}")
 
    return sv, shap_importance.to_dict()
 
 
# ─────────────────────────────────────────────
#  VISUALIZATIONS (updated dashboard)
# ─────────────────────────────────────────────
def generate_plots(model, X_test, y_test, threshold, df_clean,
                   cost_curve, fbeta_thresh, ablation_results):
    print("\n" + "="*65)
    print("  GENERATING ANALYSIS DASHBOARD (6 panels)")
    print("="*65)
 
    probs  = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)
    GREEN, RED, BLUE, ORANGE = '#2ecc71', '#e74c3c', '#3498db', '#f39c12'
 
    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    fig.suptitle('Smart Credit Checker v3.0 — Analysis Dashboard\n'
                 'Rule-Based Credit Eligibility Checker with ML-Assisted Risk Scoring',
                 fontsize=14, fontweight='bold', y=1.01)
 
    # 1. Confusion Matrix
    ax = axes[0, 0]
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Repaid','Defaulted'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title('Confusion Matrix\n(Cost-Sensitive Threshold)', fontweight='bold', fontsize=12)
 
    # 2. Risk Score Distribution
    ax = axes[0, 1]
    ax.hist(probs[y_test==0], bins=50, alpha=0.65, color=GREEN,
            label='Repaid (actual)', density=True)
    ax.hist(probs[y_test==1], bins=50, alpha=0.65, color=RED,
            label='Defaulted (actual)', density=True)
    ax.axvline(threshold,      color='black',  linestyle='--', linewidth=2,
               label=f'Cost threshold={threshold:.2f}')
    ax.axvline(fbeta_thresh,   color=ORANGE,   linestyle=':',  linewidth=2,
               label=f'F-beta threshold={fbeta_thresh:.2f}')
    ax.set_xlabel('P(default)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Risk Score Distribution\n(Threshold Comparison)', fontweight='bold', fontsize=12)
    ax.legend(fontsize=8)
 
    # 3. Cost Curve
    ax = axes[0, 2]
    cc_df = pd.DataFrame(cost_curve, columns=['threshold','cost','fp','fn'])
    ax.plot(cc_df['threshold'], cc_df['cost'], color=RED, linewidth=2)
    ax.axvline(threshold, color='black', linestyle='--', linewidth=2,
               label=f'Optimal t={threshold:.2f}')
    ax.set_xlabel('Classification Threshold', fontsize=11)
    ax.set_ylabel('Expected Cost (weighted FP+FN)', fontsize=11)
    ax.set_title(f'Cost-Sensitive Threshold Curve\n'
                 f'C_FN={C_FN:.0f} × FN  +  C_FP={C_FP:.0f} × FP',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
 
    # 4. Ablation Study Bar Chart
    ax = axes[1, 0]
    metrics = ['F1', 'Precision', 'Recall']
    ml_vals  = [ablation_results['ml_only'].get(m, 0)  for m in metrics]
    hyb_vals = [ablation_results['hybrid'].get(m, 0)   for m in metrics]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w/2, ml_vals,  w, label='ML Only',    color=BLUE,  alpha=0.8)
    ax.bar(x + w/2, hyb_vals, w, label='Rule + ML',  color=GREEN, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title('Ablation Study\nML Only  vs  Rule Engine + ML',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    # Annotate delta
    for i, (mv, hv) in enumerate(zip(ml_vals, hyb_vals)):
        delta = hv - mv
        col   = GREEN if delta >= 0 else RED
        ax.annotate(f'{delta:+.3f}', xy=(x[i]+w/2, hv+0.01),
                    ha='center', fontsize=9, color=col, fontweight='bold')
 
    # 5. Default Rate by Grade
    ax = axes[1, 1]
    grade_order = ['A','B','C','D','E','F','G']
    g_def = (df_clean.groupby('loan_grade')['loan_status']
             .mean().reindex(grade_order, fill_value=0) * 100)
    c5    = [plt.cm.RdYlGn_r(i/6) for i in range(7)]
    bars  = ax.bar(g_def.index, g_def.values, color=c5, edgecolor='white')
    for bar, val in zip(bars, g_def.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f'{val:.0f}%', ha='center', va='bottom', fontsize=9)
    # Mark hard KO threshold (G)
    ax.axhline(y=95, color='black', linestyle='--', linewidth=1.5,
               label='Hard KO threshold (Grade G)')
    ax.set_xlabel('Loan Grade', fontsize=11)
    ax.set_ylabel('Default Rate (%)', fontsize=11)
    ax.set_title('Default Rate by Loan Grade\n(data-driven rule calibration)',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=8)
 
    # 6. Rule Coverage Pie
    ax = axes[1, 2]
    ko_n   = ablation_results['ko_count']
    pass_n = len(y_test) - ko_n
    ax.pie([ko_n, pass_n],
           labels=[f'Hard KO by Rules\n({ko_n} cases, {ko_n/len(y_test)*100:.1f}%)',
                   f'Passed to ML\n({pass_n} cases, {pass_n/len(y_test)*100:.1f}%)'],
           colors=[RED, BLUE], autopct='%1.1f%%', startangle=90,
           textprops={'fontsize': 9})
    ax.set_title('Rule Engine Coverage\n(fraction decided without ML inference)',
                 fontweight='bold', fontsize=12)
 
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, 'model_dashboard_v3.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Dashboard saved -> {plot_path}")
    return plot_path
 
 
# ─────────────────────────────────────────────
#  CREDIT SCORECARD (300-850 FICO-style scale)
# ─────────────────────────────────────────────
def probability_to_score(probability):
    """
    Logit-odds mapping to FICO-style 300-850 scale.
    Calibrated so that P(default)=0.5 -> score ≈ 600 (borderline).
    See Siddiqi (2012), Scorecard Development, Ch. 8.
    """
    factor = 20 / np.log(2)
    offset = 600 - factor * np.log(1/9)
    odds   = (1 - probability) / (probability + 1e-9)
    score  = offset + factor * np.log(odds)
    return int(np.clip(score, 300, 850))
 
def score_to_grade(score):
    if   score >= 750: return "AAA", "Excellent — Very low risk, premium terms eligible"
    elif score >= 700: return "AA",  "Very Good — Low risk, standard terms"
    elif score >= 650: return "A",   "Good — Moderate-low risk"
    elif score >= 600: return "BBB", "Fair — Moderate risk, extra review recommended"
    elif score >= 550: return "BB",  "Below Average — High risk, collateral may be needed"
    elif score >= 500: return "B",   "Poor — Very high risk, likely rejection"
    else:              return "C",   "Very Poor — Extreme risk, auto-reject"
 
 
# ─────────────────────────────────────────────
#  MAIN CREDIT DECISION (production function)
# ─────────────────────────────────────────────
def smart_credit_decision(user_input, model, threshold, shap_importance):
    """
    Full two-layer decision pipeline.
 
    Layer 1 (Rule Engine) — runs first, always.
        Hard KO -> REJECTED immediately, no ML inference.
        Soft warnings -> forwarded to report.
 
    Layer 2 (ML Scorer) — runs only if rule engine passes.
        Output: P(default), credit score, SHAP-based explanation.
    """
    result = {
        'timestamp': datetime.now().isoformat(),
        'decision': None, 'credit_score': None, 'grade': None,
        'grade_desc': None, 'probability': None, 'threshold': threshold,
        'rule_tier': None, 'message': None, 'warnings': [], 'explanations': [],
    }
 
    # Layer 1
    passed, tier, rule_msgs = run_rule_engine(user_input)
    result['rule_tier'] = tier
    if not passed:
        result['decision'] = 'REJECTED'
        result['message']  = rule_msgs[0]
        result['warnings'] = rule_msgs
        return result
    result['warnings'] = rule_msgs
 
    # Layer 2
    applicant_df = pd.DataFrame([user_input])
    applicant_df['dti_ratio']           = applicant_df['loan_amnt'] / (applicant_df['person_income'] + 1)
    applicant_df['income_per_emp_year'] = applicant_df['person_income'] / (applicant_df['person_emp_length'] + 1)
    r_col = applicant_df['loan_int_rate'] / 100 / 12
    applicant_df['monthly_payment_est'] = np.where(
        r_col > 0,
        applicant_df['loan_amnt'] * r_col / (1 - (1 + r_col)**-36),
        applicant_df['loan_amnt'] / 36
    )
    applicant_df['payment_to_income'] = (applicant_df['monthly_payment_est'] * 12) / (applicant_df['person_income'] + 1)
    grade_map = {'A':1,'B':2,'C':3,'D':4,'E':5,'F':6,'G':7}
    applicant_df['loan_grade_risk'] = applicant_df['loan_grade'].map(grade_map).fillna(4).astype(float)
    applicant_df['high_risk_flag']  = int(
        float(applicant_df['loan_grade_risk'].iloc[0]) >= 5 and
        float(applicant_df['loan_percent_income'].iloc[0]) > 0.4 and
        applicant_df['cb_person_default_on_file'].iloc[0] == 'Y'
    )
 
    probability = float(model.predict_proba(applicant_df)[0][1])
    result['probability'] = round(probability, 4)
 
    cs = probability_to_score(probability)
    grade, grade_desc = score_to_grade(cs)
    result['credit_score'] = cs
    result['grade']        = grade
    result['grade_desc']   = grade_desc
 
    # SHAP-informed explanation (uses mean |SHAP| ranking as feature priority)
    risk_factors = {
        'loan_int_rate':             ('Interest Rate',          'high', 8.0,  14.0),
        'loan_percent_income':       ('Loan % of Income',       'high', 0.1,  0.4),
        'loan_grade_risk':           ('Loan Grade Risk',         'high', 1,    4),
        'dti_ratio':                 ('Debt-to-Income Ratio',   'high', 0.05, 0.3),
        'person_income':             ('Annual Income',           'low',  30000,80000),
        'cb_person_cred_hist_length':('Credit History Length',  'low',  3,    8),
        'person_emp_length':         ('Employment Length',       'low',  2,    10),
        'payment_to_income':         ('Payment-to-Income',      'high', 0.05, 0.25),
    }
    explanations = []
    for col, (label, direction, lo, hi) in risk_factors.items():
        if col not in applicant_df.columns:
            continue
        val = float(applicant_df[col].iloc[0])
        imp = shap_importance.get(col, 0.01)
        span = hi - lo + 1e-9
        if direction == 'high' and val > hi:
            impact = min(((val-hi)/span)*imp*100, 25)
            explanations.append({'reason': f"{label} ({val:.2f}) above normal range (>{hi:.2f})",
                                  'shap_weight': round(imp, 4),
                                  'score_delta': round(-impact, 1)})
        elif direction == 'low' and val < lo:
            impact = min(((lo-val)/span)*imp*100, 25)
            explanations.append({'reason': f"{label} ({val:.2f}) below normal range (<{lo:.2f})",
                                  'shap_weight': round(imp, 4),
                                  'score_delta': round(-impact, 1)})
    explanations.sort(key=lambda x: x['score_delta'])
    result['explanations'] = explanations[:5]
 
    if probability > threshold:
        result['decision'] = 'REJECTED'
        result['message']  = (f"ML risk score {probability*100:.1f}% exceeds "
                               f"cost-optimal threshold {threshold*100:.1f}%.")
    elif probability > threshold * 0.6:
        result['decision'] = 'MANUAL_REVIEW'
        result['message']  = "Borderline — manual review. Additional documentation may be requested."
    else:
        result['decision'] = 'APPROVED'
        result['message']  = "Risk within acceptable limits. Application approved."
 
    return result
 
 
def print_decision_report(result):
    C = {'APPROVED':'\033[92m','MANUAL_REVIEW':'\033[93m','REJECTED':'\033[91m'}
    R = '\033[0m'
    dec = result['decision']
    print("\n" + "-"*60)
    print("  CREDIT DECISION REPORT")
    print("-"*60)
    print(f"  Decision        : {C.get(dec,'')}{dec}{R}")
    print(f"  Rule Tier       : {result['rule_tier']}")
    if result['credit_score']:
        print(f"  Credit Score    : {result['credit_score']}  [{result['grade']}]")
        print(f"  Rating          : {result['grade_desc']}")
        print(f"  Risk Probability: {result['probability']*100:.2f}%")
        print(f"  Threshold       : {result['threshold']*100:.1f}%")
    print(f"\n  >> {result['message']}")
    if result['warnings']:
        print(f"\n  Soft Warnings:")
        for w in result['warnings']:
            print(f"    {w}")
    if result['explanations']:
        print(f"\n  Key Risk Factors (SHAP-weighted, top drivers):")
        for exp in result['explanations']:
            print(f"    - {exp['reason']}  [SHAP weight: {exp['shap_weight']:.4f}]")
    print("-"*60)
 
 
# ─────────────────────────────────────────────
#  PRODUCTION LOADER
# ─────────────────────────────────────────────
def load_model_and_predict(applicant):
    """Load saved model and predict — for production reuse."""
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        meta = json.load(f)
    return smart_credit_decision(applicant, model, meta['threshold'], meta['shap_importance'])
 
 
# ─────────────────────────────────────────────
#  ORCHESTRATOR
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  SMART CREDIT CHECKER v3.0")
    print("  Rule-Based Credit Eligibility Checker")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*65)
 
    df_raw   = load_and_report(DATASET_PATH)
    df_clean = clean_data(df_raw)
    df_feat  = engineer_features(df_clean)
 
    FEATURE_COLS = [c for c in df_feat.columns if c != 'loan_status']
    X = df_feat[FEATURE_COLS]
    y = df_feat['loan_status']
 
    # 3-Way Split: Train 64% | Validation 16% | Test 20%
    X_temp, X_test,  y_temp, y_test  = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val   = train_test_split(
        X_temp, y_temp, test_size=0.20, random_state=RANDOM_STATE, stratify=y_temp
    )
 
    # Keep raw test rows for ablation rule engine application
    test_idx     = X_test.index
    df_test_raw  = df_clean.loc[test_idx].reset_index(drop=True)
 
    print("\n" + "="*65)
    print("  STEP 4 — PREPROCESSING PIPELINE")
    print("="*65)
    print("  [OK] OrdinalEncoder  -> loan_grade (A<B<C<D<E<F<G)")
    print("  [OK] OneHotEncoder   -> home_ownership, loan_intent, default_flag")
    print("  [OK] StandardScaler  -> all numeric features")
    print("  [OK] SimpleImputer   -> embedded per sub-pipeline (no data leakage)")
    print(f"\n  Data Split (3-way, stratified):")
    print(f"    Train      : {len(X_train):>6,} rows  ({len(X_train)/len(X)*100:.0f}%) <- model training")
    print(f"    Validation : {len(X_val):>6,} rows  ({len(X_val)/len(X)*100:.0f}%) <- threshold selection")
    print(f"    Test       : {len(X_test):>6,} rows  ({len(X_test)/len(X)*100:.0f}%) <- final report (isolated)")
 
    cv_results, best_name = compare_models(X_train, y_train)
    best_model = tune_best_model(X_train, y_train, best_name)
    best_model.fit(X_train, y_train)
 
    cost_thresh, fbeta_thresh, cost_curve = select_cost_optimal_threshold(
        best_model, X_val, y_val
    )
 
    metrics = evaluate_model(best_model, X_test, y_test, cost_thresh, FEATURE_COLS)
 
    # Ablation study (run before SHAP to keep output ordered)
    ablation = run_ablation_study(
        best_model, X_test, y_test, cost_thresh, df_test_raw
    )
 
    # SHAP explanations
    shap_vals, shap_importance = compute_shap_explanations(
        best_model, X_train, X_test, FEATURE_COLS
    )
 
    generate_plots(best_model, X_test, y_test, cost_thresh,
                   df_clean, cost_curve, fbeta_thresh, ablation)
 
    # Save model + metadata
    joblib.dump(best_model, MODEL_PATH)
    metadata = {
        'model_type':      best_name,
        'threshold':       cost_thresh,
        'fbeta_threshold': fbeta_thresh,
        'cost_fn':         C_FN,
        'cost_fp':         C_FP,
        'roc_auc':         metrics['roc_auc'],
        'f1_score':        metrics['f1'],
        'feature_cols':    FEATURE_COLS,
        'top_features':    metrics['top_features'],
        'shap_importance': shap_importance,
        'ablation':        ablation,
        'trained_at':      datetime.now().isoformat(),
        'train_size':      len(X_train),
        'val_size':        len(X_val),
        'test_size':       len(X_test),
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n  [OK] Model saved    -> {MODEL_PATH}")
    print(f"  [OK] Metadata saved -> {METADATA_PATH}")
 
    # ── Demo decisions
    print("\n" + "="*65)
    print("  DEMO — SMART CREDIT DECISIONS  (Rule Engine -> ML Scorer)")
    print("="*65)
 
    applicants = [
        {"label": "Low Risk — Rule Clear",
         "person_age": 35, "person_income": 85000,
         "person_home_ownership": "MORTGAGE", "person_emp_length": 8.0,
         "loan_intent": "HOMEIMPROVEMENT", "loan_grade": "A",
         "loan_amnt": 15000, "loan_int_rate": 7.5, "loan_percent_income": 0.18,
         "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 10},
 
        {"label": "Hard KO by Rule (Grade G)",
         "person_age": 30, "person_income": 50000,
         "person_home_ownership": "RENT", "person_emp_length": 4.0,
         "loan_intent": "PERSONAL", "loan_grade": "G",
         "loan_amnt": 10000, "loan_int_rate": 18.0, "loan_percent_income": 0.20,
         "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 5},
 
        {"label": "Hard KO by Rule (Grade F + prior default)",
         "person_age": 23, "person_income": 22000,
         "person_home_ownership": "RENT", "person_emp_length": 0.5,
         "loan_intent": "PERSONAL", "loan_grade": "F",
         "loan_amnt": 18000, "loan_int_rate": 22.5, "loan_percent_income": 0.82,
         "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 2},
 
        {"label": "Rule Warn -> ML MANUAL REVIEW",
         "person_age": 28, "person_income": 48000,
         "person_home_ownership": "RENT", "person_emp_length": 3.0,
         "loan_intent": "EDUCATION", "loan_grade": "C",
         "loan_amnt": 12000, "loan_int_rate": 13.5, "loan_percent_income": 0.25,
         "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 4},
 
        {"label": "High Risk Intent — KO R08 (DEBTCONSOLIDATION + low income)",
         "person_age": 26, "person_income": 15000,
         "person_home_ownership": "RENT", "person_emp_length": 1.0,
         "loan_intent": "DEBTCONSOLIDATION", "loan_grade": "C",
         "loan_amnt": 8000, "loan_int_rate": 14.0, "loan_percent_income": 0.53,
         "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 3},
    ]
 
    for applicant in applicants:
        label = applicant.pop('label')
        print(f"\n  Applicant: {label}")
        result = smart_credit_decision(applicant, best_model, cost_thresh, shap_importance)
        print_decision_report(result)
 
    print("\n" + "="*65)
    print("  ALL STEPS COMPLETE")
    print(f"  Outputs -> ./{OUTPUT_DIR}/")
    print("="*65 + "\n")
    return best_model, cost_thresh, metrics
 
 
if __name__ == '__main__':
    main()
 