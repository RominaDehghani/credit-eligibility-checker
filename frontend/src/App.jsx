import { useState, useEffect } from "react";
import "./App.css";

// ─── Design Tokens ────────────────────────────────────────────────
const T = {
  // Brand / Primary (teal-green)
  primary:       "#0f6f55",
  primaryDark:   "#0a4f3e",
  primaryMid:    "#1a9a70",
  primaryLight:  "#d1fae5",
  primaryFaint:  "#ecfdf5",
  primaryBorder: "#6ee7b7",

  // Decision — APPROVED (green)
  approved:    "#16a34a",
  approvedBg:  "#f0fdf4",
  approvedBdr: "#86efac",

  // Decision — REJECTED (red)
  rejected:    "#dc2626",
  rejectedBg:  "#fef2f2",
  rejectedBdr: "#fca5a5",

  // Decision — MANUAL REVIEW (amber)
  review:      "#d97706",
  reviewBg:    "#fffbeb",
  reviewBdr:   "#fcd34d",

  // Neutrals (slate scale)
  black:   "#0f172a",
  white:   "#ffffff",
  bg:      "#f6f7f9",

  gray100: "#f1f5f9",
  gray200: "#e2e8f0",
  gray300: "#cbd5e1",
  gray400: "#94a3b8",
  gray500: "#64748b",
  gray700: "#334155",
  gray900: "#0f172a",

  // Typography
  fontDisplay: "'Syne', sans-serif",
  fontSans:    "'Outfit', sans-serif",
  fontMono:    "'JetBrains Mono', monospace",
};

// ─── API Config ───────────────────────────────────────────────────
const API_BASE = "http://localhost:8000";

// ─── API Call ─────────────────────────────────────────────────────
async function fetchCreditDecision(form) {
  const payload = {
    person_age:                 parseFloat(form.person_age),
    person_income:              parseFloat(form.person_income),
    person_home_ownership:      form.person_home_ownership,
    person_emp_length:          parseFloat(form.person_emp_length),
    loan_intent:                form.loan_intent,
    loan_grade:                 form.loan_grade,
    loan_amnt:                  parseFloat(form.loan_amnt),
    loan_int_rate:              parseFloat(form.loan_int_rate),
    loan_percent_income:        parseFloat(form.loan_percent_income),
    cb_person_default_on_file:  form.cb_person_default_on_file,
    cb_person_cred_hist_length: parseInt(form.cb_person_cred_hist_length),
  };

  const res = await fetch(`${API_BASE}/api/predict`, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify(payload),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `API error: ${res.status}`);
  }

  const data = await res.json();
  return {
    decision:   data.decision,
    message:    data.message,
    risk:       data.probability,
    threshold:  data.threshold,
    score:      data.credit_score,
    gradeLabel: [data.grade, data.grade_desc.split(" — ")[1] || data.grade_desc],
    warnings:   data.warnings,
    drivers:    data.explanations.map(e => ({
      label: e.factor,
      val:   String(parseFloat(e.value).toFixed(2)),
      note:  e.reason,
      delta: e.score_delta,
    })),
    monthlyPmt: data.monthly_payment_est,
    dti:        data.dti_ratio,
  };
}

// ─── Model Stats Fallback (v3.0) ──────────────────────────────────
const MODEL_STATS = {
  rocAuc:    0.9305,
  f1:        0.7188,
  threshold: 0.1518,
  costFn:    5.0,
  costFp:    1.0,
  modelType: "GradientBoosting",
  trainSize: 20421,
  valSize:   5106,
  testSize:  6382,
  trainedAt: "2026-04-16",
  topFeatures: [
    { name: "payment_to_income",                imp: 0.1881 },
    { name: "person_home_ownership_RENT",        imp: 0.1627 },
    { name: "loan_grade_risk",                   imp: 0.1255 },
    { name: "loan_grade_ord",                    imp: 0.1226 },
    { name: "dti_ratio",                         imp: 0.1147 },
    { name: "person_income",                     imp: 0.1071 },
    { name: "loan_intent_DEBTCONSOLIDATION",     imp: 0.0388 },
    { name: "loan_intent_MEDICAL",               imp: 0.0317 },
    { name: "person_emp_length",                 imp: 0.0304 },
    { name: "person_home_ownership_OWN",         imp: 0.0162 },
  ],
  ablation: {
    ml_only:  { F1: 0.7188, Precision: 0.63, Recall: 0.83, FP: 374, FP_rate: 0.0745 },
    hybrid:   { F1: 0.7380, Precision: 0.68, Recall: 0.80, FP: 318, FP_rate: 0.0634 },
    ko_count: 52,
    ko_precision: 0.88,
  },
};

// ─── Shared UI ────────────────────────────────────────────────────
const Label = ({ children }) => (
  <label style={{
    display: "block", fontSize: 11, fontWeight: 700,
    letterSpacing: "0.07em", textTransform: "uppercase",
    color: T.gray500, marginBottom: 6, fontFamily: T.fontSans,
  }}>
    {children}
  </label>
);

const Input = ({ value, onChange, type = "text", min, max, step, placeholder }) => (
  <input
    type={type} value={value} onChange={onChange}
    min={min} max={max} step={step} placeholder={placeholder}
    className="cc-input"
    style={{
      width: "100%", boxSizing: "border-box", padding: "10px 14px",
      borderRadius: 8, border: `1.5px solid ${T.gray200}`,
      fontSize: 14, fontFamily: T.fontSans, color: T.black,
      background: T.white, outline: "none",
      transition: "border-color 0.15s, box-shadow 0.15s",
    }}
  />
);

const Select = ({ value, onChange, children }) => (
  <select
    value={value} onChange={onChange}
    className="cc-input"
    style={{
      width: "100%", boxSizing: "border-box", padding: "10px 14px",
      borderRadius: 8, border: `1.5px solid ${T.gray200}`,
      fontSize: 14, fontFamily: T.fontSans, color: T.black,
      background: T.white, outline: "none", cursor: "pointer",
      appearance: "none",
      backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%2364748b' d='M6 8L1 3h10z'/%3E%3C/svg%3E")`,
      backgroundRepeat: "no-repeat", backgroundPosition: "right 14px center",
      transition: "border-color 0.15s, box-shadow 0.15s",
    }}
  >
    {children}
  </select>
);

const FieldGroup = ({ label, children }) => (
  <div style={{ marginBottom: 20 }}>
    <Label>{label}</Label>
    {children}
  </div>
);

// ─── Tab Bar ─────────────────────────────────────────────────────
const TabBar = ({ active, onChange }) => (
  <div style={{
    display: "flex", gap: 2,
    background: "rgba(255,255,255,0.07)", borderRadius: 10,
    padding: 3, border: "1px solid rgba(255,255,255,0.1)",
  }}>
    {["Application", "Dashboard"].map(tab => (
      <button
        key={tab} onClick={() => onChange(tab)}
        style={{
          padding: "7px 24px", borderRadius: 7, border: "none",
          cursor: "pointer", fontFamily: T.fontSans,
          fontSize: 13, fontWeight: 600, transition: "all 0.18s",
          background: active === tab ? T.primary : "transparent",
          color: active === tab ? T.white : "rgba(255,255,255,0.45)",
          boxShadow: active === tab ? "0 2px 8px rgba(15,111,85,0.45)" : "none",
          letterSpacing: "0.02em",
        }}
      >
        {tab}
      </button>
    ))}
  </div>
);

// ─── Decision Badge ───────────────────────────────────────────────
const DecisionBadge = ({ decision }) => {
  const cfg = {
    APPROVED:      { bg: T.approvedBg,  border: T.approvedBdr, color: T.approved,  icon: "✓", label: "Approved" },
    MANUAL_REVIEW: { bg: T.reviewBg,    border: T.reviewBdr,   color: T.review,    icon: "◐", label: "Manual Review" },
    REJECTED:      { bg: T.rejectedBg,  border: T.rejectedBdr, color: T.rejected,  icon: "✕", label: "Rejected" },
  }[decision] || { bg: T.gray100, border: T.gray300, color: T.gray700, icon: "?", label: decision };
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 7,
      padding: "5px 14px", borderRadius: 99,
      background: cfg.bg, border: `1.5px solid ${cfg.border}`,
      color: cfg.color, fontSize: 12, fontWeight: 700,
      fontFamily: T.fontSans, letterSpacing: "0.05em",
      textTransform: "uppercase",
    }}>
      <span>{cfg.icon}</span> {cfg.label}
    </span>
  );
};

// ─── Risk Gauge ───────────────────────────────────────────────────
const RiskGauge = ({ risk, threshold = 0.152 }) => {
  const pct   = Math.round(risk * 100);
  const color = risk < threshold * 0.6 ? T.approved : risk < threshold ? T.review : T.rejected;
  const cx = 80, cy = 80, r = 62;
  const arc = angle => {
    const a = ((angle - 90) * Math.PI) / 180;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };
  const start = -140, end = 140;
  const fill  = start + (end - start) * Math.min(risk, 1);
  const [sx, sy] = arc(start);
  const [ex, ey] = arc(end);
  const [fx, fy] = arc(fill);
  const largeArc  = end - start > 180 ? 1 : 0;
  const fillLarge = fill - start > 180 ? 1 : 0;
  return (
    <svg viewBox="0 0 160 120" style={{ width: 160, height: 120, display: "block" }}>
      <path d={`M${sx},${sy} A${r},${r} 0 ${largeArc},1 ${ex},${ey}`}
        fill="none" stroke={T.gray200} strokeWidth={10} strokeLinecap="round" />
      {risk > 0 && (
        <path d={`M${sx},${sy} A${r},${r} 0 ${fillLarge},1 ${fx},${fy}`}
          fill="none" stroke={color} strokeWidth={10} strokeLinecap="round"
          style={{ transition: "all 0.7s cubic-bezier(.4,0,.2,1)" }} />
      )}
      <text x={cx} y={cy + 8} textAnchor="middle"
        style={{ fontSize: 24, fontWeight: 700, fontFamily: T.fontMono, fill: color }}>
        {pct}%
      </text>
      <text x={cx} y={cy + 26} textAnchor="middle"
        style={{ fontSize: 9, fill: T.gray400, fontFamily: T.fontSans, letterSpacing: "0.07em" }}>
        RISK SCORE
      </text>
      <text x={18}  y={116} style={{ fontSize: 9, fill: T.approved,  fontFamily: T.fontSans }}>Low</text>
      <text x={124} y={116} style={{ fontSize: 9, fill: T.rejected,  fontFamily: T.fontSans }}>High</text>
    </svg>
  );
};

// ─── Score Ring ───────────────────────────────────────────────────
const ScoreRing = ({ score }) => {
  const pct   = (score - 300) / 550;
  const color = score >= 700 ? T.approved : score >= 600 ? T.review : T.rejected;
  const circ  = 2 * Math.PI * 36;
  const dash  = pct * circ;
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
      <svg width={90} height={90} viewBox="0 0 90 90">
        <circle cx={45} cy={45} r={36} fill="none" stroke={T.gray200} strokeWidth={7} />
        <circle cx={45} cy={45} r={36} fill="none" stroke={color} strokeWidth={7}
          strokeDasharray={`${dash} ${circ}`} strokeDashoffset={circ * 0.25}
          strokeLinecap="round" style={{ transition: "all 0.7s ease" }} />
        <text x={45} y={50} textAnchor="middle"
          style={{ fontSize: 17, fontWeight: 700, fontFamily: T.fontMono, fill: color }}>
          {score}
        </text>
      </svg>
      <span style={{ fontSize: 10, color: T.gray500, fontFamily: T.fontSans, letterSpacing: "0.05em" }}>
        CREDIT SCORE
      </span>
    </div>
  );
};

// ─── Bar ─────────────────────────────────────────────────────────
const Bar = ({ value, max = 1, color = T.primary, height = 6, animated = true }) => (
  <div style={{ background: T.gray200, borderRadius: 99, overflow: "hidden", height }}>
    <div style={{
      width: `${(value / max) * 100}%`, height: "100%",
      background: color, borderRadius: 99,
      transition: animated ? "width 0.8s cubic-bezier(.4,0,.2,1)" : "none",
    }} />
  </div>
);

// ─── Stat Card ────────────────────────────────────────────────────
const StatCard = ({ label, value, sub, color = T.black }) => (
  <div style={{
    background: T.white, border: `1px solid ${T.gray200}`,
    borderRadius: 14, padding: "18px 20px",
    borderTop: `3px solid ${T.primary}`,
    boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
  }}>
    <div style={{
      fontSize: 10, fontWeight: 700, letterSpacing: "0.08em",
      textTransform: "uppercase", color: T.gray400, marginBottom: 8,
      fontFamily: T.fontSans,
    }}>{label}</div>
    <div style={{ fontSize: 26, fontWeight: 700, color, fontFamily: T.fontMono, lineHeight: 1 }}>
      {value}
    </div>
    {sub && (
      <div style={{ fontSize: 11, color: T.gray400, marginTop: 5, fontFamily: T.fontSans }}>
        {sub}
      </div>
    )}
  </div>
);

// ─── Section Divider (form) ───────────────────────────────────────
const SectionDivider = ({ label }) => (
  <div style={{ display: "flex", alignItems: "center", gap: 12, margin: "4px 0 14px" }}>
    <div style={{ width: 3, height: 16, background: T.primary, borderRadius: 2, flexShrink: 0 }} />
    <span style={{
      fontSize: 11, fontWeight: 800, letterSpacing: "0.08em",
      textTransform: "uppercase", color: T.primary, fontFamily: T.fontSans,
      whiteSpace: "nowrap",
    }}>{label}</span>
    <div style={{ flex: 1, height: 1, background: `linear-gradient(to right, ${T.primaryBorder}, ${T.gray200})` }} />
  </div>
);

// ─── Section Label (dashboard) ────────────────────────────────────
const SectionLabel = ({ children }) => (
  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
    <div style={{ width: 3, height: 14, background: T.primary, borderRadius: 2 }} />
    <div style={{
      fontSize: 11, fontWeight: 800, letterSpacing: "0.07em",
      textTransform: "uppercase", color: T.black, fontFamily: T.fontSans,
    }}>{children}</div>
  </div>
);

// ─── Application Form ─────────────────────────────────────────────
const DEFAULTS = {
  person_age:                 "28",
  person_income:              "48000",
  person_home_ownership:      "RENT",
  person_emp_length:          "3",
  loan_intent:                "EDUCATION",
  loan_grade:                 "C",
  loan_amnt:                  "12000",
  loan_int_rate:              "13.5",
  loan_percent_income:        "0.25",
  cb_person_default_on_file:  "N",
  cb_person_cred_hist_length: "4",
};

const ApplicationView = () => {
  const [form, setForm]       = useState(DEFAULTS);
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);
  const [step, setStep]       = useState("form");

  const set = key => e => setForm(f => ({ ...f, [key]: e.target.value }));

  const handleSubmit = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchCreditDecision(form);
      setResult(data);
      setStep("result");
    } catch (err) {
      setError(err.message || "Could not reach the API. Make sure the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => { setResult(null); setStep("form"); setForm(DEFAULTS); setError(null); };

  if (step === "result" && result)
    return <ResultView result={result} onReset={handleReset} />;

  return (
    <div style={{ maxWidth: 920, margin: "0 auto" }}>
      {/* Header */}
      <div style={{ marginBottom: 32 }}>
        <h2 style={{
          fontSize: 30, fontWeight: 700, color: T.black,
          fontFamily: T.fontDisplay, margin: 0, letterSpacing: "-0.02em", lineHeight: 1.15,
        }}>
          Loan Application
        </h2>
        <p style={{ color: T.gray500, fontSize: 14, marginTop: 8, fontFamily: T.fontSans, lineHeight: 1.6 }}>
          Complete the form below to receive an instant AI-powered credit decision.
        </p>
      </div>

      {/* Card */}
      <div style={{
        background: T.white, borderRadius: 20, padding: "36px 40px",
        boxShadow: "0 4px 24px rgba(15,23,42,0.08), 0 1px 3px rgba(15,23,42,0.05)",
        border: `1px solid ${T.gray200}`,
      }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0 32px" }}>

          {/* ── Sol: Personal Information ── */}
          <div>
            <div style={{ marginBottom: 32 }}><SectionDivider label="Personal Information" /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0 16px" }}>
              <FieldGroup label="Age">
                <Input type="number" value={form.person_age} onChange={set("person_age")} min={18} max={75} />
              </FieldGroup>
              <FieldGroup label="Annual Income ($)">
                <Input type="number" value={form.person_income} onChange={set("person_income")} min={0} step={1000} />
              </FieldGroup>
              <FieldGroup label="Home Ownership">
                <Select value={form.person_home_ownership} onChange={set("person_home_ownership")}>
                  <option value="RENT">Rent</option>
                  <option value="OWN">Own</option>
                  <option value="MORTGAGE">Mortgage</option>
                  <option value="OTHER">Other</option>
                </Select>
              </FieldGroup>
              <FieldGroup label="Employment Length (yrs)">
                <Input type="number" value={form.person_emp_length} onChange={set("person_emp_length")} min={0} max={60} step={0.5} />
              </FieldGroup>
              <FieldGroup label="Prior Default">
                <Select value={form.cb_person_default_on_file} onChange={set("cb_person_default_on_file")}>
                  <option value="N">No</option>
                  <option value="Y">Yes</option>
                </Select>
              </FieldGroup>
              <FieldGroup label="Credit History (yrs)">
                <Input type="number" value={form.cb_person_cred_hist_length} onChange={set("cb_person_cred_hist_length")} min={1} max={30} />
              </FieldGroup>
            </div>
          </div>

          {/* ── Sağ: Loan Details ── */}
          <div>
            <div style={{ marginBottom: 32 }}><SectionDivider label="Loan Details" /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0 16px" }}>
              <FieldGroup label="Loan Amount ($)">
                <Input type="number" value={form.loan_amnt} onChange={set("loan_amnt")} min={100} step={500} />
              </FieldGroup>
              <FieldGroup label="Interest Rate (%)">
                <Input type="number" value={form.loan_int_rate} onChange={set("loan_int_rate")} min={1} max={30} step={0.1} />
              </FieldGroup>
              <FieldGroup label="Loan % of Income">
                <Input type="number" value={form.loan_percent_income} onChange={set("loan_percent_income")} min={0} max={1} step={0.01} />
              </FieldGroup>
              <FieldGroup label="Loan Grade">
                <Select value={form.loan_grade} onChange={set("loan_grade")}>
                  {["A","B","C","D","E","F","G"].map(g => <option key={g} value={g}>{g}</option>)}
                </Select>
              </FieldGroup>
              <FieldGroup label="Loan Intent" >
                <Select value={form.loan_intent} onChange={set("loan_intent")}>
                  {[["PERSONAL","Personal"],["EDUCATION","Education"],["MEDICAL","Medical"],
                    ["VENTURE","Venture"],["HOMEIMPROVEMENT","Home Improvement"],
                    ["DEBTCONSOLIDATION","Debt Consolidation"]].map(([v,l]) => (
                    <option key={v} value={v}>{l}</option>
                  ))}
                </Select>
              </FieldGroup>
            </div>
          </div>

          {error && (
            <div style={{
              gridColumn: "1/-1", padding: "12px 16px", borderRadius: 10,
              background: T.rejectedBg, border: `1.5px solid ${T.rejectedBdr}`,
              fontSize: 13, color: T.rejected, fontFamily: T.fontSans, marginTop: 4,
            }}>
              ✕ {error}
            </div>
          )}

          <div style={{ gridColumn: "1/-1", marginTop: 16 }}>
            <button
              onClick={handleSubmit} disabled={loading}
              className="cc-submit-btn"
              style={{
                width: "100%", padding: "14px 0", borderRadius: 10, border: "none",
                background: loading ? T.gray200 : T.primary,
                color: loading ? T.gray400 : T.white,
                fontSize: 14, fontWeight: 700, fontFamily: T.fontSans,
                cursor: loading ? "not-allowed" : "pointer",
                letterSpacing: "0.04em",
                transition: "all 0.2s",
                boxShadow: loading ? "none" : "0 4px 16px rgba(15,111,85,0.28)",
              }}
            >
              {loading ? "Analyzing application…" : "Submit Application →"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

// ─── Mini Stat ────────────────────────────────────────────────────
const MiniStat = ({ label, value }) => (
  <div style={{ textAlign: "right" }}>
    <div style={{
      fontSize: 10, color: T.gray400, fontFamily: T.fontSans,
      letterSpacing: "0.06em", textTransform: "uppercase",
    }}>{label}</div>
    <div style={{ fontSize: 17, fontWeight: 700, color: T.black, fontFamily: T.fontMono }}>
      {value}
    </div>
  </div>
);

// ─── Result View ──────────────────────────────────────────────────
const ResultView = ({ result, onReset }) => {
  const [visible, setVisible] = useState(false);
  useEffect(() => { setTimeout(() => setVisible(true), 50); }, []);

  const accentColor = {
    APPROVED:      T.approved,
    MANUAL_REVIEW: T.review,
    REJECTED:      T.rejected,
  }[result.decision] || T.gray300;

  const decisionColor = {
    APPROVED:      T.approved,
    MANUAL_REVIEW: T.review,
    REJECTED:      T.rejected,
  }[result.decision] || T.gray700;

  return (
    <div style={{
      maxWidth: 720, margin: "0 auto",
      opacity: visible ? 1 : 0,
      transform: visible ? "translateY(0)" : "translateY(14px)",
      transition: "opacity 0.45s ease, transform 0.45s ease",
    }}>
      {/* Header */}
      <div style={{
        display: "flex", justifyContent: "space-between",
        alignItems: "flex-start", marginBottom: 28,
      }}>
        <div>
          <h2 style={{
            fontSize: 30, fontWeight: 700, color: T.black,
            fontFamily: T.fontDisplay, margin: 0, letterSpacing: "-0.02em",
          }}>
            Decision Report
          </h2>
          <p style={{ color: T.gray500, fontSize: 13, marginTop: 6, fontFamily: T.fontSans }}>
            GradientBoosting · Cost-Sensitive Threshold · v3.0
          </p>
        </div>
        <button onClick={onReset} className="cc-ghost-btn" style={{
          padding: "8px 18px", borderRadius: 8,
          border: `1.5px solid ${T.gray200}`, background: T.white,
          fontSize: 13, fontWeight: 600, fontFamily: T.fontSans,
          color: T.gray700, cursor: "pointer", transition: "all 0.18s",
        }}>
          ← New Application
        </button>
      </div>

      {/* Main result card */}
      <div style={{
        background: T.white, border: `1px solid ${T.gray200}`,
        borderRadius: 20, padding: 28, marginBottom: 18,
        borderTop: `4px solid ${accentColor}`,
        boxShadow: "0 4px 24px rgba(15,23,42,0.08)",
      }}>
        <div style={{
          display: "flex", alignItems: "center",
          justifyContent: "space-between", flexWrap: "wrap", gap: 24,
        }}>
          {/* Left: gauge */}
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}>
            <RiskGauge risk={result.risk} threshold={result.threshold || 0.152} />
            <DecisionBadge decision={result.decision} />
          </div>

          {/* Middle: score + message */}
          <div style={{ flex: 1, minWidth: 200 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 20, marginBottom: 20 }}>
              <ScoreRing score={result.score} />
              <div>
                <div style={{
                  fontSize: 28, fontWeight: 700, color: decisionColor,
                  fontFamily: T.fontDisplay, letterSpacing: "-0.02em", lineHeight: 1,
                }}>
                  {result.gradeLabel[0]}
                </div>
                <div style={{ fontSize: 13, color: T.gray500, fontFamily: T.fontSans, marginTop: 3 }}>
                  {result.gradeLabel[1]}
                </div>
              </div>
            </div>
            <p style={{
              margin: 0, fontSize: 14, color: T.gray700,
              fontFamily: T.fontSans, lineHeight: 1.65,
              borderLeft: `3px solid ${accentColor}`,
              paddingLeft: 12,
            }}>
              {result.message}
            </p>
          </div>

          {/* Right: quick stats */}
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <MiniStat label="Monthly Payment" value={`$${result.monthlyPmt.toFixed(0)}`} />
            <MiniStat label="DTI Ratio"       value={`${(result.dti * 100).toFixed(1)}%`} />
            <MiniStat label="Threshold"        value={`${((result.threshold || 0.152) * 100).toFixed(1)}%`} />
          </div>
        </div>
      </div>

      {/* Bottom panels */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>

        {/* Warnings */}
        {result.warnings.length > 0 && (
          <div style={{
            background: T.reviewBg, border: `1.5px solid ${T.reviewBdr}`,
            borderRadius: 16, padding: 20,
          }}>
            <div style={{
              fontSize: 11, fontWeight: 800, letterSpacing: "0.07em",
              textTransform: "uppercase", color: T.review,
              fontFamily: T.fontSans, marginBottom: 14,
            }}>
              Soft Warnings
            </div>
            {result.warnings.map((w, i) => (
              <div key={i} style={{
                display: "flex", alignItems: "flex-start", gap: 8,
                fontSize: 13, color: T.gray700, fontFamily: T.fontSans, marginBottom: 8,
              }}>
                <span style={{ color: T.review, marginTop: 1, flexShrink: 0 }}>▲</span>
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}

        {/* Risk Drivers */}
        {result.drivers.length > 0 && (
          <div style={{
            background: T.rejectedBg, border: `1.5px solid ${T.rejectedBdr}`,
            borderRadius: 16, padding: 20,
          }}>
            <div style={{
              fontSize: 11, fontWeight: 800, letterSpacing: "0.07em",
              textTransform: "uppercase", color: T.rejected,
              fontFamily: T.fontSans, marginBottom: 14,
            }}>
              Key Risk Factors
            </div>
            {result.drivers.slice(0, 4).map((d, i) => (
              <div key={i} style={{ marginBottom: 11 }}>
                <div style={{
                  display: "flex", justifyContent: "space-between",
                  fontSize: 12, fontFamily: T.fontSans, marginBottom: 3,
                }}>
                  <span style={{ color: T.gray700, fontWeight: 600 }}>{d.label}</span>
                  <span style={{ color: T.rejected, fontWeight: 700, fontFamily: T.fontMono }}>
                    {d.val}
                    {d.delta != null && (
                      <span style={{ fontSize: 10, marginLeft: 4, color: T.gray400 }}>
                        ({d.delta > 0 ? "+" : ""}{d.delta})
                      </span>
                    )}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: T.gray400, fontFamily: T.fontSans }}>
                  {d.note}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Clean profile */}
        {result.warnings.length === 0 && result.decision === "APPROVED" && (
          <div style={{
            background: T.approvedBg, border: `1.5px solid ${T.approvedBdr}`,
            borderRadius: 16, padding: 20, gridColumn: "1/-1",
            display: "flex", alignItems: "center", gap: 16,
          }}>
            <div style={{
              width: 40, height: 40, borderRadius: "50%",
              background: T.approved, display: "flex", alignItems: "center",
              justifyContent: "center", color: T.white, fontSize: 20, fontWeight: 700, flexShrink: 0,
            }}>✓</div>
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: T.approved, fontFamily: T.fontSans }}>
                Clean Profile
              </div>
              <div style={{ fontSize: 13, color: T.gray500, fontFamily: T.fontSans, marginTop: 2 }}>
                No risk flags detected. Application meets all eligibility criteria.
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

// ─── Ablation Card ────────────────────────────────────────────────
const AblationCard = ({ ablation }) => {
  if (!ablation) return null;
  const metrics = ["F1", "Precision", "Recall"];
  return (
    <div style={{
      background: T.white, border: `1px solid ${T.gray200}`,
      borderRadius: 16, padding: 24,
      boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
    }}>
      <SectionLabel>Ablation Study — Rule Engine vs ML Only</SectionLabel>

      {/* KO summary */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20 }}>
        <div style={{
          flex: 1, background: T.rejectedBg, borderRadius: 10, padding: "12px 16px",
          border: `1.5px solid ${T.rejectedBdr}`,
        }}>
          <div style={{ fontSize: 22, fontWeight: 700, color: T.rejected, fontFamily: T.fontMono }}>
            {ablation.ko_count}
          </div>
          <div style={{ fontSize: 11, color: T.gray500, fontFamily: T.fontSans, marginTop: 2 }}>
            Hard KO cases (rule-decided, no ML)
          </div>
        </div>
        <div style={{
          flex: 1, background: T.primaryFaint, borderRadius: 10, padding: "12px 16px",
          border: `1.5px solid ${T.primaryBorder}`,
        }}>
          <div style={{ fontSize: 22, fontWeight: 700, color: T.primary, fontFamily: T.fontMono }}>
            {(ablation.ko_precision * 100).toFixed(0)}%
          </div>
          <div style={{ fontSize: 11, color: T.gray500, fontFamily: T.fontSans, marginTop: 2 }}>
            Rule-only precision (KO accuracy)
          </div>
        </div>
      </div>

      {/* Metric comparison */}
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {metrics.map(m => {
          const mlVal  = ablation.ml_only?.[m]  ?? 0;
          const hybVal = ablation.hybrid?.[m]   ?? 0;
          const delta  = hybVal - mlVal;
          const pos    = delta >= 0;
          return (
            <div key={m}>
              <div style={{
                display: "flex", justifyContent: "space-between",
                fontSize: 12, fontFamily: T.fontSans, marginBottom: 6,
              }}>
                <span style={{ color: T.gray700, fontWeight: 600 }}>{m}</span>
                <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
                  <span style={{ color: T.gray400, fontFamily: T.fontMono }}>
                    ML: {mlVal.toFixed(3)}
                  </span>
                  <span style={{ color: T.primary, fontFamily: T.fontMono, fontWeight: 700 }}>
                    Rule+ML: {hybVal.toFixed(3)}
                  </span>
                  <span style={{
                    fontSize: 11, fontWeight: 700, fontFamily: T.fontMono,
                    color: pos ? T.primary : T.rejected,
                    background: pos ? T.primaryFaint : T.rejectedBg,
                    padding: "2px 7px", borderRadius: 99,
                  }}>
                    {pos ? "+" : ""}{delta.toFixed(3)}
                  </span>
                </div>
              </div>
              {/* Dual bar */}
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <Bar value={mlVal}  max={1} color={T.gray300} height={5} />
                <Bar value={hybVal} max={1} color={T.primary} height={5} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

// ─── Dashboard View ───────────────────────────────────────────────
const DashboardView = () => {
  const [visible, setVisible] = useState(false);
  const [apiMeta, setApiMeta] = useState(null);

  useEffect(() => {
    setTimeout(() => setVisible(true), 50);
    fetch(`${API_BASE}/api/metadata`)
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setApiMeta(d); })
      .catch(() => {});
  }, []);

  const stats = apiMeta ? {
    rocAuc:     apiMeta.roc_auc,
    f1:         apiMeta.f1_score,
    threshold:  apiMeta.threshold,
    costFn:     apiMeta.cost_fn ?? 5,
    costFp:     apiMeta.cost_fp ?? 1,
    modelType:  apiMeta.model_type,
    trainSize:  apiMeta.train_size,
    valSize:    apiMeta.val_size,
    testSize:   apiMeta.test_size,
    trainedAt:  apiMeta.trained_at?.slice(0, 10),
    topFeatures: Object.entries(apiMeta.top_features || {}).map(([name, imp]) => ({ name, imp })),
    ablation:   apiMeta.ablation,
  } : MODEL_STATS;

  return (
    <div style={{ opacity: visible ? 1 : 0, transition: "opacity 0.5s ease", maxWidth: 900, margin: "0 auto" }}>
      <div style={{ marginBottom: 28 }}>
        <h2 style={{
          fontSize: 30, fontWeight: 700, color: T.black,
          fontFamily: T.fontDisplay, margin: 0, letterSpacing: "-0.02em",
        }}>
          Model Dashboard
        </h2>
        <p style={{ color: T.gray500, fontSize: 14, marginTop: 6, fontFamily: T.fontSans }}>
          {stats.modelType} · Trained {stats.trainedAt} · Cost-Sensitive Threshold
          (C_FN={stats.costFn ?? 5}, C_FP={stats.costFp ?? 1})
        </p>
      </div>

      {/* Top Stats */}
      <div style={{
        display: "grid", gridTemplateColumns: "repeat(4,1fr)",
        gap: 14, marginBottom: 20,
      }}>
        <StatCard label="ROC-AUC"   value={stats.rocAuc?.toFixed(4) ?? "0.9305"} sub="vs 0.88 baseline"            color={T.primary} />
        <StatCard label="F1 Score"  value={stats.f1?.toFixed(4)     ?? "0.7188"} sub="threshold optimized"         color={T.primary} />
        <StatCard label="Threshold" value={stats.threshold ? `${(stats.threshold*100).toFixed(1)}%` : "15.2%"}     sub="cost-sensitive (FN·5 + FP·1)" />
        <StatCard label="Dataset"   value={((stats.trainSize||0)+(stats.valSize||0)+(stats.testSize||0)).toLocaleString()} sub="rows after cleaning" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>

        {/* Feature Importance */}
        <div style={{
          background: T.white, border: `1px solid ${T.gray200}`,
          borderRadius: 16, padding: 24, boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
        }}>
          <SectionLabel>Top 10 Feature Importances</SectionLabel>
          <div style={{ display: "flex", flexDirection: "column", gap: 11 }}>
            {stats.topFeatures.map((f, i) => (
              <div key={f.name}>
                <div style={{
                  display: "flex", justifyContent: "space-between",
                  fontSize: 12, marginBottom: 5, fontFamily: T.fontSans,
                }}>
                  <span style={{ color: T.gray700, fontWeight: 500 }}>
                    {f.name.replace(/_/g, " ")}
                  </span>
                  <span style={{ color: T.gray400, fontFamily: T.fontMono }}>
                    {(f.imp * 100).toFixed(1)}%
                  </span>
                </div>
                <Bar value={f.imp} max={0.22}
                  color={i < 3 ? T.primary : i < 6 ? T.primaryMid : T.gray300} />
              </div>
            ))}
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>

          {/* Data Split */}
          <div style={{
            background: T.white, border: `1px solid ${T.gray200}`,
            borderRadius: 16, padding: 24, boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
          }}>
            <SectionLabel>3-Way Data Split</SectionLabel>
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {[
                { label: "Train",      pct: 64, n: (stats.trainSize||20421).toLocaleString(), color: T.primary,    desc: "Model training" },
                { label: "Validation", pct: 16, n: (stats.valSize||5106).toLocaleString(),    color: T.primaryMid, desc: "Threshold selection" },
                { label: "Test",       pct: 20, n: (stats.testSize||6382).toLocaleString(),   color: T.gray300,    desc: "Final evaluation only" },
              ].map(s => (
                <div key={s.label}>
                  <div style={{
                    display: "flex", justifyContent: "space-between",
                    fontSize: 12, marginBottom: 5, fontFamily: T.fontSans,
                  }}>
                    <span style={{ color: T.black, fontWeight: 700 }}>{s.label}</span>
                    <span style={{ color: T.gray400 }}>{s.n} · {s.desc}</span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <Bar value={s.pct} max={100} color={s.color} height={8} />
                    <span style={{
                      fontSize: 13, fontWeight: 700, color: s.color,
                      fontFamily: T.fontMono, minWidth: 36,
                    }}>{s.pct}%</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Class Distribution */}
          <div style={{
            background: T.white, border: `1px solid ${T.gray200}`,
            borderRadius: 16, padding: 24, boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
          }}>
            <SectionLabel>Class Distribution</SectionLabel>
            <div style={{ display: "flex", gap: 12 }}>
              {[
                { label: "Repaid",    pct: 78.2, n: "25,473", color: T.primary  },
                { label: "Defaulted", pct: 21.8, n: "7,108",  color: T.rejected },
              ].map(c => (
                <div key={c.label} style={{
                  flex: 1, background: T.bg, borderRadius: 10, padding: 14,
                  border: `1px solid ${T.gray200}`,
                }}>
                  <div style={{ fontSize: 24, fontWeight: 700, color: c.color, fontFamily: T.fontMono }}>{c.pct}%</div>
                  <div style={{ fontSize: 12, color: T.black, fontFamily: T.fontSans, fontWeight: 700 }}>{c.label}</div>
                  <div style={{ fontSize: 11, color: T.gray400, fontFamily: T.fontSans }}>{c.n} samples</div>
                  <div style={{ marginTop: 8 }}>
                    <Bar value={c.pct} max={100} color={c.color} height={5} />
                  </div>
                </div>
              ))}
            </div>
            <p style={{
              fontSize: 12, color: T.gray500, fontFamily: T.fontSans,
              margin: "12px 0 0", background: T.primaryFaint,
              borderRadius: 8, padding: "8px 12px",
              border: `1px solid ${T.primaryBorder}`,
            }}>
              ⓘ 3.6:1 imbalance handled with{" "}
              <code style={{ fontFamily: T.fontMono, fontSize: 11 }}>class_weight='balanced'</code>
            </p>
          </div>

          {/* Model Pipeline */}
          <div style={{
            background: T.white, border: `1px solid ${T.gray200}`,
            borderRadius: 16, padding: 24, boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
          }}>
            <SectionLabel>Model Pipeline</SectionLabel>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {[
                { step: "01", label: "OrdinalEncoder",   detail: "loan_grade A→G" },
                { step: "02", label: "OneHotEncoder",    detail: "ownership, intent, default" },
                { step: "03", label: "StandardScaler",   detail: "all numeric features" },
                { step: "04", label: "SimpleImputer",    detail: "embedded per transformer" },
                { step: "05", label: "GradientBoosting", detail: "n=100, lr=0.1, depth=4" },
              ].map(p => (
                <div key={p.step} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <span style={{
                    fontSize: 10, fontWeight: 700, color: T.primary,
                    fontFamily: T.fontMono, minWidth: 22,
                  }}>{p.step}</span>
                  <div style={{
                    flex: 1, background: T.bg, borderRadius: 7, padding: "7px 12px",
                    border: `1px solid ${T.gray200}`,
                    display: "flex", justifyContent: "space-between", alignItems: "center",
                  }}>
                    <span style={{ fontSize: 12, fontWeight: 700, color: T.black, fontFamily: T.fontSans }}>
                      {p.label}
                    </span>
                    <span style={{ fontSize: 11, color: T.gray400, fontFamily: T.fontMono }}>
                      {p.detail}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Ablation Study */}
      <div style={{ marginBottom: 16 }}>
        <AblationCard ablation={stats.ablation} />
      </div>

      {/* Classification Report */}
      <div style={{
        background: T.white, border: `1px solid ${T.gray200}`,
        borderRadius: 16, padding: 24, boxShadow: "0 1px 6px rgba(15,23,42,0.06)",
      }}>
        <SectionLabel>Classification Report (Test Set · 6,382 samples)</SectionLabel>
        <div style={{
          display: "grid", gridTemplateColumns: "repeat(4,1fr)",
          gap: 12, marginTop: 4,
        }}>
          {[
            { cls: "Repaid",    precision: 0.95, recall: 0.87, f1: 0.91, support: 5015 },
            { cls: "Defaulted", precision: 0.63, recall: 0.83, f1: 0.72, support: 1367 },
          ].map(r => (
            <div key={r.cls} style={{
              gridColumn: "span 2", background: T.bg, borderRadius: 12, padding: 18,
              border: `1px solid ${T.gray200}`,
            }}>
              <div style={{
                fontSize: 13, fontWeight: 800, color: T.black,
                fontFamily: T.fontSans, marginBottom: 14,
              }}>{r.cls}</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 12 }}>
                {[["Precision", r.precision],["Recall", r.recall],["F1", r.f1],["Support", r.support]].map(([l, v]) => (
                  <div key={l}>
                    <div style={{
                      fontSize: 10, color: T.gray400, fontFamily: T.fontSans,
                      textTransform: "uppercase", letterSpacing: "0.06em",
                    }}>{l}</div>
                    <div style={{
                      fontSize: 18, fontWeight: 700, color: T.black, fontFamily: T.fontMono,
                    }}>
                      {typeof v === "number" && v < 2 ? v.toFixed(2) : v.toLocaleString()}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

// ─── App Root ─────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("Application");

  return (
    <div style={{ minHeight: "100vh", background: T.bg, fontFamily: T.fontSans }}>

      {/* Top Nav */}
      <div style={{
        background: "#0a1f18",
        padding: "0 40px",
        position: "sticky", top: 0, zIndex: 100,
        boxShadow: "0 2px 20px rgba(0,0,0,0.2)",
        borderBottom: `2px solid ${T.primary}`,
      }}>
        <div style={{
          maxWidth: 960, margin: "0 auto",
          display: "flex", alignItems: "center", justifyContent: "space-between",
          height: 64,
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{
              fontSize: 16, fontWeight: 700, color: T.white,
              letterSpacing: "-0.01em", fontFamily: T.fontDisplay,
            }}>
              CreditCheck
            </span>
          </div>

          <TabBar active={tab} onChange={setTab} />

          <div style={{ width: 80 }} />
        </div>
      </div>

      {/* Content */}
      <div style={{ maxWidth: 960, margin: "0 auto", padding: "44px 40px 90px" }}>
        {tab === "Application" ? <ApplicationView /> : <DashboardView />}
      </div>
    </div>
  );
}
