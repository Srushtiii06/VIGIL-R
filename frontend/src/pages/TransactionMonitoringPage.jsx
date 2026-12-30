import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Info,
  Loader2,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";
import { apiFetch, fmtDate, getRiskTier } from "../lib/api";
import {
  EmptyState,
  ErrorBanner,
  RiskBadge,
  RiskBar,
  SectionHeader,
  StatusPill,
} from "../components/ui";

const TX_TYPES = ["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"];

const SAMPLE_INPUTS = [
  {
    label: "Small Payment",
    data: { step: 120, type: "PAYMENT", amount: 85.5, nameOrig: "C1042100", nameDest: "M2041199" },
  },
  {
    label: "Cash-Out Review",
    data: { step: 185, type: "CASH_OUT", amount: 45000, nameOrig: "C8829104", nameDest: "C9928173" },
  },
  {
    label: "Large Transfer",
    data: { step: 240, type: "TRANSFER", amount: 250000, nameOrig: "C5541092", nameDest: "C7712940" },
  },
];

export default function TransactionMonitoringPage({
  apiBaseUrl,
  settings,
  health,
  investigations,
  onScored,
  onNavigate,
  onToast,
}) {
  const [form, setForm] = useState({
    step: 100,
    type: "CASH_OUT",
    amount: 2500,
    nameOrig: "",
    nameDest: "",
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    if (!form.nameOrig.trim() || !form.nameDest.trim()) {
      setError("Both Sender ID and Receiver ID are required.");
      return;
    }

    setSubmitting(true);
    setError("");
    try {
      const payload = {
        step: Number(form.step),
        type: form.type,
        amount: Number(form.amount),
        nameOrig: form.nameOrig.trim(),
        nameDest: form.nameDest.trim(),
      };
      const res = await apiFetch(apiBaseUrl, "/api/predict/paysim", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setResult(res);
      onToast?.({
        type: "success",
        message: `Transaction scored (${res.risk_percentage}%) and saved as Investigation #${res.investigation_id}.`,
      });
      onScored?.();
    } catch (err) {
      setError(err.message || "Prediction request failed.");
      onToast?.({ type: "error", message: err.message || "Prediction request failed." });
    } finally {
      setSubmitting(false);
    }
  }

  function handleReset() {
    setForm({ step: 100, type: "CASH_OUT", amount: 2500, nameOrig: "", nameDest: "" });
    setResult(null);
    setError("");
  }

  const tier = result ? getRiskTier(result.risk_percentage, settings) : null;
  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = result
    ? circumference - (Math.min(100, Math.max(0, result.risk_percentage)) / 100) * circumference
    : circumference;

  const recent = investigations.slice(0, 8);

  return (
    <div className="page-content">
      <SectionHeader
        title="Transaction Risk Scoring"
        description="Submit a PaySim transaction to the live trained XGBoost model. Every scored transaction is automatically persisted to SQLite."
        actions={
          <span className={`panel-tag ${health?.paysim_inference_ready ? "emerald" : "amber"}`}>
            {health?.paysim_inference_ready ? "PAYSIM XGBOOST READY" : "CHECKING MODEL"}
          </span>
        }
      />

      <div className="grid-2-wide">
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>Transaction Input Form</h3>
              <p>Fields feed the PaySim feature encoder (entity history + log amount + type).</p>
            </div>
            <Activity size={18} color="#38bdf8" />
          </div>

          <div className="preset-row">
            <span className="preset-label">Sample inputs (live scored on submit):</span>
            {SAMPLE_INPUTS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => {
                  setForm(p.data);
                  setError("");
                }}
              >
                {p.label}
              </button>
            ))}
          </div>

          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="tx-type">Transaction Type</label>
                <select
                  id="tx-type"
                  className="select"
                  value={form.type}
                  onChange={(e) => setForm({ ...form, type: e.target.value })}
                >
                  {TX_TYPES.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                <span className="field-hint">Categorical PaySim channel</span>
              </div>

              <div className="field">
                <label htmlFor="tx-amount">Transaction Amount</label>
                <input
                  id="tx-amount"
                  className="input mono"
                  type="number"
                  min="0"
                  step="any"
                  required
                  value={form.amount}
                  onChange={(e) => setForm({ ...form, amount: e.target.value })}
                />
                <span className="field-hint">Transformed with log1p before inference</span>
              </div>

              <div className="field">
                <label htmlFor="tx-step">Time Step (Hours)</label>
                <input
                  id="tx-step"
                  className="input mono"
                  type="number"
                  min="1"
                  required
                  value={form.step}
                  onChange={(e) => setForm({ ...form, step: e.target.value })}
                />
                <span className="field-hint">1 step = 1 hour in PaySim timeline</span>
              </div>

              <div className="field">
                <label htmlFor="tx-sender">Sender ID (nameOrig)</label>
                <input
                  id="tx-sender"
                  className="input mono"
                  type="text"
                  required
                  placeholder="e.g. C123456789"
                  value={form.nameOrig}
                  onChange={(e) => setForm({ ...form, nameOrig: e.target.value })}
                />
                <span className="field-hint">Tracks running sender velocity history</span>
              </div>

              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label htmlFor="tx-receiver">Receiver ID (nameDest)</label>
                <input
                  id="tx-receiver"
                  className="input mono"
                  type="text"
                  required
                  placeholder="e.g. M987654321 or C456789123"
                  value={form.nameDest}
                  onChange={(e) => setForm({ ...form, nameDest: e.target.value })}
                />
                <span className="field-hint">
                  Re-submitting an existing sender or receiver updates session behavioral history features.
                </span>
              </div>
            </div>

            {error && (
              <div style={{ marginTop: 14 }}>
                <ErrorBanner message={error} />
              </div>
            )}

            <div style={{ display: "flex", gap: 10, marginTop: 20, flexWrap: "wrap" }}>
              <button type="submit" className="btn btn-primary" disabled={submitting}>
                {submitting ? (
                  <>
                    <Loader2 size={15} className="spin" /> Scoring Transaction...
                  </>
                ) : (
                  <>
                    <BrainCircuit size={15} /> Analyze Transaction
                  </>
                )}
              </button>
              <button type="button" className="btn btn-ghost" onClick={handleReset}>
                <RotateCcw size={14} /> Reset
              </button>
            </div>
          </form>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <div>
              <h3>Live Assessment Output</h3>
              <p>Real model probability & guidance tier</p>
            </div>
            {result && <RiskBadge risk={result.risk_percentage} settings={settings} />}
          </div>

          {result ? (
            <>
              <div className="score-hero">
                <div className="gauge-ring">
                  <svg width="164" height="164" viewBox="0 0 164 164">
                    <circle
                      cx="82"
                      cy="82"
                      r={radius}
                      fill="none"
                      stroke="#14263c"
                      strokeWidth="12"
                    />
                    <circle
                      cx="82"
                      cy="82"
                      r={radius}
                      fill="none"
                      stroke={tier.color}
                      strokeWidth="12"
                      strokeLinecap="round"
                      strokeDasharray={circumference}
                      strokeDashoffset={dashOffset}
                      transform="rotate(-90 82 82)"
                      style={{ transition: "stroke-dashoffset 0.5s ease" }}
                    />
                  </svg>
                  <div className="gauge-center">
                    <span className="gauge-percent" style={{ color: tier.color }}>
                      {result.risk_percentage}%
                    </span>
                    <span className="gauge-sub">{tier.label} Risk</span>
                  </div>
                </div>
              </div>

              <div className="kv-list">
                <div className="kv-row">
                  <span>Investigation Record</span>
                  <strong className="mono text-cyan">#{result.investigation_id}</strong>
                </div>
                <div className="kv-row">
                  <span>Raw Fraud Probability</span>
                  <strong className="mono">{Number(result.fraud_probability).toFixed(6)}</strong>
                </div>
                <div className="kv-row">
                  <span>Scoring Model</span>
                  <strong>{result.model}</strong>
                </div>
                <div className="kv-row">
                  <span>Channel / Step</span>
                  <strong className="mono">
                    {result.transaction.type} · Step {result.transaction.step}
                  </strong>
                </div>
                <div className="kv-row">
                  <span>Amount</span>
                  <strong className="mono">
                    {Number(result.transaction.amount).toLocaleString()}
                  </strong>
                </div>
              </div>

              <div className="disclaimer-box">
                <Info size={16} style={{ flexShrink: 0, marginTop: 1, color: "#38bdf8" }} />
                <span>
                  {result.note} Tier thresholds are configurable in Settings (High &ge;{" "}
                  {settings.highRiskThreshold}%).
                </span>
              </div>

              <button
                type="button"
                className="btn"
                onClick={() => onNavigate("Investigation Centre")}
              >
                Review in Investigation Centre <ArrowRight size={14} />
              </button>
            </>
          ) : (
            <EmptyState
              icon={<ShieldCheck size={22} />}
              title="Ready for Inference"
              message="Fill out the transaction form and click Analyze Transaction to retrieve a live score from the trained PaySim XGBoost artifact."
            />
          )}
        </div>
      </div>

      {/* Model note + recent history */}
      <div className="disclaimer-box">
        <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2, color: "#fbbf24" }} />
        <span>
          <strong>Methodological note:</strong> During VIGIL-R training, balance-leakage columns
          (<code className="mono">isFlaggedFraud</code>, <code className="mono">oldbalanceOrg</code>,{" "}
          <code className="mono">newbalanceOrig</code>, <code className="mono">oldbalanceDest</code>,{" "}
          <code className="mono">newbalanceDest</code>) were intentionally excluded to prevent
          target leakage. Live scores reflect only realistic transaction metadata and historical
          entity behavior.
        </span>
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <h3>Recently Scored Transactions</h3>
            <p>Persisted records from SQLite (most recent first)</p>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => onNavigate("Investigation Centre")}
          >
            Manage All <ArrowRight size={13} />
          </button>
        </div>

        {recent.length > 0 ? (
          <div className="table-wrap">
            <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Timestamp</th>
                  <th>Type</th>
                  <th>Amount</th>
                  <th>Sender</th>
                  <th>Receiver</th>
                  <th>Risk Score</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {recent.map((row) => (
                  <tr key={row.id}>
                    <td className="mono model-name">#{row.id}</td>
                    <td>{fmtDate(row.created_at)}</td>
                    <td>{row.transaction_type}</td>
                    <td className="mono">{Number(row.amount).toLocaleString()}</td>
                    <td className="mono">{row.sender_id}</td>
                    <td className="mono">{row.receiver_id}</td>
                    <td>
                      <RiskBar risk={row.risk_percentage} settings={settings} />
                    </td>
                    <td>
                      <StatusPill status={row.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState message="No transactions have been scored yet." />
        )}
      </div>
    </div>
  );
}
