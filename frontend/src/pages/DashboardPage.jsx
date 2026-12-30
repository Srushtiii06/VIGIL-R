import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Database,
  FileText,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtInt, fmtNum, fmtPercent } from "../lib/api";
import {
  ChartTooltip,
  EmptyState,
  ErrorBanner,
  LoadingState,
  RiskBar,
  SectionHeader,
  StatCard,
  StatusPill,
} from "../components/ui";

export default function DashboardPage({
  dashboard,
  health,
  investigations,
  loading,
  error,
  settings,
  onRetry,
  onNavigate,
  onSelectDataset,
}) {
  const summaries = dashboard?.dataset_summaries || [];
  const primaryModels = dashboard?.dataset_results || [];

  const totalModels = summaries.length
    ? summaries.reduce((acc, s) => acc + (Number(s.model_count) || 0), 0)
    : dashboard?.model_count || 0;

  const bestOverall = summaries.reduce((best, s) => {
    const val = Number(s.best_roc_auc);
    if (!Number.isFinite(val)) return best;
    if (!best || val > best.score) return { score: val, dataset: s.label, model: s.best_model };
    return best;
  }, null);

  const pendingCount = investigations.filter(
    (item) => String(item.status || "").toLowerCase() === "pending"
  ).length;
  const highRiskCount = investigations.filter(
    (item) => Number(item.risk_percentage) >= settings.highRiskThreshold
  ).length;

  const crossDatasetChart = summaries.map((s) => ({
    dataset: s.label,
    roc: Number(s.best_roc_auc) || 0,
    pr: Number(s.best_pr_auc) || 0,
  }));

  const ieeeChart = primaryModels.map((m) => ({
    name: m.model.replace("LogisticRegression", "LogReg").replace("XGBoost_Ensemble", "XGB Ens."),
    ROC_AUC: Number(m.ROC_AUC) || 0,
    PR_AUC: Number(m.PR_AUC) || 0,
    F1: Number(m.F1) || 0,
  }));

  const statusBreakdown = [
    {
      name: "Pending",
      value: investigations.filter((i) => i.status === "Pending").length,
      color: "#fbbf24",
    },
    {
      name: "Reviewed",
      value: investigations.filter((i) => i.status === "Reviewed").length,
      color: "#34d399",
    },
    {
      name: "Escalated",
      value: investigations.filter((i) => i.status === "Escalated").length,
      color: "#fb7185",
    },
  ];

  const recentInvestigations = investigations.slice(0, 6);

  if (loading && !dashboard) {
    return <LoadingState message="Loading fraud intelligence overview..." />;
  }

  return (
    <div className="page-content">
      <SectionHeader
        title="Security Operations Overview"
        description="Real-time operational snapshot backed by saved evaluation reports, trained ML artifacts, and SQLite investigations."
        actions={
          <>
            <button
              type="button"
              className="btn"
              onClick={() => onNavigate("Transaction Monitoring")}
            >
              <Activity size={15} /> Score Transaction
            </button>
            <button type="button" className="btn btn-primary" onClick={onRetry}>
              <RefreshCw size={14} /> Refresh
            </button>
          </>
        }
      />

      <ErrorBanner message={error} onRetry={onRetry} />

      <div className="stat-grid">
        <StatCard
          icon={<TrendingUp size={17} />}
          label="Peak ROC-AUC"
          value={bestOverall ? bestOverall.score.toFixed(4) : "—"}
          note={
            bestOverall
              ? `${bestOverall.dataset} · ${bestOverall.model}`
              : "Awaiting evaluation CSV"
          }
          accent="cyan"
        />
        <StatCard
          icon={<BrainCircuit size={17} />}
          label="Evaluated Models"
          value={totalModels || "—"}
          note={`Across ${summaries.length || 0} benchmark datasets`}
          accent="emerald"
        />
        <StatCard
          icon={<AlertTriangle size={17} />}
          label="Pending Investigations"
          value={pendingCount}
          note={`${investigations.length} total saved records`}
          accent={pendingCount > 0 ? "amber" : "cyan"}
        />
        <StatCard
          icon={<ShieldAlert size={17} />}
          label="High-Risk Alerts"
          value={highRiskCount}
          note={`Risk score >= ${settings.highRiskThreshold}% threshold`}
          accent={highRiskCount > 0 ? "rose" : "emerald"}
        />
      </div>

      {/* Dataset Benchmark Cards */}
      {summaries.length > 0 && (
        <section>
          <div className="panel-heading" style={{ marginBottom: 10 }}>
            <div>
              <h3>Benchmark Datasets</h3>
              <p>Select any dataset to explore full model evaluations and risk diagnostics.</p>
            </div>
            <span className="panel-tag">TEST-ALL RESULTS</span>
          </div>
          <div className="grid-3">
            {summaries.map((ds) => (
              <button
                key={ds.key}
                type="button"
                className="dataset-card"
                onClick={() => {
                  onSelectDataset(ds.key);
                  onNavigate("Model Performance");
                }}
              >
                <div className="dataset-card-top">
                  <div>
                    <h4>{ds.label}</h4>
                    <span className="field-hint">
                      {fmtInt(ds.rows)} rows · {fmtPercent(ds.fraud_rate, 2)} fraud rate
                    </span>
                  </div>
                  <span className={`panel-tag ${ds.drift_flagged ? "rose" : "emerald"}`}>
                    {ds.drift_flagged ? "Drift Alert" : "Stable"}
                  </span>
                </div>
                <div className="dataset-metrics">
                  <div>
                    <div className="dataset-metric-label">Best ROC</div>
                    <div className="dataset-metric-val text-cyan">
                      {ds.best_roc_auc !== null ? fmtNum(ds.best_roc_auc, 4) : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="dataset-metric-label">Best PR</div>
                    <div className="dataset-metric-val">
                      {ds.best_pr_auc !== null ? fmtNum(ds.best_pr_auc, 4) : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="dataset-metric-label">Max PSI</div>
                    <div className="dataset-metric-val">
                      {ds.max_psi !== null ? fmtNum(ds.max_psi, 3) : "—"}
                    </div>
                  </div>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    fontSize: 11.5,
                    color: "#67d6ff",
                    borderTop: "1px solid #1a2d45",
                    paddingTop: 10,
                  }}
                >
                  <span>Top model: {ds.best_model || "—"}</span>
                  <ArrowRight size={14} />
                </div>
              </button>
            ))}
          </div>
        </section>
      )}

      {/* Charts Row */}
      <div className="grid-2-wide">
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>IEEE-CIS Primary Model Comparison</h3>
              <p>ROC-AUC, PR-AUC, and F1 score on test-all split</p>
            </div>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => onNavigate("Model Performance")}
            >
              Details <ArrowRight size={13} />
            </button>
          </div>
          {ieeeChart.length > 0 ? (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ieeeChart} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                  <XAxis dataKey="name" stroke="#7d92ab" tick={{ fontSize: 11 }} interval={0} />
                  <YAxis domain={[0, 1]} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                  <Tooltip content={<ChartTooltip />} />
                  <Legend wrapperStyle={{ fontSize: 11.5 }} />
                  <Bar dataKey="ROC_AUC" name="ROC-AUC" fill="#38bdf8" radius={[5, 5, 0, 0]} />
                  <Bar dataKey="PR_AUC" name="PR-AUC" fill="#818cf8" radius={[5, 5, 0, 0]} />
                  <Bar dataKey="F1" name="F1 Score" fill="#34d399" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState message="No model comparison data available." />
          )}
        </div>

        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>System Telemetry</h3>
              <p>Live backend health and artifact availability</p>
            </div>
            <ShieldCheck size={19} color={health?.status === "healthy" ? "#34d399" : "#fbbf24"} />
          </div>
          <div className="kv-list">
            <div className="kv-row">
              <span>FastAPI Server</span>
              <strong className={health?.status === "healthy" ? "text-good" : "text-warn"}>
                {health?.status === "healthy" ? "Healthy" : "Disconnected"}
              </strong>
            </div>
            <div className="kv-row">
              <span>PaySim Live Inference</span>
              <strong className={health?.paysim_inference_ready ? "text-good" : "text-warn"}>
                {health?.paysim_inference_ready ? "Model Ready" : "Artifacts Missing"}
              </strong>
            </div>
            <div className="kv-row">
              <span>SQLite Investigations DB</span>
              <strong className={health?.database_available ? "text-good" : "text-warn"}>
                {health?.database_available ? "Connected" : "Unavailable"}
              </strong>
            </div>
            <div className="kv-row">
              <span>Primary Model Artifacts</span>
              <strong className="mono">{health?.models_available?.length ?? "—"} files</strong>
            </div>
            <div className="kv-row">
              <span>Reports Directory</span>
              <strong>{health?.datasets?.ieee?.report_count ?? "—"} IEEE-CIS files</strong>
            </div>
            <div className="kv-row">
              <span>High-Risk Threshold</span>
              <strong className="mono text-cyan">{settings.highRiskThreshold}%</strong>
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, marginTop: 14 }}>
            <button
              type="button"
              className="btn btn-sm"
              style={{ flex: 1 }}
              onClick={() => onNavigate("Reports")}
            >
              <FileText size={13} /> View Reports
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              style={{ flex: 1 }}
              onClick={() => onNavigate("Settings")}
            >
              <Database size={13} /> System Info
            </button>
          </div>
        </div>
      </div>

      {/* Cross-Dataset & Investigation Queue Row */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>Cross-Dataset Best Scores</h3>
              <p>Peak ROC-AUC vs PR-AUC across evaluated benchmarks</p>
            </div>
            <span className="panel-tag">3 DATASETS</span>
          </div>
          {crossDatasetChart.length > 0 ? (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={crossDatasetChart} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                  <XAxis dataKey="dataset" stroke="#7d92ab" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 1]} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                  <Tooltip content={<ChartTooltip />} />
                  <Legend wrapperStyle={{ fontSize: 11.5 }} />
                  <Bar dataKey="roc" name="Best ROC-AUC" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="pr" name="Best PR-AUC" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState message="No cross-dataset summary available." />
          )}
        </div>

        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>Investigation Queue Status</h3>
              <p>Distribution of persisted analyst cases in SQLite</p>
            </div>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => onNavigate("Investigation Centre")}
            >
              Open Queue <ArrowRight size={13} />
            </button>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={statusBreakdown} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                <XAxis dataKey="name" stroke="#7d92ab" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                <Tooltip content={<ChartTooltip formatter={(v) => `${v} cases`} />} />
                <Bar dataKey="value" name="Investigations" radius={[6, 6, 0, 0]}>
                  {statusBreakdown.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Recent Investigations */}
      <div className="panel">
        <div className="panel-heading">
          <div>
            <h3>Recent Investigations</h3>
            <p>Latest transactions scored and persisted in SQLite</p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onNavigate("Investigation Centre")}
          >
            View All ({investigations.length}) <ArrowRight size={13} />
          </button>
        </div>
        {recentInvestigations.length > 0 ? (
          <div className="table-wrap">
            <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Type</th>
                  <th>Amount</th>
                  <th>Sender</th>
                  <th>Receiver</th>
                  <th>Risk Score</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {recentInvestigations.map((item) => (
                  <tr key={item.id}>
                    <td className="mono model-name">#{item.id}</td>
                    <td>{item.transaction_type}</td>
                    <td className="mono">{Number(item.amount).toLocaleString()}</td>
                    <td className="mono">{item.sender_id}</td>
                    <td className="mono">{item.receiver_id}</td>
                    <td>
                      <RiskBar risk={item.risk_percentage} settings={settings} />
                    </td>
                    <td>
                      <StatusPill status={item.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={<Activity size={20} />}
            title="No scored transactions yet"
            message="Use Transaction Monitoring to score a live PaySim transaction and persist it here."
            action={
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => onNavigate("Transaction Monitoring")}
              >
                Go to Transaction Monitoring
              </button>
            }
          />
        )}
      </div>
    </div>
  );
}
