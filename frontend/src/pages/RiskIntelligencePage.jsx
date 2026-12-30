import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  Gauge,
  Search,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, fmtNum } from "../lib/api";
import {
  ChartTooltip,
  DatasetSwitcher,
  EmptyState,
  ErrorBanner,
  LoadingState,
  SectionHeader,
  StatCard,
} from "../components/ui";

export default function RiskIntelligencePage({
  apiBaseUrl,
  dataset,
  onDatasetChange,
  settings,
}) {
  const [riskData, setRiskData] = useState(null);
  const [driftData, setDriftData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("gate_decisions");
  const [search, setSearch] = useState("");
  const [gateFilter, setGateFilter] = useState("All");

  async function fetchAll(ds) {
    setLoading(true);
    setError("");
    try {
      const [risk, drift] = await Promise.all([
        apiFetch(apiBaseUrl, `/api/risk-intelligence?dataset=${ds}`),
        apiFetch(apiBaseUrl, `/api/drift?dataset=${ds}`),
      ]);
      setRiskData(risk);
      setDriftData(drift);
    } catch (err) {
      setError(err.message || "Unable to load risk intelligence reports.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    Promise.all([
      apiFetch(apiBaseUrl, `/api/risk-intelligence?dataset=${dataset}`),
      apiFetch(apiBaseUrl, `/api/drift?dataset=${dataset}`),
    ]).then(
      ([risk, drift]) => {
        if (!active) return;
        setRiskData(risk);
        setDriftData(drift);
        setError("");
        setLoading(false);
      },
      (err) => {
        if (!active) return;
        setError(err.message || "Unable to load risk intelligence reports.");
        setLoading(false);
      }
    );
    return () => {
      active = false;
    };
  }, [dataset, apiBaseUrl]);

  const gateRows = useMemo(() => riskData?.gate_decisions || [], [riskData]);
  const openGates = gateRows.filter((g) => Number(g.g) === 1).length;
  const riskCoverageRows = useMemo(() => riskData?.risk_coverage || [], [riskData]);
  const uncertaintyRows = useMemo(() => riskData?.uncertainty || [], [riskData]);
  const noveltyRows = useMemo(() => riskData?.novelty || [], [riskData]);
  const driftRows = useMemo(() => driftData?.drift_report || [], [driftData]);
  const benignRows = useMemo(() => driftData?.benign_shift || [], [driftData]);
  const budgetRows = useMemo(() => riskData?.review_budget || [], [riskData]);

  // Chart: Risk-Coverage pivoted by coverage
  const riskCoverageChart = useMemo(() => {
    const map = new Map();
    for (const row of riskCoverageRows) {
      const cov = Number(row.coverage);
      if (!map.has(cov)) map.set(cov, { coverage: `${(cov * 100).toFixed(0)}%`, rawCov: cov });
      map.get(cov)[row.signal] = Number(row.selective_error) || 0;
    }
    return Array.from(map.values()).sort((a, b) => a.rawCov - b.rawCov);
  }, [riskCoverageRows]);
  const signals = useMemo(
    () => Array.from(new Set(riskCoverageRows.map((r) => r.signal))).slice(0, 5),
    [riskCoverageRows]
  );

  // Chart: Drift PSI
  const driftChart = driftRows.map((r) => ({
    interval: `Int. ${r.interval}`,
    PSI: Number(r.PSI) || 0,
    fraud_rate: Number(r.fraud_rate) || 0,
    mean_risk: Number(r.mean_risk) || 0,
  }));

  // Chart: Novelty Models
  const noveltyChart = noveltyRows.map((r) => ({
    model: r.novelty_model,
    ROC_AUC: Number(r.ROC_AUC_vs_fraud) || 0,
    PR_AUC: Number(r.PR_AUC_vs_fraud) || 0,
  }));

  // Chart: Uncertainty AUROC on region='all'
  const uncertaintyChart = useMemo(() => {
    const allRows = uncertaintyRows.filter((r) => r.region === "all");
    const bySignal = new Map();
    for (const r of allRows) {
      if (!bySignal.has(r.signal)) {
        bySignal.set(r.signal, { signal: r.signal, AUROC: Number(r.error_detection_AUROC) || 0, AUPRC: Number(r.error_detection_AUPRC) || 0 });
      }
    }
    return Array.from(bySignal.values()).slice(0, 8);
  }, [uncertaintyRows]);

  const maxPsi = driftRows.length
    ? Math.max(...driftRows.map((r) => Number(r.PSI) || 0))
    : null;
  const anyDrift = driftRows.some((r) => String(r.drift_flag).toLowerCase() === "true");

  const lineColors = ["#38bdf8", "#34d399", "#818cf8", "#fbbf24", "#fb7185"];

  const tabs = useMemo(
    () => [
      { id: "gate_decisions", label: "Gate Decisions", rows: gateRows },
      { id: "risk_coverage", label: "Risk Coverage", rows: riskCoverageRows },
      { id: "uncertainty", label: "Uncertainty", rows: uncertaintyRows },
      { id: "novelty", label: "Novelty Models", rows: noveltyRows },
      { id: "drift_report", label: "Drift Report", rows: driftRows },
      { id: "benign_shift", label: "Benign Shift", rows: benignRows },
      { id: "review_budget", label: "Review Budget", rows: budgetRows },
    ],
    [gateRows, riskCoverageRows, uncertaintyRows, noveltyRows, driftRows, benignRows, budgetRows]
  );

  const activeRows = useMemo(() => {
    const current = tabs.find((t) => t.id === activeTab)?.rows || [];
    const q = search.trim().toLowerCase();
    return current.filter((row) => {
      if (activeTab === "gate_decisions" && gateFilter !== "All") {
        const isOpen = Number(row.g) === 1;
        if (gateFilter === "Open" && !isOpen) return false;
        if (gateFilter === "Closed" && isOpen) return false;
      }
      if (!q) return true;
      return Object.values(row).some((v) => String(v).toLowerCase().includes(q));
    });
  }, [tabs, activeTab, search, gateFilter]);

  const columns = activeRows.length > 0 ? Object.keys(activeRows[0]) : [];

  return (
    <div className="page-content">
      <SectionHeader
        title="Risk Intelligence & Robustness"
        description={`Adaptive gating decisions, selective risk-coverage, uncertainty, novelty detectors, and drift monitoring for ${riskData?.dataset_label || dataset.toUpperCase()}.`}
        actions={<DatasetSwitcher value={dataset} onChange={onDatasetChange} />}
      />

      <ErrorBanner message={error} onRetry={() => fetchAll(dataset)} />

      {loading ? (
        <LoadingState message={`Loading ${dataset.toUpperCase()} risk intelligence reports...`} />
      ) : (
        <>
          <div className="stat-grid">
            <StatCard
              icon={<ShieldCheck size={17} />}
              label="Adaptive Gates Open"
              value={`${openGates} / ${gateRows.length}`}
              note="Passed validation & audit criteria"
              accent={openGates > 0 ? "emerald" : "cyan"}
            />
            <StatCard
              icon={<TrendingUp size={17} />}
              label="Max Drift PSI"
              value={maxPsi !== null ? maxPsi.toFixed(4) : "—"}
              note={anyDrift ? "Drift threshold exceeded (0.10)" : "Below drift threshold (0.10)"}
              accent={anyDrift ? "rose" : "emerald"}
            />
            <StatCard
              icon={<BrainCircuit size={17} />}
              label="Novelty Detectors"
              value={noveltyRows.length}
              note="AE, SVDD, Isolation Forest"
              accent="cyan"
            />
            <StatCard
              icon={<Gauge size={17} />}
              label="Uncertainty Signals"
              value={uncertaintyRows.length}
              note="Error detection evaluations"
              accent="amber"
            />
          </div>

          {/* Visual Diagnostics */}
          <div className="grid-2">
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Distribution Drift (PSI by Interval)</h3>
                  <p>Population Stability Index with 0.10 alert reference threshold</p>
                </div>
                <span className={`panel-tag ${anyDrift ? "rose" : "emerald"}`}>
                  {anyDrift ? "ALERT" : "STABLE"}
                </span>
              </div>
              {driftChart.length > 0 ? (
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={driftChart} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                      <XAxis dataKey="interval" stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <Tooltip content={<ChartTooltip />} />
                      <ReferenceLine
                        y={0.1}
                        stroke="#fb7185"
                        strokeDasharray="4 4"
                        label={{ value: "PSI 0.10", fill: "#fb7185", fontSize: 10, position: "insideTopRight" }}
                      />
                      <Bar dataKey="PSI" name="PSI Score" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <EmptyState message="No drift intervals recorded." />
              )}
            </div>

            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Selective Risk-Coverage Curves</h3>
                  <p>Selective error rate vs transaction coverage by uncertainty signal</p>
                </div>
                <Activity size={17} color="#38bdf8" />
              </div>
              {riskCoverageChart.length > 0 ? (
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={riskCoverageChart} margin={{ top: 8, right: 12, left: -8, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                      <XAxis dataKey="coverage" stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(5)} />} />
                      <Legend wrapperStyle={{ fontSize: 10.5 }} />
                      {signals.map((sig, i) => (
                        <Line
                          key={sig}
                          type="monotone"
                          dataKey={sig}
                          name={sig}
                          stroke={lineColors[i % lineColors.length]}
                          strokeWidth={2}
                          dot={{ r: 3 }}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <EmptyState message="No risk-coverage data available." />
              )}
            </div>
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Novelty Detection Performance</h3>
                  <p>Unsupervised anomaly models evaluated against fraud labels</p>
                </div>
              </div>
              {noveltyChart.length > 0 ? (
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={noveltyChart} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                      <XAxis dataKey="model" stroke="#7d92ab" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 1]} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <Tooltip content={<ChartTooltip />} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="ROC_AUC" name="ROC-AUC vs Fraud" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="PR_AUC" name="PR-AUC vs Fraud" fill="#818cf8" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <EmptyState message="No novelty detection report available." />
              )}
            </div>

            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Uncertainty Error Detection (All Region)</h3>
                  <p>AUROC vs AUPRC for predicting model misclassifications</p>
                </div>
              </div>
              {uncertaintyChart.length > 0 ? (
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={uncertaintyChart} margin={{ top: 8, right: 12, left: -10, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                      <XAxis dataKey="signal" stroke="#7d92ab" tick={{ fontSize: 9.5 }} interval={0} angle={-18} textAnchor="end" height={46} />
                      <YAxis domain={[0, 1]} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                      <Tooltip content={<ChartTooltip />} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="AUROC" name="AUROC" fill="#34d399" radius={[5, 5, 0, 0]} />
                      <Bar dataKey="AUPRC" name="AUPRC" fill="#fbbf24" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <EmptyState message="No uncertainty error detection rows available." />
              )}
            </div>
          </div>

          {/* Searchable Tabbed Report Explorer */}
          <div className="panel">
            <div className="tab-bar" style={{ marginBottom: 16 }}>
              {tabs.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
                  onClick={() => {
                    setActiveTab(tab.id);
                    setSearch("");
                    setGateFilter("All");
                  }}
                >
                  {tab.label}
                  <span className="tab-count">{tab.rows.length}</span>
                </button>
              ))}
            </div>

            <div className="toolbar">
              <div className="search-input-wrap">
                <Search size={15} />
                <input
                  type="text"
                  className="input"
                  placeholder="Filter rows across all columns..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>
              {activeTab === "gate_decisions" && (
                <select
                  className="select"
                  value={gateFilter}
                  onChange={(e) => setGateFilter(e.target.value)}
                >
                  <option value="All">All Gate States</option>
                  <option value="Open">Gate Open (g=1)</option>
                  <option value="Closed">Gate Closed (g=0)</option>
                </select>
              )}
              <span className="panel-tag">{activeRows.length} MATCHING</span>
            </div>

            {activeRows.length > 0 ? (
              <div className="table-wrap" style={{ maxHeight: 440 }}>
                <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
                  <thead>
                    <tr>
                      {columns.map((col) => (
                        <th key={col}>{col.replaceAll("_", " ")}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeRows.slice(0, 100).map((row, i) => (
                      <tr key={i}>
                        {columns.map((col) => {
                          const val = row[col];
                          if (activeTab === "gate_decisions" && col === "g") {
                            const isOpen = Number(val) === 1;
                            return (
                              <td key={col}>
                                <span className={`status-pill ${isOpen ? "open" : "closed"}`}>
                                  {isOpen ? "OPEN" : "CLOSED"}
                                </span>
                              </td>
                            );
                          }
                          if (activeTab === "drift_report" && col === "drift_status") {
                            const isHigh = String(row.drift_flag).toLowerCase() === "true";
                            return (
                              <td key={col}>
                                <span className={`status-pill ${isHigh ? "high" : "low"}`}>
                                  {isHigh && <AlertTriangle size={11} />}
                                  {String(val)}
                                </span>
                              </td>
                            );
                          }
                          const isNum =
                            val !== "" &&
                            val !== null &&
                            typeof val === "number" &&
                            !Number.isInteger(val);
                          return (
                            <td key={col} className={typeof val === "number" ? "mono" : ""}>
                              {val === "" || val === null || val === undefined
                                ? "—"
                                : isNum
                                ? fmtNum(val, 5)
                                : String(val)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState message="No rows match the current filter criteria." />
            )}
            {activeRows.length > 100 && (
              <p className="field-hint" style={{ marginTop: 10 }}>
                Showing first 100 of {activeRows.length} rows. Download the full CSV from the Reports page.
              </p>
            )}
          </div>
        </>
      )}
    </div>
  );
}
