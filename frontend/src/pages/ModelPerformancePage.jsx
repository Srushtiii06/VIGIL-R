import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpDown,
  BarChart3,
  BrainCircuit,
  Clock,
  Database,
  Download,
  Image as ImageIcon,
  Search,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  apiFetch,
  buildApiUrl,
  fmtInt,
  fmtNum,
  fmtPercent,
  prettyPlotTitle,
} from "../lib/api";
import {
  ChartTooltip,
  DatasetSwitcher,
  EmptyState,
  ErrorBanner,
  LoadingState,
  PlotModal,
  SectionHeader,
  StatCard,
} from "../components/ui";

export default function ModelPerformancePage({
  apiBaseUrl,
  dataset,
  onDatasetChange,
  settings,
}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [region, setRegion] = useState("test_all");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState("ROC_AUC");
  const [sortDir, setSortDir] = useState("desc");
  const [activeTab, setActiveTab] = useState("overview");
  const [activePlot, setActivePlot] = useState(null);

  async function fetchPerformance(ds) {
    setLoading(true);
    setError("");
    try {
      const res = await apiFetch(apiBaseUrl, `/api/model-performance?dataset=${ds}`);
      setData(res);
      const regions = Array.from(new Set((res.results || []).map((r) => r.region)));
      if (regions.length && !regions.includes("test_all")) {
        setRegion(regions[0]);
      } else {
        setRegion("test_all");
      }
    } catch (err) {
      setError(err.message || "Unable to load model performance report.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    apiFetch(apiBaseUrl, `/api/model-performance?dataset=${dataset}`).then(
      (res) => {
        if (!active) return;
        setData(res);
        setError("");
        const regions = Array.from(new Set((res.results || []).map((r) => r.region)));
        setRegion(regions.length && !regions.includes("test_all") ? regions[0] : "test_all");
        setLoading(false);
      },
      (err) => {
        if (!active) return;
        setError(err.message || "Unable to load model performance report.");
        setLoading(false);
      }
    );
    return () => {
      active = false;
    };
  }, [dataset, apiBaseUrl]);

  const allResults = useMemo(() => data?.results || [], [data]);
  const regions = useMemo(
    () => Array.from(new Set(allResults.map((r) => r.region))),
    [allResults]
  );

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = allResults.filter((r) => {
      if (region !== "all" && r.region !== region) return false;
      if (q && !`${r.model} ${r.region}`.toLowerCase().includes(q)) return false;
      return true;
    });
    return [...list].sort((a, b) => {
      if (sortKey === "model" || sortKey === "region") {
        const av = String(a[sortKey] || "");
        const bv = String(b[sortKey] || "");
        return sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      const av = Number(a[sortKey]) || 0;
      const bv = Number(b[sortKey]) || 0;
      return sortDir === "asc" ? av - bv : bv - av;
    });
  }, [allResults, region, search, sortKey, sortDir]);

  const activeRegionRows = allResults.filter((r) => r.region === (region === "all" ? "test_all" : region));

  const bestRoc = activeRegionRows.length
    ? Math.max(...activeRegionRows.map((m) => Number(m.ROC_AUC) || 0))
    : null;
  const bestPr = activeRegionRows.length
    ? Math.max(...activeRegionRows.map((m) => Number(m.PR_AUC) || 0))
    : null;
  const bestF1 = activeRegionRows.length
    ? Math.max(...activeRegionRows.map((m) => Number(m.F1) || 0))
    : null;
  const lowestBrier = activeRegionRows.length
    ? Math.min(...activeRegionRows.map((m) => Number(m.Brier) || Infinity))
    : null;

  const rankingChart = activeRegionRows.map((m) => ({
    name: m.model.replace("LogisticRegression", "LogReg").replace("XGBoost_Ensemble", "XGB Ens."),
    ROC_AUC: Number(m.ROC_AUC) || 0,
    PR_AUC: Number(m.PR_AUC) || 0,
    F1: Number(m.F1) || 0,
  }));

  const efficiencyChart = activeRegionRows.map((m) => ({
    name: m.model.replace("LogisticRegression", "LogReg").replace("XGBoost_Ensemble", "XGB Ens."),
    fit_s: Number(m.fit_s) || 0,
    infer_ms: Number(m.infer_ms_per_10k) || 0,
  }));

  const topFeatures = (data?.feature_importance || []).slice(0, 15).map((f) => ({
    feature: f.feature,
    shap: Number(f.mean_abs_shap_all_slices) || 0,
  }));

  const calibrationRows = data?.calibration || [];
  const splitRows = data?.split_summary || [];
  const plots = data?.plots || [];
  const audit = data?.dataset_audit || {};

  function toggleSort(key) {
    if (sortKey === key) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir(key === "model" || key === "region" ? "asc" : "desc");
    }
  }

  return (
    <div className="page-content">
      <SectionHeader
        title="Model Performance & Evaluation"
        description={`Actual saved test evaluation metrics for ${data?.dataset_label || dataset.toUpperCase()} — zero synthetic data.`}
        actions={<DatasetSwitcher value={dataset} onChange={onDatasetChange} />}
      />

      <ErrorBanner message={error} onRetry={() => fetchPerformance(dataset)} />

      {loading ? (
        <LoadingState message={`Loading ${dataset.toUpperCase()} evaluation reports...`} />
      ) : (
        <>
          <div className="stat-grid">
            <StatCard
              icon={<TrendingUp size={17} />}
              label="Best ROC-AUC"
              value={bestRoc !== null ? bestRoc.toFixed(4) : "—"}
              note={`Region: ${region === "all" ? "test_all" : region}`}
              accent="cyan"
            />
            <StatCard
              icon={<Activity size={17} />}
              label="Best PR-AUC"
              value={bestPr !== null ? bestPr.toFixed(4) : "—"}
              note="Precision-recall area"
              accent="emerald"
            />
            <StatCard
              icon={<BrainCircuit size={17} />}
              label="Best F1 Score"
              value={bestF1 !== null ? bestF1.toFixed(4) : "—"}
              note="Validation-thresholded F1"
              accent="cyan"
            />
            <StatCard
              icon={<Database size={17} />}
              label="Dataset Sample"
              value={audit.rows ? fmtInt(audit.rows) : "—"}
              note={
                audit.fraud_rate !== undefined
                  ? `${fmtInt(audit.fraud)} fraud (${fmtPercent(audit.fraud_rate, 2)})`
                  : "Rows evaluated"
              }
              accent="amber"
            />
          </div>

          <div className="tab-bar">
            {[
              { id: "overview", label: "Comparison & Latency", icon: BarChart3 },
              { id: "features", label: "SHAP Feature Importance", icon: Sparkles },
              { id: "calibration", label: "Calibration & Splits", icon: Clock },
              { id: "plots", label: "Saved Evaluation Plots", icon: ImageIcon, count: plots.length },
            ].map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  type="button"
                  className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  <Icon size={14} />
                  {tab.label}
                  {tab.count !== undefined && <span className="tab-count">{tab.count}</span>}
                </button>
              );
            })}
          </div>

          {activeTab === "overview" && (
            <>
              <div className="grid-2">
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Discrimination & Ranking Metrics</h3>
                      <p>ROC-AUC, PR-AUC, and F1 ({region === "all" ? "test_all" : region})</p>
                    </div>
                  </div>
                  {rankingChart.length > 0 ? (
                    <div className="chart-box">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={rankingChart} margin={{ top: 8, right: 12, left: -12, bottom: 10 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                          <XAxis dataKey="name" stroke="#7d92ab" tick={{ fontSize: 10.5 }} interval={0} />
                          <YAxis domain={[0, 1]} stroke="#7d92ab" tick={{ fontSize: 11 }} />
                          <Tooltip content={<ChartTooltip />} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="ROC_AUC" name="ROC-AUC" fill="#38bdf8" radius={[5, 5, 0, 0]} />
                          <Bar dataKey="PR_AUC" name="PR-AUC" fill="#818cf8" radius={[5, 5, 0, 0]} />
                          <Bar dataKey="F1" name="F1" fill="#34d399" radius={[5, 5, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <EmptyState message="No metrics available for this region." />
                  )}
                </div>

                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Inference Latency & Training Time</h3>
                      <p>ms per 10,000 transactions vs fit duration (s)</p>
                    </div>
                  </div>
                  {efficiencyChart.length > 0 ? (
                    <div className="chart-box">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={efficiencyChart} margin={{ top: 8, right: 12, left: -8, bottom: 10 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                          <XAxis dataKey="name" stroke="#7d92ab" tick={{ fontSize: 10.5 }} interval={0} />
                          <YAxis stroke="#7d92ab" tick={{ fontSize: 11 }} />
                          <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(2)} />} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="infer_ms" name="Infer ms / 10k" fill="#fbbf24" radius={[5, 5, 0, 0]} />
                          <Bar dataKey="fit_s" name="Fit time (s)" fill="#38bdf8" radius={[5, 5, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <EmptyState message="No latency metrics found." />
                  )}
                </div>
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Complete Model Comparison Table</h3>
                    <p>Click column headers to sort. Best values in the active region are highlighted.</p>
                  </div>
                  <span className="panel-tag">{filteredModels.length} ROWS</span>
                </div>

                <div className="toolbar">
                  <div className="search-input-wrap">
                    <Search size={15} />
                    <input
                      type="text"
                      className="input"
                      placeholder="Search model or region..."
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                    />
                  </div>
                  <select
                    className="select"
                    value={region}
                    onChange={(e) => setRegion(e.target.value)}
                  >
                    <option value="all">All Regions</option>
                    {regions.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                </div>

                {filteredModels.length > 0 ? (
                  <div className="table-wrap">
                    <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
                      <thead>
                        <tr>
                          {[
                            ["model", "Model"],
                            ["region", "Region"],
                            ["ROC_AUC", "ROC-AUC"],
                            ["PR_AUC", "PR-AUC"],
                            ["Precision", "Precision"],
                            ["Recall", "Recall"],
                            ["F1", "F1 Score"],
                            ["Recall_at_primary_budget", "Recall@1%"],
                            ["Brier", "Brier"],
                            ["ECE_fixed", "ECE"],
                            ["infer_ms_per_10k", "Infer ms/10k"],
                          ].map(([key, label]) => (
                            <th key={key} className="sortable" onClick={() => toggleSort(key)}>
                              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                                {label}
                                <ArrowUpDown size={11} opacity={sortKey === key ? 1 : 0.35} />
                              </span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {filteredModels.map((m, idx) => (
                          <tr key={`${m.model}-${m.region}-${idx}`}>
                            <td className="model-name">{m.model}</td>
                            <td className="mono">{m.region}</td>
                            <td className={`mono ${Number(m.ROC_AUC) === bestRoc && region !== "all" ? "best-val" : ""}`}>
                              {fmtNum(m.ROC_AUC, 4)}
                            </td>
                            <td className={`mono ${Number(m.PR_AUC) === bestPr && region !== "all" ? "best-val" : ""}`}>
                              {fmtNum(m.PR_AUC, 4)}
                            </td>
                            <td className="mono">{fmtNum(m.Precision, 4)}</td>
                            <td className="mono">{fmtNum(m.Recall, 4)}</td>
                            <td className={`mono ${Number(m.F1) === bestF1 && region !== "all" ? "best-val" : ""}`}>
                              {fmtNum(m.F1, 4)}
                            </td>
                            <td className="mono">{fmtNum(m.Recall_at_primary_budget, 4)}</td>
                            <td className={`mono ${Number(m.Brier) === lowestBrier && region !== "all" ? "best-val" : ""}`}>
                              {fmtNum(m.Brier, 5)}
                            </td>
                            <td className="mono">{fmtNum(m.ECE_fixed, 5)}</td>
                            <td className="mono">{fmtNum(m.infer_ms_per_10k, 2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <EmptyState message="No models match your search filter." />
                )}
              </div>
            </>
          )}

          {activeTab === "features" && (
            <div className="grid-2-wide">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Top 15 Features by Mean |SHAP|</h3>
                    <p>Aggregated across chronological test slices</p>
                  </div>
                  <span className="panel-tag">EXPLAINABILITY</span>
                </div>
                {topFeatures.length > 0 ? (
                  <div className="chart-box-tall">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={[...topFeatures].reverse()}
                        layout="vertical"
                        margin={{ top: 4, right: 20, left: 28, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a2d45" />
                        <XAxis type="number" stroke="#7d92ab" tick={{ fontSize: 11 }} />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          stroke="#9db1c8"
                          width={120}
                          tick={{ fontSize: 10.5 }}
                        />
                        <Tooltip content={<ChartTooltip formatter={(v) => Number(v).toFixed(5)} />} />
                        <Bar dataKey="shap" name="Mean |SHAP|" fill="#38bdf8" radius={[0, 5, 5, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <EmptyState message="No SHAP feature importance report available." />
                )}
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>SHAP Summary Table</h3>
                    <p>Top 20 ranked features across slices</p>
                  </div>
                </div>
                {data?.feature_importance?.length > 0 ? (
                  <div className="table-wrap" style={{ maxHeight: 360 }}>
                    <table className="density-compact">
                      <thead>
                        <tr>
                          <th>Rank</th>
                          <th>Feature</th>
                          <th>All Slices</th>
                          <th>Slice 1</th>
                          <th>Slice 2</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.feature_importance.slice(0, 20).map((f, i) => (
                          <tr key={`${f.feature}-${i}`}>
                            <td className="mono">{i + 1}</td>
                            <td className="model-name mono">{f.feature}</td>
                            <td className="mono">{fmtNum(f.mean_abs_shap_all_slices, 4)}</td>
                            <td className="mono">{fmtNum(f.mean_abs_shap_slice1, 4)}</td>
                            <td className="mono">{fmtNum(f.mean_abs_shap_slice2, 4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <EmptyState message="No SHAP rows available." />
                )}
              </div>
            </div>
          )}

          {activeTab === "calibration" && (
            <div className="page-content" style={{ paddingTop: 0 }}>
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Probability Calibration Comparison</h3>
                    <p>Uncalibrated vs calibrated probabilities across validation and test regions</p>
                  </div>
                  <span className="panel-tag">{calibrationRows.length} ROWS</span>
                </div>
                {calibrationRows.length > 0 ? (
                  <div className="table-wrap">
                    <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
                      <thead>
                        <tr>
                          <th>Variant</th>
                          <th>Region</th>
                          <th>Brier</th>
                          <th>NLL</th>
                          <th>ECE Fixed</th>
                          <th>ECE Adaptive</th>
                          <th>Mean Prob</th>
                          <th>Fraud Rate</th>
                        </tr>
                      </thead>
                      <tbody>
                        {calibrationRows.map((row, idx) => (
                          <tr key={`${row.variant}-${row.region}-${idx}`}>
                            <td className="model-name">{row.variant}</td>
                            <td className="mono">{row.region}</td>
                            <td className="mono">{fmtNum(row.Brier, 5)}</td>
                            <td className="mono">{fmtNum(row.NLL, 5)}</td>
                            <td className="mono">{fmtNum(row.ECE_fixed, 5)}</td>
                            <td className="mono">{fmtNum(row.ECE_adaptive, 5)}</td>
                            <td className="mono">{fmtNum(row.mean_probability, 5)}</td>
                            <td className="mono">{fmtNum(row.fraud_rate, 5)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <EmptyState message="No calibration comparison report available." />
                )}
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Chronological Data Split Summary</h3>
                    <p>Strict temporal separation of train, calibration, gate, audit, and test splits</p>
                  </div>
                </div>
                {splitRows.length > 0 ? (
                  <div className="table-wrap">
                    <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
                      <thead>
                        <tr>
                          <th>Block</th>
                          <th>Rows</th>
                          <th>Fraud Count</th>
                          <th>Fraud Rate</th>
                          <th>Start Day</th>
                          <th>End Day</th>
                          <th>Intervals</th>
                        </tr>
                      </thead>
                      <tbody>
                        {splitRows.map((row, idx) => (
                          <tr key={`${row.block}-${idx}`}>
                            <td className="model-name">{row.block}</td>
                            <td className="mono">{fmtInt(row.rows)}</td>
                            <td className="mono">{fmtInt(row.fraud)}</td>
                            <td className="mono">{fmtPercent(row.fraud_rate, 3)}</td>
                            <td className="mono">{fmtNum(row.t_start_day, 2)}</td>
                            <td className="mono">{fmtNum(row.t_end_day, 2)}</td>
                            <td className="mono">{row.review_intervals || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <EmptyState message="No split summary available." />
                )}
              </div>
            </div>
          )}

          {activeTab === "plots" && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Saved Evaluation Plots ({data?.dataset_label})</h3>
                  <p>Generated directly by the VIGIL-R training pipeline. Click any plot to zoom.</p>
                </div>
                <span className="panel-tag">{plots.length} PLOTS</span>
              </div>
              {plots.length > 0 ? (
                <div className="plot-grid">
                  {plots.map((filename) => {
                    const url = buildApiUrl(apiBaseUrl, `/api/plots/${encodeURIComponent(filename)}?dataset=${dataset}`);
                    const downloadUrl = buildApiUrl(
                      apiBaseUrl,
                      `/api/plots/${encodeURIComponent(filename)}?dataset=${dataset}&download=true`
                    );
                    const title = prettyPlotTitle(filename);
                    return (
                      <div className="plot-card" key={filename}>
                        <img
                          src={url}
                          alt={title}
                          className="plot-thumb"
                          loading="lazy"
                          onClick={() => setActivePlot({ filename, title, url, downloadUrl })}
                        />
                        <div className="plot-card-footer">
                          <span className="plot-card-title" title={title}>
                            {title}
                          </span>
                          <a
                            href={downloadUrl}
                            download={filename}
                            className="btn btn-sm btn-ghost"
                            title="Download plot"
                          >
                            <Download size={13} />
                          </a>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <EmptyState message="No saved plots found for this dataset." />
              )}
            </div>
          )}
        </>
      )}

      <PlotModal plot={activePlot} onClose={() => setActivePlot(null)} />
    </div>
  );
}
