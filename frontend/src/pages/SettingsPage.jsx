import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Database,
  RefreshCw,
  RotateCcw,
  Save,
  Server,
  ShieldCheck,
  Sliders,
  XCircle,
} from "lucide-react";
import {
  apiFetch,
  DATASETS,
  DEFAULT_SETTINGS,
  fmtBytes,
} from "../lib/api";
import {
  ErrorBanner,
  LoadingState,
  SectionHeader,
} from "../components/ui";

export default function SettingsPage({
  settings,
  onSaveSettings,
  health,
  onRefreshHealth,
  onToast,
}) {
  const [draft, setDraft] = useState(settings);
  const [summary, setSummary] = useState(null);
  const [modelInventory, setModelInventory] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [testingApi, setTestingApi] = useState(false);
  const [apiTestResult, setApiTestResult] = useState(null);

  async function loadSystemInfo() {
    setLoading(true);
    setError("");
    try {
      const [sum, ieeeM, paysimM, ulbM] = await Promise.all([
        apiFetch(settings.apiBaseUrl, "/api/pipeline-summary"),
        apiFetch(settings.apiBaseUrl, "/api/models?dataset=ieee"),
        apiFetch(settings.apiBaseUrl, "/api/models?dataset=paysim"),
        apiFetch(settings.apiBaseUrl, "/api/models?dataset=ulb"),
      ]);
      setSummary(sum);
      setModelInventory({ ieee: ieeeM, paysim: paysimM, ulb: ulbM });
    } catch (err) {
      setError(err.message || "Unable to fetch pipeline configuration.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    Promise.all([
      apiFetch(settings.apiBaseUrl, "/api/pipeline-summary"),
      apiFetch(settings.apiBaseUrl, "/api/models?dataset=ieee"),
      apiFetch(settings.apiBaseUrl, "/api/models?dataset=paysim"),
      apiFetch(settings.apiBaseUrl, "/api/models?dataset=ulb"),
    ]).then(
      ([sum, ieeeM, paysimM, ulbM]) => {
        if (!active) return;
        setSummary(sum);
        setModelInventory({ ieee: ieeeM, paysim: paysimM, ulb: ulbM });
        setError("");
        setLoading(false);
      },
      (err) => {
        if (!active) return;
        setError(err.message || "Unable to fetch pipeline configuration.");
        setLoading(false);
      }
    );
    return () => {
      active = false;
    };
  }, [settings.apiBaseUrl]);

  function handleSave(e) {
    e.preventDefault();
    const cleaned = {
      ...draft,
      highRiskThreshold: Number(draft.highRiskThreshold),
      elevatedThreshold: Number(draft.elevatedThreshold),
      moderateThreshold: Number(draft.moderateThreshold),
      rowsPerPage: Number(draft.rowsPerPage),
      apiBaseUrl: (draft.apiBaseUrl || DEFAULT_SETTINGS.apiBaseUrl).trim().replace(/\/+$/, ""),
    };
    if (
      !(
        cleaned.moderateThreshold < cleaned.elevatedThreshold &&
        cleaned.elevatedThreshold < cleaned.highRiskThreshold
      )
    ) {
      onToast?.({
        type: "error",
        message: "Thresholds must satisfy Moderate < Elevated < High.",
      });
      return;
    }
    onSaveSettings(cleaned);
    onToast?.({ type: "success", message: "Workspace preferences saved locally." });
  }

  function handleReset() {
    setDraft({ ...DEFAULT_SETTINGS });
    onSaveSettings({ ...DEFAULT_SETTINGS });
    onToast?.({ type: "success", message: "Settings restored to defaults." });
  }

  async function testConnection() {
    setTestingApi(true);
    setApiTestResult(null);
    const start = performance.now();
    try {
      const res = await apiFetch(draft.apiBaseUrl, "/api/health");
      const ms = Math.round(performance.now() - start);
      setApiTestResult({ ok: true, message: `Connected (${res.status}) in ${ms} ms` });
      onRefreshHealth?.();
    } catch (err) {
      setApiTestResult({ ok: false, message: err.message || "Connection failed" });
    } finally {
      setTestingApi(false);
    }
  }

  const ieeeSummary = summary?.ieee || {};
  const checks = ieeeSummary.methodology_checks || {};
  const packages = ieeeSummary.packages || {};

  return (
    <div className="page-content">
      <SectionHeader
        title="Settings & System Configuration"
        description="Manage local analyst preferences, risk tier thresholds, and inspect read-only pipeline metadata from saved artifacts."
        actions={
          <button type="button" className="btn" onClick={loadSystemInfo}>
            <RefreshCw size={14} /> Refresh Metadata
          </button>
        }
      />

      <div className="grid-2-wide">
        {/* Editable Preferences */}
        <form className="panel" onSubmit={handleSave}>
          <div className="panel-heading">
            <div>
              <h3>Workspace Preferences</h3>
              <p>Persisted in your browser (localStorage) and applied across all pages.</p>
            </div>
            <Sliders size={18} color="#38bdf8" />
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="pref-analyst">Analyst Display Name</label>
              <input
                id="pref-analyst"
                className="input"
                type="text"
                value={draft.analystName}
                onChange={(e) => setDraft({ ...draft, analystName: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="pref-dataset">Default Evaluation Dataset</label>
              <select
                id="pref-dataset"
                className="select"
                value={draft.defaultDataset}
                onChange={(e) => setDraft({ ...draft, defaultDataset: e.target.value })}
              >
                {DATASETS.map((d) => (
                  <option key={d.key} value={d.key}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="pref-mod">Moderate Risk Threshold (%)</label>
              <input
                id="pref-mod"
                className="input mono"
                type="number"
                min="1"
                max="80"
                value={draft.moderateThreshold}
                onChange={(e) => setDraft({ ...draft, moderateThreshold: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="pref-elev">Elevated Risk Threshold (%)</label>
              <input
                id="pref-elev"
                className="input mono"
                type="number"
                min="5"
                max="95"
                value={draft.elevatedThreshold}
                onChange={(e) => setDraft({ ...draft, elevatedThreshold: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="pref-high">High-Risk Alert Threshold (%)</label>
              <input
                id="pref-high"
                className="input mono"
                type="number"
                min="10"
                max="99"
                value={draft.highRiskThreshold}
                onChange={(e) => setDraft({ ...draft, highRiskThreshold: e.target.value })}
              />
              <span className="field-hint">Used for alert counters and risk badges</span>
            </div>

            <div className="field">
              <label htmlFor="pref-density">Table Density</label>
              <select
                id="pref-density"
                className="select"
                value={draft.tableDensity}
                onChange={(e) => setDraft({ ...draft, tableDensity: e.target.value })}
              >
                <option value="comfortable">Comfortable</option>
                <option value="compact">Compact</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="pref-rows">Investigation Rows Per Page</label>
              <select
                id="pref-rows"
                className="select"
                value={draft.rowsPerPage}
                onChange={(e) => setDraft({ ...draft, rowsPerPage: Number(e.target.value) })}
              >
                <option value={10}>10 rows</option>
                <option value={15}>15 rows</option>
                <option value={25}>25 rows</option>
                <option value={50}>50 rows</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="pref-api">Backend API Base URL</label>
              <div style={{ display: "flex", gap: 8 }}>
                <input
                  id="pref-api"
                  className="input mono"
                  style={{ flex: 1 }}
                  type="url"
                  value={draft.apiBaseUrl}
                  onChange={(e) => setDraft({ ...draft, apiBaseUrl: e.target.value })}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={testConnection}
                  disabled={testingApi}
                >
                  {testingApi ? "Testing..." : "Test"}
                </button>
              </div>
              {apiTestResult && (
                <span
                  className="field-hint"
                  style={{ color: apiTestResult.ok ? "#34d399" : "#fb7185" }}
                >
                  {apiTestResult.message}
                </span>
              )}
            </div>
          </div>

          <div style={{ display: "flex", gap: 10, marginTop: 20 }}>
            <button type="submit" className="btn btn-primary">
              <Save size={14} /> Save Preferences
            </button>
            <button type="button" className="btn btn-ghost" onClick={handleReset}>
              <RotateCcw size={14} /> Reset Defaults
            </button>
          </div>
        </form>

        {/* Live Backend Status */}
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>Backend & Runtime Status</h3>
              <p>Read-only diagnostics from FastAPI</p>
            </div>
            <Server size={18} color="#34d399" />
          </div>
          <div className="kv-list">
            <div className="kv-row">
              <span>API Status</span>
              <strong className={health?.status === "healthy" ? "text-good" : "text-danger"}>
                {health?.status || "Unreachable"}
              </strong>
            </div>
            <div className="kv-row">
              <span>SQLite Database</span>
              <strong className={health?.database_available ? "text-good" : "text-warn"}>
                {health?.database_available ? "Available" : "Unavailable"}
              </strong>
            </div>
            <div className="kv-row">
              <span>PaySim Inference</span>
              <strong className={health?.paysim_inference_ready ? "text-good" : "text-warn"}>
                {health?.paysim_inference_ready ? "Ready" : "Missing"}
              </strong>
            </div>
            <div className="kv-row">
              <span>Run Mode</span>
              <strong className="mono">{ieeeSummary.run_mode || "—"}</strong>
            </div>
            <div className="kv-row">
              <span>Python (Pipeline)</span>
              <strong className="mono">
                {ieeeSummary.python ? ieeeSummary.python.split(" ")[0] : "—"}
              </strong>
            </div>
            <div className="kv-row">
              <span>Platform</span>
              <strong className="mono">{ieeeSummary.platform || "—"}</strong>
            </div>
          </div>
        </div>
      </div>

      <ErrorBanner message={error} onRetry={loadSystemInfo} />

      {loading ? (
        <LoadingState message="Loading saved pipeline configuration..." />
      ) : (
        <>
          {/* Methodology Checks */}
          <div className="panel">
            <div className="panel-heading">
              <div>
                <h3>Pipeline Methodology Verification</h3>
                <p>Recorded checks from results/dev/pipeline_summary.json (read-only)</p>
              </div>
              <ShieldCheck size={18} color="#34d399" />
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
              {Object.entries(checks)
                .filter(([, val]) => typeof val === "boolean")
                .map(([key, passed]) => (
                  <span key={key} className={`check-chip ${passed ? "" : "fail"}`}>
                    {passed ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
                    {key.replaceAll("_", " ")}
                  </span>
                ))}
            </div>
          </div>

          {/* Model Artifacts Inventory */}
          <div className="panel">
            <div className="panel-heading">
              <div>
                <h3>Saved Model Artifacts Inventory</h3>
                <p>Trained models currently preserved on disk across all three datasets</p>
              </div>
              <Database size={18} color="#38bdf8" />
            </div>
            <div className="grid-3">
              {DATASETS.map((ds) => {
                const inv = modelInventory[ds.key];
                const files = inv?.files || [];
                return (
                  <div
                    key={ds.key}
                    style={{
                      background: "var(--bg-root)",
                      border: "1px solid var(--border)",
                      borderRadius: 10,
                      padding: 14,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        marginBottom: 10,
                      }}
                    >
                      <strong style={{ fontSize: 13.5 }}>{ds.label}</strong>
                      <span className="panel-tag">{files.length} files</span>
                    </div>
                    <div className="kv-list">
                      {files.map((f) => (
                        <div className="kv-row" key={f.name} style={{ padding: "6px 0", fontSize: 11.5 }}>
                          <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                            {f.name}
                          </span>
                          <strong className="mono text-muted">{fmtBytes(f.size_bytes)}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Recorded Environment Packages */}
          {Object.keys(packages).length > 0 && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Pipeline Environment Packages</h3>
                  <p>Exact versions captured during the saved evaluation run</p>
                </div>
                <Cpu size={18} color="#818cf8" />
              </div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))",
                  gap: 10,
                }}
              >
                {Object.entries(packages).map(([pkg, ver]) => (
                  <div
                    key={pkg}
                    style={{
                      background: "var(--bg-root)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                      padding: "10px 12px",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      fontSize: 12,
                    }}
                  >
                    <span style={{ color: "var(--text-secondary)" }}>{pkg}</span>
                    <strong className="mono text-cyan">{ver}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
