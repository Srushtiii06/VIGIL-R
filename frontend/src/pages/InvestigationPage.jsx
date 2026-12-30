import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpDown,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Database,
  Download,
  Loader2,
  RefreshCw,
  Save,
  Search,
  ShieldAlert,
  X,
} from "lucide-react";
import { apiFetch, buildApiUrl, fmtDate, getRiskTier } from "../lib/api";
import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  RiskBadge,
  RiskBar,
  SectionHeader,
  StatCard,
  StatusPill,
} from "../components/ui";

export default function InvestigationPage({
  apiBaseUrl,
  investigations,
  loading,
  error,
  settings,
  onReload,
  onToast,
}) {
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("All");
  const [riskFilter, setRiskFilter] = useState("All");
  const [sortKey, setSortKey] = useState("id");
  const [sortDir, setSortDir] = useState("desc");
  const [page, setPage] = useState(1);

  const [selected, setSelected] = useState(null);
  const [editStatus, setEditStatus] = useState("Pending");
  const [editNotes, setEditNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");

  const counts = useMemo(() => {
    const total = investigations.length;
    const pending = investigations.filter((i) => i.status === "Pending").length;
    const reviewed = investigations.filter((i) => i.status === "Reviewed").length;
    const escalated = investigations.filter((i) => i.status === "Escalated").length;
    const highRisk = investigations.filter(
      (i) => Number(i.risk_percentage) >= settings.highRiskThreshold
    ).length;
    return { total, pending, reviewed, escalated, highRisk };
  }, [investigations, settings.highRiskThreshold]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = investigations.filter((item) => {
      const matchesStatus = statusFilter === "All" || item.status === statusFilter;
      const tier = getRiskTier(item.risk_percentage, settings).label;
      const matchesRisk = riskFilter === "All" || tier === riskFilter;
      const matchesSearch =
        !q ||
        String(item.id).includes(q) ||
        String(item.sender_id || "").toLowerCase().includes(q) ||
        String(item.receiver_id || "").toLowerCase().includes(q) ||
        String(item.transaction_type || "").toLowerCase().includes(q) ||
        String(item.analyst_notes || "").toLowerCase().includes(q) ||
        String(item.model || "").toLowerCase().includes(q);
      return matchesStatus && matchesRisk && matchesSearch;
    });

    return [...list].sort((a, b) => {
      if (["id", "amount", "risk_percentage", "step"].includes(sortKey)) {
        const diff = (Number(a[sortKey]) || 0) - (Number(b[sortKey]) || 0);
        return sortDir === "asc" ? diff : -diff;
      }
      const av = String(a[sortKey] || "");
      const bv = String(b[sortKey] || "");
      return sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
    });
  }, [investigations, search, statusFilter, riskFilter, sortKey, sortDir, settings]);

  const rowsPerPage = settings.rowsPerPage || 15;
  const totalPages = Math.max(1, Math.ceil(filtered.length / rowsPerPage));
  const safePage = Math.min(page, totalPages);
  const pageItems = filtered.slice((safePage - 1) * rowsPerPage, safePage * rowsPerPage);

  function selectCase(item) {
    setSelected(item);
    setEditStatus(item.status || "Pending");
    setEditNotes(item.analyst_notes || "");
    setSaveError("");
  }

  function toggleSort(key) {
    if (sortKey === key) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(key);
      setSortDir("desc");
    }
  }

  async function handleSave() {
    if (!selected) return;
    setSaving(true);
    setSaveError("");
    try {
      await apiFetch(apiBaseUrl, `/api/investigations/${selected.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: editStatus, analyst_notes: editNotes }),
      });
      await onReload();
      setSelected((prev) =>
        prev ? { ...prev, status: editStatus, analyst_notes: editNotes } : null
      );
      onToast?.({
        type: "success",
        message: `Investigation #${selected.id} saved (${editStatus}).`,
      });
    } catch (err) {
      setSaveError(err.message || "Unable to save investigation update.");
      onToast?.({ type: "error", message: err.message || "Failed to update investigation." });
    } finally {
      setSaving(false);
    }
  }

  const exportUrl = buildApiUrl(apiBaseUrl, "/api/investigations/export");

  return (
    <div className="page-content">
      <SectionHeader
        title="Investigation Centre"
        description="Search, triage, escalate, and record persistent analyst notes in SQLite."
        actions={
          <>
            <a href={exportUrl} download="vigil_r_investigations.csv" className="btn">
              <Download size={14} /> Export CSV
            </a>
            <button type="button" className="btn btn-primary" onClick={onReload} disabled={loading}>
              <RefreshCw size={14} className={loading ? "spin" : ""} /> Refresh
            </button>
          </>
        }
      />

      <ErrorBanner message={error} onRetry={onReload} />

      <div className="stat-grid-5">
        <StatCard
          icon={<Database size={17} />}
          label="Total Cases"
          value={counts.total}
          note="Saved in SQLite"
          accent="cyan"
        />
        <StatCard
          icon={<AlertTriangle size={17} />}
          label="Pending"
          value={counts.pending}
          note="Awaiting triage"
          accent="amber"
        />
        <StatCard
          icon={<CheckCircle2 size={17} />}
          label="Reviewed"
          value={counts.reviewed}
          note="Analyst cleared/checked"
          accent="emerald"
        />
        <StatCard
          icon={<ShieldAlert size={17} />}
          label="Escalated"
          value={counts.escalated}
          note="Flagged for escalation"
          accent="rose"
        />
        <StatCard
          icon={<ShieldAlert size={17} />}
          label="High Risk"
          value={counts.highRisk}
          note={`Score >= ${settings.highRiskThreshold}%`}
          accent="rose"
        />
      </div>

      <div className={`investigation-split ${selected ? "" : "single"}`}>
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h3>Persisted Case Queue</h3>
              <p>Click any row or Review button to edit status and analyst notes.</p>
            </div>
            <span className="panel-tag">{filtered.length} MATCHING</span>
          </div>

          <div className="toolbar">
            <div className="search-input-wrap">
              <Search size={15} />
              <input
                type="text"
                className="input"
                placeholder="Search ID, sender, receiver, type, or notes..."
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
              />
            </div>
            <select
              className="select"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setPage(1);
              }}
            >
              <option value="All">All Statuses</option>
              <option value="Pending">Pending</option>
              <option value="Reviewed">Reviewed</option>
              <option value="Escalated">Escalated</option>
            </select>
            <select
              className="select"
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(e.target.value);
                setPage(1);
              }}
            >
              <option value="All">All Risk Tiers</option>
              <option value="High">High</option>
              <option value="Elevated">Elevated</option>
              <option value="Moderate">Moderate</option>
              <option value="Low">Low</option>
            </select>
          </div>

          {loading && !investigations.length ? (
            <LoadingState message="Loading investigation records..." />
          ) : pageItems.length > 0 ? (
            <>
              <div className="table-wrap">
                <table className={settings.tableDensity === "compact" ? "density-compact" : ""}>
                  <thead>
                    <tr>
                      {[
                        ["id", "ID"],
                        ["transaction_type", "Type"],
                        ["amount", "Amount"],
                        ["sender_id", "Sender"],
                        ["risk_percentage", "Risk Score"],
                        ["status", "Status"],
                      ].map(([key, label]) => (
                        <th key={key} className="sortable" onClick={() => toggleSort(key)}>
                          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                            {label}
                            <ArrowUpDown size={11} opacity={sortKey === key ? 1 : 0.35} />
                          </span>
                        </th>
                      ))}
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pageItems.map((item) => {
                      const isSel = selected?.id === item.id;
                      return (
                        <tr
                          key={item.id}
                          className={isSel ? "row-selected" : ""}
                          style={{ cursor: "pointer" }}
                          onClick={() => selectCase(item)}
                        >
                          <td className="mono model-name">#{item.id}</td>
                          <td>{item.transaction_type}</td>
                          <td className="mono">{Number(item.amount).toLocaleString()}</td>
                          <td className="mono">{item.sender_id}</td>
                          <td>
                            <RiskBar risk={item.risk_percentage} settings={settings} />
                          </td>
                          <td>
                            <StatusPill status={item.status} />
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={(e) => {
                                e.stopPropagation();
                                selectCase(item);
                              }}
                            >
                              {isSel ? "Editing" : "Review"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="pagination">
                <span>
                  Showing {(safePage - 1) * rowsPerPage + 1}–
                  {Math.min(safePage * rowsPerPage, filtered.length)} of {filtered.length}
                </span>
                <div className="pagination-controls">
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    disabled={safePage <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    <ChevronLeft size={14} /> Prev
                  </button>
                  <span className="mono" style={{ padding: "0 6px" }}>
                    {safePage} / {totalPages}
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    disabled={safePage >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  >
                    Next <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            </>
          ) : (
            <EmptyState
              title="No matching investigations"
              message={
                investigations.length === 0
                  ? "Score a transaction on Transaction Monitoring to create your first case."
                  : "Try clearing your search or status filters."
              }
            />
          )}
        </div>

        {selected && (
          <div className="panel" style={{ position: "sticky", top: 20 }}>
            <div className="panel-heading">
              <div>
                <h3>Case #{selected.id}</h3>
                <p>Created {fmtDate(selected.created_at)}</p>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <RiskBadge risk={selected.risk_percentage} settings={settings} />
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => setSelected(null)}
                  aria-label="Close detail panel"
                >
                  <X size={14} />
                </button>
              </div>
            </div>

            <div className="kv-list">
              <div className="kv-row">
                <span>Transaction Type</span>
                <strong>{selected.transaction_type}</strong>
              </div>
              <div className="kv-row">
                <span>Amount</span>
                <strong className="mono">{Number(selected.amount).toLocaleString()}</strong>
              </div>
              <div className="kv-row">
                <span>Time Step</span>
                <strong className="mono">{selected.step}</strong>
              </div>
              <div className="kv-row">
                <span>Sender ID</span>
                <strong className="mono">{selected.sender_id}</strong>
              </div>
              <div className="kv-row">
                <span>Receiver ID</span>
                <strong className="mono">{selected.receiver_id}</strong>
              </div>
              <div className="kv-row">
                <span>Model</span>
                <strong>{selected.model}</strong>
              </div>
              <div className="kv-row">
                <span>Fraud Probability</span>
                <strong className="mono">{Number(selected.fraud_probability).toFixed(6)}</strong>
              </div>
              <div className="kv-row">
                <span>Risk Percentage</span>
                <RiskBar risk={selected.risk_percentage} settings={settings} />
              </div>
            </div>

            <div className="review-form">
              <h4 style={{ margin: 0, fontSize: 13.5, color: "#f0f6ff" }}>Analyst Review</h4>

              <div className="field">
                <label htmlFor="inv-status">Case Status</label>
                <select
                  id="inv-status"
                  className="select"
                  value={editStatus}
                  onChange={(e) => setEditStatus(e.target.value)}
                >
                  <option value="Pending">Pending</option>
                  <option value="Reviewed">Reviewed</option>
                  <option value="Escalated">Escalated</option>
                </select>
              </div>

              <div className="field">
                <label htmlFor="inv-notes">Analyst Notes</label>
                <textarea
                  id="inv-notes"
                  className="textarea"
                  rows="4"
                  placeholder="Document rationale, verification steps, or escalation findings..."
                  value={editNotes}
                  onChange={(e) => setEditNotes(e.target.value)}
                />
              </div>

              {saveError && <ErrorBanner message={saveError} />}

              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  onClick={handleSave}
                  disabled={saving}
                >
                  {saving ? (
                    <>
                      <Loader2 size={14} className="spin" /> Saving...
                    </>
                  ) : (
                    <>
                      <Save size={14} /> Save Changes
                    </>
                  )}
                </button>
                <button type="button" className="btn btn-ghost" onClick={() => setSelected(null)}>
                  Cancel
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
