import { useEffect, useMemo, useState } from "react";
import {
  Database,
  Download,
  Eye,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
  Search,
  X,
} from "lucide-react";
import {
  apiFetch,
  buildApiUrl,
  fmtBytes,
  fmtDate,
  prettyPlotTitle,
} from "../lib/api";
import {
  DatasetSwitcher,
  EmptyState,
  ErrorBanner,
  LoadingState,
  PlotModal,
  SectionHeader,
  StatCard,
} from "../components/ui";

export default function ReportsPage({
  apiBaseUrl,
  dataset,
  onDatasetChange,
  investigationsCount,
}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [activePlot, setActivePlot] = useState(null);

  // Preview state
  const [preview, setPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [previewSearch, setPreviewSearch] = useState("");

  async function fetchReports(ds) {
    setLoading(true);
    setError("");
    try {
      const res = await apiFetch(apiBaseUrl, `/api/reports?dataset=${ds}`);
      setData(res);
    } catch (err) {
      setError(err.message || "Unable to load reports list.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    apiFetch(apiBaseUrl, `/api/reports?dataset=${dataset}`).then(
      (res) => {
        if (!active) return;
        setData(res);
        setError("");
        setCategoryFilter("All");
        setSearch("");
        setLoading(false);
      },
      (err) => {
        if (!active) return;
        setError(err.message || "Unable to load reports list.");
        setLoading(false);
      }
    );
    return () => {
      active = false;
    };
  }, [dataset, apiBaseUrl]);

  async function openPreview(file) {
    setPreview({ name: file.name, format: file.type.replace(".", "") });
    setPreviewLoading(true);
    setPreviewError("");
    setPreviewSearch("");
    try {
      const res = await apiFetch(
        apiBaseUrl,
        `/api/reports/${encodeURIComponent(file.name)}/preview?dataset=${dataset}&limit=150`
      );
      setPreview(res);
    } catch (err) {
      setPreviewError(err.message || "Unable to preview this report.");
    } finally {
      setPreviewLoading(false);
    }
  }

  const reports = useMemo(() => data?.reports || [], [data]);
  const plots = useMemo(() => data?.plots || [], [data]);

  const categories = useMemo(
    () => Array.from(new Set(reports.map((r) => r.category || "Other"))).sort(),
    [reports]
  );

  const filteredReports = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reports.filter((r) => {
      if (categoryFilter !== "All" && r.category !== categoryFilter) return false;
      if (q && !`${r.name} ${r.category}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [reports, search, categoryFilter]);

  const totalSize = reports.reduce((acc, r) => acc + (Number(r.size_bytes) || 0), 0);
  const csvCount = reports.filter((r) => r.type === ".csv").length;

  const previewRows = useMemo(() => {
    if (!preview || preview.format !== "csv" || !preview.rows) return [];
    const q = previewSearch.trim().toLowerCase();
    if (!q) return preview.rows;
    return preview.rows.filter((row) =>
      Object.values(row).some((v) => String(v).toLowerCase().includes(q))
    );
  }, [preview, previewSearch]);

  const invExportUrl = buildApiUrl(apiBaseUrl, "/api/investigations/export");

  function fileIcon(type) {
    if (type === ".csv") return <FileSpreadsheet size={18} color="#34d399" />;
    if (type === ".json") return <FileCode2 size={18} color="#38bdf8" />;
    return <FileText size={18} color="#a4b5cb" />;
  }

  return (
    <div className="page-content">
      <SectionHeader
        title="Reports & Export Centre"
        description={`Browse, preview, and download real evaluation CSVs, JSON manifests, plots, and persisted investigations for ${data?.dataset_label || dataset.toUpperCase()}.`}
        actions={<DatasetSwitcher value={dataset} onChange={onDatasetChange} />}
      />

      <ErrorBanner message={error} onRetry={() => fetchReports(dataset)} />

      {/* Quick Export Banner */}
      <div
        className="panel"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 16,
          flexWrap: "wrap",
          background:
            "linear-gradient(120deg, rgba(14, 165, 233, 0.1), rgba(12, 24, 41, 0.95) 60%)",
          borderColor: "rgba(56, 189, 248, 0.28)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div className="stat-icon">
            <Database size={18} />
          </div>
          <div>
            <h3 style={{ margin: "0 0 3px", fontSize: 14.5 }}>
              Investigations Audit Export (SQLite)
            </h3>
            <p style={{ margin: 0, fontSize: 12, color: "#8ca2bd" }}>
              Download all {investigationsCount} persisted transaction risk assessments and analyst
              notes as CSV.
            </p>
          </div>
        </div>
        <a href={invExportUrl} download="vigil_r_investigations.csv" className="btn btn-primary">
          <Download size={14} /> Download Investigations CSV
        </a>
      </div>

      {loading ? (
        <LoadingState message={`Loading ${dataset.toUpperCase()} report catalog...`} />
      ) : (
        <>
          <div className="stat-grid">
            <StatCard
              icon={<FileText size={17} />}
              label="Report Files"
              value={reports.length}
              note={`${data?.dataset_label || dataset} directory`}
              accent="cyan"
            />
            <StatCard
              icon={<FileSpreadsheet size={17} />}
              label="CSV Reports"
              value={csvCount}
              note="Previewable & downloadable"
              accent="emerald"
            />
            <StatCard
              icon={<ImageIcon size={17} />}
              label="Evaluation Plots"
              value={plots.length}
              note="High-resolution PNG figures"
              accent="cyan"
            />
            <StatCard
              icon={<Database size={17} />}
              label="Total Report Size"
              value={fmtBytes(totalSize)}
              note="Saved evaluation artifacts"
              accent="amber"
            />
          </div>

          <div className="panel">
            <div className="panel-heading">
              <div>
                <h3>Evaluation Report Artifacts</h3>
                <p>Actual files served directly from the backend reports folder.</p>
              </div>
              <span className="panel-tag">{filteredReports.length} FILES</span>
            </div>

            <div className="toolbar">
              <div className="search-input-wrap">
                <Search size={15} />
                <input
                  type="text"
                  className="input"
                  placeholder="Search report filename or category..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>
              <select
                className="select"
                value={categoryFilter}
                onChange={(e) => setCategoryFilter(e.target.value)}
              >
                <option value="All">All Categories</option>
                {categories.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat}
                  </option>
                ))}
              </select>
            </div>

            {filteredReports.length > 0 ? (
              <div className="grid-3">
                {filteredReports.map((file) => {
                  const dlUrl = buildApiUrl(
                    apiBaseUrl,
                    `/api/reports/${encodeURIComponent(file.name)}?dataset=${dataset}`
                  );
                  return (
                    <div className="report-card" key={file.name}>
                      <div className="report-card-head">
                        <div style={{ display: "flex", gap: 10, alignItems: "flex-start", minWidth: 0 }}>
                          {fileIcon(file.type)}
                          <div style={{ minWidth: 0 }}>
                            <div className="report-name">{file.name}</div>
                            <span className="field-hint">{file.category}</span>
                          </div>
                        </div>
                      </div>
                      <div className="report-meta">
                        <span className="panel-tag">{file.type.replace(".", "").toUpperCase()}</span>
                        <span className="mono">{fmtBytes(file.size_bytes)}</span>
                        <span>· {fmtDate(file.modified_at).split(",")[0]}</span>
                      </div>
                      <div className="report-actions">
                        {file.previewable && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ flex: 1 }}
                            onClick={() => openPreview(file)}
                          >
                            <Eye size={13} /> Preview
                          </button>
                        )}
                        <a
                          href={dlUrl}
                          download={file.name}
                          className="btn btn-sm btn-primary"
                          style={{ flex: 1 }}
                        >
                          <Download size={13} /> Download
                        </a>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <EmptyState message="No reports match your search or category filter." />
            )}
          </div>

          <div className="panel">
            <div className="panel-heading">
              <div>
                <h3>Downloadable Evaluation Figures</h3>
                <p>Click any plot to inspect full resolution or download PNG.</p>
              </div>
              <span className="panel-tag">{plots.length} PNGs</span>
            </div>
            {plots.length > 0 ? (
              <div className="plot-grid">
                {plots.map((p) => {
                  const url = buildApiUrl(
                    apiBaseUrl,
                    `/api/plots/${encodeURIComponent(p.name)}?dataset=${dataset}`
                  );
                  const downloadUrl = buildApiUrl(
                    apiBaseUrl,
                    `/api/plots/${encodeURIComponent(p.name)}?dataset=${dataset}&download=true`
                  );
                  const title = prettyPlotTitle(p.name);
                  return (
                    <div className="plot-card" key={p.name}>
                      <img
                        src={url}
                        alt={title}
                        className="plot-thumb"
                        loading="lazy"
                        onClick={() => setActivePlot({ filename: p.name, title, url, downloadUrl })}
                      />
                      <div className="plot-card-footer">
                        <div style={{ minWidth: 0 }}>
                          <div className="plot-card-title">{title}</div>
                          <div className="field-hint mono">{fmtBytes(p.size_bytes)}</div>
                        </div>
                        <a
                          href={downloadUrl}
                          download={p.name}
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
              <EmptyState message="No plots found for this dataset." />
            )}
          </div>
        </>
      )}

      {/* Report Preview Modal */}
      {preview && (
        <div className="modal-backdrop" onClick={() => setPreview(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 className="mono">{preview.name}</h3>
                {preview.format === "csv" && preview.total_rows !== undefined && (
                  <span className="field-hint">
                    Showing {preview.shown_rows} of {preview.total_rows} rows ({data?.dataset_label})
                  </span>
                )}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <a
                  href={buildApiUrl(
                    apiBaseUrl,
                    `/api/reports/${encodeURIComponent(preview.name)}?dataset=${dataset}`
                  )}
                  download={preview.name}
                  className="btn btn-sm btn-primary"
                >
                  <Download size={13} /> Download Full File
                </a>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => setPreview(null)}
                >
                  <X size={15} />
                </button>
              </div>
            </div>
            <div className="modal-body">
              {previewLoading ? (
                <LoadingState message="Loading report preview..." />
              ) : previewError ? (
                <ErrorBanner message={previewError} />
              ) : preview.format === "json" ? (
                <pre className="json-preview">{JSON.stringify(preview.content, null, 2)}</pre>
              ) : preview.format === "csv" ? (
                <>
                  <div className="toolbar">
                    <div className="search-input-wrap">
                      <Search size={15} />
                      <input
                        type="text"
                        className="input"
                        placeholder="Search within preview rows..."
                        value={previewSearch}
                        onChange={(e) => setPreviewSearch(e.target.value)}
                      />
                    </div>
                  </div>
                  {previewRows.length > 0 ? (
                    <div className="table-wrap" style={{ maxHeight: "55vh" }}>
                      <table className="density-compact">
                        <thead>
                          <tr>
                            {preview.columns.map((c) => (
                              <th key={c}>{c}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {previewRows.map((row, idx) => (
                            <tr key={idx}>
                              {preview.columns.map((c) => (
                                <td key={c} className={typeof row[c] === "number" ? "mono" : ""}>
                                  {row[c] === "" || row[c] === null || row[c] === undefined
                                    ? "—"
                                    : typeof row[c] === "number" && !Number.isInteger(row[c])
                                    ? row[c].toFixed(5)
                                    : String(row[c])}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <EmptyState message="No preview rows match your filter." />
                  )}
                </>
              ) : null}
            </div>
          </div>
        </div>
      )}

      <PlotModal plot={activePlot} onClose={() => setActivePlot(null)} />
    </div>
  );
}
