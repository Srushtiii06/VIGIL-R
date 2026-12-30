import {
  AlertCircle,
  CheckCircle2,
  Download,
  Inbox,
  Loader2,
  RefreshCw,
  X,
} from "lucide-react";
import { DATASETS, getRiskTier } from "../lib/api";

export function SectionHeader({ title, description, actions }) {
  return (
    <div className="section-header">
      <div>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="section-actions">{actions}</div>}
    </div>
  );
}

export function StatCard({ icon, label, value, note, accent = "cyan" }) {
  const iconCls = accent === "cyan" ? "" : accent;
  return (
    <div className={`panel stat-card accent-${accent}`}>
      <div className="stat-top">
        <span>{label}</span>
        <div className={`stat-icon ${iconCls}`}>{icon}</div>
      </div>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  );
}

export function DatasetSwitcher({ value, onChange }) {
  return (
    <div className="dataset-switcher" role="tablist" aria-label="Select dataset">
      {DATASETS.map((ds) => (
        <button
          key={ds.key}
          type="button"
          role="tab"
          aria-selected={value === ds.key}
          className={`dataset-tab ${value === ds.key ? "active" : ""}`}
          onClick={() => onChange(ds.key)}
          title={ds.description}
        >
          {ds.label}
        </button>
      ))}
    </div>
  );
}

export function LoadingState({ message = "Loading data from backend..." }) {
  return (
    <div className="loading-state">
      <Loader2 size={24} className="spin" color="#38bdf8" />
      <span>{message}</span>
    </div>
  );
}

export function EmptyState({ icon, title, message, action }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">{icon || <Inbox size={20} />}</div>
      {title && <strong style={{ color: "#dce8f6", fontSize: 13.5 }}>{title}</strong>}
      {message && <span>{message}</span>}
      {action}
    </div>
  );
}

export function ErrorBanner({ message, onRetry }) {
  if (!message) return null;
  return (
    <div className="error-banner" role="alert">
      <div className="error-banner-left">
        <AlertCircle size={17} />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button type="button" className="btn btn-sm btn-danger" onClick={onRetry}>
          <RefreshCw size={13} /> Retry
        </button>
      )}
    </div>
  );
}

export function StatusPill({ status }) {
  const norm = String(status || "unknown").toLowerCase();
  return <span className={`status-pill ${norm}`}>{status || "Unknown"}</span>;
}

export function RiskBadge({ risk, settings }) {
  const tier = getRiskTier(risk, settings);
  return <span className={`status-pill ${tier.cls}`}>{tier.label}</span>;
}

export function RiskBar({ risk, settings }) {
  const score = Math.max(0, Math.min(100, Number(risk) || 0));
  const tier = getRiskTier(score, settings);
  return (
    <div className="risk-bar-wrap">
      <div className="risk-bar-track">
        <div
          className="risk-bar-fill"
          style={{ width: `${score}%`, backgroundColor: tier.color }}
        />
      </div>
      <span className="mono" style={{ color: tier.color, fontWeight: 600, fontSize: 11.5 }}>
        {score.toFixed(2)}%
      </span>
    </div>
  );
}

export function ChartTooltip({ active, payload, label, formatter }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="chart-tooltip">
      {label !== undefined && label !== "" && (
        <div className="chart-tooltip-label">{String(label)}</div>
      )}
      {payload.map((entry, idx) => (
        <div className="chart-tooltip-row" key={`${entry.dataKey}-${idx}`}>
          <span>
            <span
              className="chart-tooltip-dot"
              style={{ background: entry.color || "#38bdf8" }}
            />
            {entry.name}
          </span>
          <strong className="mono">
            {formatter ? formatter(entry.value, entry.name) : Number(entry.value).toFixed(4)}
          </strong>
        </div>
      ))}
    </div>
  );
}

export function PlotModal({ plot, onClose }) {
  if (!plot) return null;
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" style={{ maxWidth: 960 }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3>{plot.title}</h3>
            <span className="field-hint mono">{plot.filename}</span>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <a
              href={plot.downloadUrl}
              download={plot.filename}
              className="btn btn-sm"
            >
              <Download size={13} /> Download PNG
            </a>
            <button type="button" className="btn btn-sm btn-ghost" onClick={onClose} aria-label="Close">
              <X size={15} />
            </button>
          </div>
        </div>
        <div className="modal-body" style={{ textAlign: "center" }}>
          <img src={plot.url} alt={plot.title} className="modal-image" />
        </div>
      </div>
    </div>
  );
}

export function Toast({ toast, onDismiss }) {
  if (!toast) return null;
  return (
    <div className={`toast ${toast.type || "info"}`} role="status">
      {toast.type === "error" ? (
        <AlertCircle size={16} />
      ) : (
        <CheckCircle2 size={16} />
      )}
      <span>{toast.message}</span>
      <button
        type="button"
        onClick={onDismiss}
        style={{ background: "transparent", border: 0, color: "inherit", padding: 2, display: "grid" }}
        aria-label="Dismiss notification"
      >
        <X size={14} />
      </button>
    </div>
  );
}
