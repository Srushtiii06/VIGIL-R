import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bell,
  BrainCircuit,
  FileText,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  X,
} from "lucide-react";
import {
  apiFetch,
  DATASETS,
  loadSettings,
  saveSettings,
} from "./lib/api";
import { Toast } from "./components/ui";
import DashboardPage from "./pages/DashboardPage";
import TransactionMonitoringPage from "./pages/TransactionMonitoringPage";
import ModelPerformancePage from "./pages/ModelPerformancePage";
import RiskIntelligencePage from "./pages/RiskIntelligencePage";
import InvestigationPage from "./pages/InvestigationPage";
import ReportsPage from "./pages/ReportsPage";
import SettingsPage from "./pages/SettingsPage";
import "./App.css";

const NAV_ITEMS = [
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "Transaction Monitoring", icon: Activity },
  { name: "Model Performance", icon: BrainCircuit },
  { name: "Risk Intelligence", icon: AlertTriangle },
  { name: "Investigation Centre", icon: Search },
  { name: "Reports", icon: FileText },
  { name: "Settings", icon: Settings },
];

export default function App() {
  const [settings, setSettings] = useState(() => loadSettings());
  const [page, setPage] = useState("Dashboard");
  const [dataset, setDataset] = useState(() => loadSettings().defaultDataset || "ieee");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [toast, setToast] = useState(null);

  const [health, setHealth] = useState(null);
  const [dashboard, setDashboard] = useState(null);
  const [dashLoading, setDashLoading] = useState(true);
  const [dashError, setDashError] = useState("");

  const [investigations, setInvestigations] = useState([]);
  const [invLoading, setInvLoading] = useState(false);
  const [invError, setInvError] = useState("");
  const toastTimer = useRef(null);

  const apiBaseUrl = settings.apiBaseUrl;

  const showToast = useCallback((nextToast) => {
    setToast(nextToast);
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), 4000);
  }, []);

  const loadCoreData = useCallback(async () => {
    setDashLoading(true);
    setDashError("");
    try {
      const [h, d] = await Promise.all([
        apiFetch(apiBaseUrl, "/api/health"),
        apiFetch(apiBaseUrl, "/api/dashboard"),
      ]);
      setHealth(h);
      setDashboard(d);
    } catch (err) {
      setDashError(
        err.message
          ? `Backend connection error: ${err.message}. Ensure the FastAPI server is running at ${apiBaseUrl}.`
          : "Unable to connect to the backend server."
      );
    } finally {
      setDashLoading(false);
    }
  }, [apiBaseUrl]);

  const loadInvestigations = useCallback(async () => {
    setInvLoading(true);
    setInvError("");
    try {
      const data = await apiFetch(apiBaseUrl, "/api/investigations");
      setInvestigations(Array.isArray(data?.investigations) ? data.investigations : []);
    } catch (err) {
      setInvError(err.message || "Unable to load investigation records.");
    } finally {
      setInvLoading(false);
    }
  }, [apiBaseUrl]);

  const refreshAll = useCallback(async () => {
    await Promise.all([loadCoreData(), loadInvestigations()]);
  }, [loadCoreData, loadInvestigations]);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiFetch(apiBaseUrl, "/api/health"),
      apiFetch(apiBaseUrl, "/api/dashboard"),
    ]).then(
      ([h, d]) => {
        if (!active) return;
        setHealth(h);
        setDashboard(d);
        setDashError("");
        setDashLoading(false);
      },
      (err) => {
        if (!active) return;
        setDashError(
          err.message
            ? `Backend connection error: ${err.message}. Ensure the FastAPI server is running at ${apiBaseUrl}.`
            : "Unable to connect to the backend server."
        );
        setDashLoading(false);
      }
    );

    apiFetch(apiBaseUrl, "/api/investigations").then(
      (data) => {
        if (!active) return;
        setInvestigations(Array.isArray(data?.investigations) ? data.investigations : []);
        setInvError("");
        setInvLoading(false);
      },
      (err) => {
        if (!active) return;
        setInvError(err.message || "Unable to load investigation records.");
        setInvLoading(false);
      }
    );

    return () => {
      active = false;
    };
  }, [apiBaseUrl]);

  function handleSaveSettings(nextSettings) {
    setSettings(nextSettings);
    saveSettings(nextSettings);
  }

  function handleNavigate(targetPage) {
    setPage(targetPage);
    setSidebarOpen(false);
    setNotifOpen(false);
    window.scrollTo({ top: 0, behavior: "auto" });
    if (targetPage === "Investigation Centre") {
      loadInvestigations();
    }
  }

  const pendingCount = useMemo(
    () => investigations.filter((i) => String(i.status || "").toLowerCase() === "pending").length,
    [investigations]
  );

  // Real operational alerts generated strictly from live backend state
  const alerts = useMemo(() => {
    const list = [];
    if (dashError) {
      list.push({
        id: "api-down",
        title: "Backend API Unreachable",
        detail: `Check server at ${apiBaseUrl}`,
        target: "Settings",
        color: "#fb7185",
      });
    }
    const driftedDatasets = (dashboard?.dataset_summaries || []).filter((s) => s.drift_flagged);
    driftedDatasets.forEach((ds) => {
      list.push({
        id: `drift-${ds.key}`,
        title: `Drift Alert on ${ds.label}`,
        detail: `Max PSI ${Number(ds.max_psi).toFixed(4)} exceeded threshold`,
        target: "Risk Intelligence",
        dataset: ds.key,
        color: "#fb923c",
      });
    });
    const highRisk = investigations.filter(
      (i) => Number(i.risk_percentage) >= settings.highRiskThreshold
    );
    if (highRisk.length > 0) {
      list.push({
        id: "high-risk",
        title: `${highRisk.length} High-Risk Investigation(s)`,
        detail: `Score >= ${settings.highRiskThreshold}% threshold`,
        target: "Investigation Centre",
        color: "#fb7185",
      });
    }
    if (pendingCount > 0) {
      list.push({
        id: "pending",
        title: `${pendingCount} Pending Case(s) Awaiting Review`,
        detail: "Open Investigation Centre to triage",
        target: "Investigation Centre",
        color: "#fbbf24",
      });
    }
    return list;
  }, [dashError, apiBaseUrl, dashboard, investigations, pendingCount, settings.highRiskThreshold]);

  const activeDatasetLabel = DATASETS.find((d) => d.key === dataset)?.label || "IEEE-CIS";
  const initials = (settings.analystName || "VR")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0].toUpperCase())
    .join("");

  const apiStatusClass =
    health?.status === "healthy" ? "online" : dashError ? "offline" : "connecting";

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${sidebarOpen ? "open" : ""}`}
        onClick={() => setSidebarOpen(false)}
      />

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={22} />
          </div>
          <div>
            <h2>VIGIL-R</h2>
            <span>RISK INTELLIGENCE</span>
          </div>
          <button
            type="button"
            className="sidebar-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X size={16} />
          </button>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = page === item.name;
            return (
              <button
                key={item.name}
                type="button"
                className={`nav-item ${isActive ? "active" : ""}`}
                onClick={() => handleNavigate(item.name)}
              >
                <Icon size={17} />
                <span>{item.name}</span>
                {item.name === "Investigation Centre" && pendingCount > 0 && (
                  <span className="nav-badge">{pendingCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-meta">
          <div className="sidebar-dataset-card">
            <div className="sidebar-dataset-label">ACTIVE DATASET</div>
            <div className="sidebar-dataset-row">
              <span>{activeDatasetLabel}</span>
              <span className="panel-tag" style={{ padding: "2px 6px", fontSize: 9 }}>
                DEV
              </span>
            </div>
          </div>

          <div className="sidebar-bottom">
            <span className={`status-dot ${apiStatusClass}`} />
            <span>{health?.status === "healthy" ? "System online" : dashError ? "Offline" : "Connecting"}</span>
            <small>v1.0</small>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={19} />
            </button>
            <div>
              <div className="breadcrumb">VIGIL-R / WORKSPACE</div>
              <h1>{page}</h1>
            </div>
          </div>

          <div className="top-actions">
            <div className="api-pill" title={`Connected to ${apiBaseUrl}`}>
              <span className={`status-dot ${apiStatusClass}`} />
              <span className="api-pill-label">
                API {health?.status === "healthy" ? "Healthy" : dashError ? "Offline" : "Connecting"}
              </span>
            </div>

            <button
              type="button"
              className="icon-button"
              onClick={refreshAll}
              title="Refresh live data"
              aria-label="Refresh live data"
            >
              <RefreshCw size={16} className={dashLoading || invLoading ? "spin" : ""} />
            </button>

            <button
              type="button"
              className="icon-button"
              onClick={() => setNotifOpen((o) => !o)}
              title="Operational alerts"
              aria-label="Operational alerts"
            >
              <Bell size={16} />
              {alerts.length > 0 && <span className="icon-dot" />}
            </button>

            {notifOpen && (
              <div className="notif-popover">
                <div className="notif-header">
                  <span>Operational Alerts ({alerts.length})</span>
                  <button
                    type="button"
                    style={{ background: "transparent", border: 0, color: "#8ca2bd", padding: 0 }}
                    onClick={() => setNotifOpen(false)}
                  >
                    <X size={14} />
                  </button>
                </div>
                <div className="notif-list">
                  {alerts.length > 0 ? (
                    alerts.map((a) => (
                      <button
                        key={a.id}
                        type="button"
                        className="notif-item"
                        onClick={() => {
                          if (a.dataset) setDataset(a.dataset);
                          handleNavigate(a.target);
                        }}
                      >
                        <AlertTriangle size={15} color={a.color} style={{ flexShrink: 0, marginTop: 2 }} />
                        <div>
                          <strong>{a.title}</strong>
                          <small>{a.detail}</small>
                        </div>
                      </button>
                    ))
                  ) : (
                    <div style={{ padding: 20, textAlign: "center", fontSize: 12, color: "#6f849e" }}>
                      No active drift or pending case alerts.
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="avatar" title={settings.analystName}>
              {initials || "VR"}
            </div>
          </div>
        </header>

        {page === "Dashboard" && (
          <DashboardPage
            dashboard={dashboard}
            health={health}
            investigations={investigations}
            loading={dashLoading}
            error={dashError}
            settings={settings}
            onRetry={refreshAll}
            onNavigate={handleNavigate}
            onSelectDataset={setDataset}
          />
        )}

        {page === "Transaction Monitoring" && (
          <TransactionMonitoringPage
            apiBaseUrl={apiBaseUrl}
            settings={settings}
            health={health}
            investigations={investigations}
            onScored={loadInvestigations}
            onNavigate={handleNavigate}
            onToast={showToast}
          />
        )}

        {page === "Model Performance" && (
          <ModelPerformancePage
            apiBaseUrl={apiBaseUrl}
            dataset={dataset}
            onDatasetChange={setDataset}
            settings={settings}
          />
        )}

        {page === "Risk Intelligence" && (
          <RiskIntelligencePage
            apiBaseUrl={apiBaseUrl}
            dataset={dataset}
            onDatasetChange={setDataset}
            settings={settings}
          />
        )}

        {page === "Investigation Centre" && (
          <InvestigationPage
            apiBaseUrl={apiBaseUrl}
            investigations={investigations}
            loading={invLoading}
            error={invError}
            settings={settings}
            onReload={loadInvestigations}
            onToast={showToast}
          />
        )}

        {page === "Reports" && (
          <ReportsPage
            apiBaseUrl={apiBaseUrl}
            dataset={dataset}
            onDatasetChange={setDataset}
            investigationsCount={investigations.length}
          />
        )}

        {page === "Settings" && (
          <SettingsPage
            settings={settings}
            onSaveSettings={handleSaveSettings}
            health={health}
            onRefreshHealth={loadCoreData}
            onToast={showToast}
          />
        )}

        <footer>
          VIGIL-R · Intelligent Fraud Monitoring &amp; Risk Intelligence System · FastAPI + React + SQLite
        </footer>
      </main>

      <Toast toast={toast} onDismiss={() => setToast(null)} />
    </div>
  );
}
