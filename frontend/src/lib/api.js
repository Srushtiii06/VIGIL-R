export const DEFAULT_API_BASE = "https://vigil-r.onrender.com";

export const DATASETS = [
  { key: "ieee", label: "IEEE-CIS", description: "Primary e-commerce card fraud dataset" },
  { key: "paysim", label: "PaySim", description: "Mobile money synthetic transaction dataset" },
  { key: "ulb", label: "ULB", description: "European credit card fraud benchmark" },
];

export const DEFAULT_SETTINGS = {
  defaultDataset: "ieee",
  highRiskThreshold: 70,
  elevatedThreshold: 40,
  moderateThreshold: 15,
  rowsPerPage: 15,
  tableDensity: "comfortable",
  apiBaseUrl: DEFAULT_API_BASE,
  analystName: "Security Analyst",
};

const SETTINGS_KEY = "vigil_r_settings_v1";

export function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw);
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
      highRiskThreshold: clampNum(parsed.highRiskThreshold, 10, 99, DEFAULT_SETTINGS.highRiskThreshold),
      elevatedThreshold: clampNum(parsed.elevatedThreshold, 5, 95, DEFAULT_SETTINGS.elevatedThreshold),
      moderateThreshold: clampNum(parsed.moderateThreshold, 1, 90, DEFAULT_SETTINGS.moderateThreshold),
      rowsPerPage: [10, 15, 25, 50].includes(Number(parsed.rowsPerPage))
        ? Number(parsed.rowsPerPage)
        : DEFAULT_SETTINGS.rowsPerPage,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota issues
  }
}

function clampNum(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export async function apiFetch(baseUrl, path, options = {}) {
  const cleanBase = (baseUrl || DEFAULT_API_BASE).replace(/\/+$/, "");
  const response = await fetch(`${cleanBase}${path}`, options);
  const contentType = response.headers.get("content-type") || "";
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (contentType.includes("application/json")) {
      try {
        const body = await response.json();
        message = body.detail || body.message || message;
      } catch {
        // Keep default
      }
    }
    throw new Error(message);
  }
  return contentType.includes("application/json") ? response.json() : response.text();
}

export function buildApiUrl(baseUrl, path) {
  const cleanBase = (baseUrl || DEFAULT_API_BASE).replace(/\/+$/, "");
  return `${cleanBase}${path}`;
}

export function fmtNum(value, decimals = 4) {
  if (value === "" || value === null || value === undefined) return "—";
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(decimals) : String(value);
}

export function fmtInt(value) {
  if (value === "" || value === null || value === undefined) return "—";
  const n = Number(value);
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : String(value);
}

export function fmtPercent(value, decimals = 2) {
  if (value === "" || value === null || value === undefined) return "—";
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(decimals)}%` : String(value);
}

export function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  const scaled = n / 1024 ** idx;
  return `${scaled >= 10 || idx === 0 ? scaled.toFixed(0) : scaled.toFixed(1)} ${units[idx]}`;
}

export function fmtDate(value) {
  if (!value) return "—";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString();
}

export function getRiskTier(riskPercentage, settings = DEFAULT_SETTINGS) {
  const score = Number(riskPercentage) || 0;
  if (score >= settings.highRiskThreshold) return { label: "High", cls: "high", color: "#fb7185" };
  if (score >= settings.elevatedThreshold) return { label: "Elevated", cls: "elevated", color: "#fb923c" };
  if (score >= settings.moderateThreshold) return { label: "Moderate", cls: "moderate", color: "#38bdf8" };
  return { label: "Low", cls: "low", color: "#34d399" };
}

export function prettyPlotTitle(filename) {
  return filename
    .replace(/\.[^.]+$/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\bPsi\b/g, "PSI")
    .replace(/\bPr\b/g, "PR")
    .replace(/\bRoc\b/g, "ROC");
}
