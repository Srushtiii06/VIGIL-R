
from pathlib import Path
import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
import pandas as pd
import joblib
import numpy as np

from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results" / "dev"
REPORTS_DIR = RESULTS_DIR / "reports"
MODELS_DIR = RESULTS_DIR / "models"
PAYSIM_MODELS_DIR = RESULTS_DIR / "secondary" / "paysim" / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
# Persistent investigation database
DATABASE_PATH = RESULTS_DIR / "vigil_investigations.db"

DATASET_DIRS = {
    "ieee": {
        "label": "IEEE-CIS",
        "root": RESULTS_DIR,
        "reports": RESULTS_DIR / "reports",
        "models": RESULTS_DIR / "models",
        "plots": RESULTS_DIR / "plots",
    },
    "paysim": {
        "label": "PaySim",
        "root": RESULTS_DIR / "secondary" / "paysim",
        "reports": RESULTS_DIR / "secondary" / "paysim" / "reports",
        "models": RESULTS_DIR / "secondary" / "paysim" / "models",
        "plots": RESULTS_DIR / "secondary" / "paysim" / "plots",
    },
    "ulb": {
        "label": "ULB",
        "root": RESULTS_DIR / "secondary" / "ulb",
        "reports": RESULTS_DIR / "secondary" / "ulb" / "reports",
        "models": RESULTS_DIR / "secondary" / "ulb" / "models",
        "plots": RESULTS_DIR / "secondary" / "ulb" / "plots",
    },
}

REPORT_CATEGORIES = {
    "model_comparison.csv": "Model Evaluation",
    "calibration_comparison.csv": "Calibration",
    "delayed_feedback_calibration.csv": "Calibration",
    "feature_importance.csv": "Explainability",
    "shap_faithfulness.csv": "Explainability",
    "shap_stability.csv": "Explainability",
    "gate_decisions.csv": "Risk & Gating",
    "gate_performance_ci.csv": "Risk & Gating",
    "risk_coverage.csv": "Risk & Gating",
    "review_budget_evaluation.csv": "Risk & Gating",
    "uncertainty_error_detection.csv": "Uncertainty & Novelty",
    "novelty_models_test.csv": "Uncertainty & Novelty",
    "drift_report.csv": "Drift & Robustness",
    "benign_shift_stress_test.csv": "Drift & Robustness",
    "dataset_audit.csv": "Dataset & Pipeline",
    "split_summary.csv": "Dataset & Pipeline",
    "benchmarks.csv": "Dataset & Pipeline",
    "tuning_log.csv": "Dataset & Pipeline",
    "reproducibility_manifest.json": "Dataset & Pipeline",
    "fold_indices.npz": "Artifacts",
}


def resolve_dataset(dataset: str):
    key = (dataset or "ieee").strip().lower()
    if key not in DATASET_DIRS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid dataset '{dataset}'. Expected one of: {', '.join(DATASET_DIRS.keys())}.",
        )
    return key, DATASET_DIRS[key]


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS investigations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL,
                step INTEGER NOT NULL,
                sender_id TEXT NOT NULL,
                receiver_id TEXT NOT NULL,
                model TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_percentage REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                analyst_notes TEXT DEFAULT ''
            )
        """)
        connection.commit()


initialize_database()


class PaySimTransaction(BaseModel):
    step: int = Field(ge=1)
    type: str
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1)
    nameDest: str = Field(min_length=1)


app = FastAPI(
    title="VIGIL-R API",
    description="Fraud Detection and Risk Intelligence Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://vigil-r-frontend.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# PaySim model artifacts
_paysim_encoder = None
_paysim_xgb = None


def load_paysim_artifacts():
    global _paysim_encoder, _paysim_xgb

    if _paysim_encoder is None:
        encoder_path = PAYSIM_MODELS_DIR / "TabEncoder.joblib"
        model_path = PAYSIM_MODELS_DIR / "XGBoost.joblib"

        if not encoder_path.exists() or not model_path.exists():
            raise RuntimeError("PaySim model artifacts are missing.")

        _paysim_encoder = joblib.load(encoder_path)
        _paysim_xgb = joblib.load(model_path)

    return _paysim_encoder, _paysim_xgb


# In-memory transaction history
_paysim_history = {
    "nameOrig": {},
    "nameDest": {}
}


def get_history_features(entity, entity_name, step, amount):
    records = _paysim_history[entity].get(entity_name, [])

    if not records:
        return [0, np.nan, np.nan, np.nan]

    previous_count = len(records)
    previous_step, previous_amount = records[-1]

    average_amount = np.mean([r[1] for r in records])

    time_since = (step - previous_step) * 3600
    amount_ratio = amount / max(average_amount, 1e-6)

    return [
        previous_count,
        time_since,
        average_amount,
        amount_ratio
    ]


def update_history(entity, entity_name, step, amount):
    records = _paysim_history[entity].setdefault(entity_name, [])
    records.append((step, amount))


def sanitize_records(df: pd.DataFrame):
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    records = cleaned.to_dict(orient="records")
    for row in records:
        for k, v in list(row.items()):
            if isinstance(v, float) and np.isnan(v):
                row[k] = ""
            elif isinstance(v, (np.floating,)):
                fv = float(v)
                row[k] = "" if (np.isnan(fv) or np.isinf(fv)) else fv
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                row[k] = bool(v)
    return records


def read_csv(filename, reports_dir: Path = REPORTS_DIR):
    path = reports_dir / filename
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return sanitize_records(df)


def read_json(path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_report_category(filename: str) -> str:
    if filename in REPORT_CATEGORIES:
        return REPORT_CATEGORIES[filename]
    if filename.startswith("withheld_cohort_"):
        return "Withheld Cohorts"
    if filename.endswith(".json"):
        return "Dataset & Pipeline"
    return "Other"


def get_investigation_stats():
    try:
        with get_db_connection() as connection:
            rows = connection.execute(
                "SELECT status, risk_percentage FROM investigations"
            ).fetchall()
        total = len(rows)
        pending = sum(1 for r in rows if str(r["status"]).lower() == "pending")
        reviewed = sum(1 for r in rows if str(r["status"]).lower() == "reviewed")
        escalated = sum(1 for r in rows if str(r["status"]).lower() == "escalated")
        high_risk = sum(1 for r in rows if float(r["risk_percentage"] or 0) >= 70.0)
        return {
            "total": total,
            "pending": pending,
            "reviewed": reviewed,
            "escalated": escalated,
            "high_risk": high_risk,
        }
    except Exception:
        return {"total": 0, "pending": 0, "reviewed": 0, "escalated": 0, "high_risk": 0}


@app.get("/")
def home():
    return {
        "project": "VIGIL-R",
        "message": "Fraud Detection API is running",
        "documentation": "/docs"
    }


@app.get("/api/health")
def health():
    datasets_status = {}
    for key, info in DATASET_DIRS.items():
        datasets_status[key] = {
            "label": info["label"],
            "reports_available": info["reports"].exists(),
            "report_count": sum(1 for p in info["reports"].iterdir() if p.is_file()) if info["reports"].exists() else 0,
            "models_count": sum(1 for p in info["models"].iterdir() if p.is_file()) if info["models"].exists() else 0,
            "plots_count": sum(1 for p in info["plots"].iterdir() if p.is_file()) if info["plots"].exists() else 0,
        }

    return {
        "status": "healthy",
        "project": "VIGIL-R",
        "models_available": sorted([
            p.name for p in MODELS_DIR.glob("*")
            if p.is_file()
        ]),
        "reports_available": REPORTS_DIR.exists(),
        "database_available": DATABASE_PATH.exists(),
        "paysim_inference_ready": (PAYSIM_MODELS_DIR / "TabEncoder.joblib").exists() and (PAYSIM_MODELS_DIR / "XGBoost.joblib").exists(),
        "datasets": datasets_status,
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/dashboard")
def dashboard():
    records = read_csv("model_comparison.csv")
    overall = [row for row in records if row.get("region") == "test_all"]

    dataset_summaries = []
    for key, info in DATASET_DIRS.items():
        comp = read_csv("model_comparison.csv", info["reports"])
        test_all = [r for r in comp if r.get("region") == "test_all"]
        audit_rows = read_csv("dataset_audit.csv", info["reports"])
        audit = audit_rows[0] if audit_rows else {}
        drift_rows = read_csv("drift_report.csv", info["reports"])
        best_model = max(test_all, key=lambda r: float(r.get("ROC_AUC") or 0)) if test_all else None
        max_psi = max((float(r.get("PSI") or 0) for r in drift_rows), default=None)
        any_drift = any(str(r.get("drift_flag", "")).lower() == "true" for r in drift_rows)
        dataset_summaries.append({
            "key": key,
            "label": info["label"],
            "model_count": len(test_all),
            "best_model": best_model.get("model") if best_model else None,
            "best_roc_auc": float(best_model.get("ROC_AUC") or 0) if best_model else None,
            "best_pr_auc": max((float(r.get("PR_AUC") or 0) for r in test_all), default=None),
            "rows": audit.get("rows"),
            "fraud_count": audit.get("fraud"),
            "fraud_rate": audit.get("fraud_rate"),
            "features_tree": audit.get("features_tree"),
            "time_span_days": audit.get("time_span_days"),
            "max_psi": max_psi,
            "drift_flagged": any_drift,
            "models": test_all,
        })

    return {
        "project": "VIGIL-R",
        "dataset_results": overall,
        "model_count": len(overall),
        "datasets": ["IEEE-CIS", "PaySim", "ULB"],
        "dataset_summaries": dataset_summaries,
        "investigation_stats": get_investigation_stats(),
        "data_source": "results/dev/reports/model_comparison.csv"
    }


@app.get("/api/models")
def models(dataset: str = Query("ieee")):
    key, info = resolve_dataset(dataset)
    models_dir = info["models"]
    available_files = []
    if models_dir.exists():
        for p in sorted(models_dir.iterdir()):
            if p.is_file():
                available_files.append({
                    "name": p.name,
                    "size_bytes": p.stat().st_size,
                    "type": p.suffix.lower(),
                })

    return {
        "dataset": key,
        "dataset_label": info["label"],
        "available_models": [f["name"] for f in available_files],
        "files": available_files,
        "count": len(available_files),
    }


@app.get("/api/model-performance")
def model_performance(dataset: str = Query("ieee")):
    key, info = resolve_dataset(dataset)
    reports_dir = info["reports"]
    plots_dir = info["plots"]
    plots = sorted([p.name for p in plots_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}]) if plots_dir.exists() else []
    audit_rows = read_csv("dataset_audit.csv", reports_dir)

    return {
        "dataset": key,
        "dataset_label": info["label"],
        "results": read_csv("model_comparison.csv", reports_dir),
        "calibration": read_csv("calibration_comparison.csv", reports_dir),
        "feature_importance": read_csv("feature_importance.csv", reports_dir),
        "dataset_audit": audit_rows[0] if audit_rows else {},
        "split_summary": read_csv("split_summary.csv", reports_dir),
        "delayed_feedback": read_csv("delayed_feedback_calibration.csv", reports_dir),
        "shap_faithfulness": read_csv("shap_faithfulness.csv", reports_dir),
        "shap_stability": read_csv("shap_stability.csv", reports_dir),
        "plots": plots,
    }


@app.get("/api/risk-intelligence")
def risk_intelligence(dataset: str = Query("ieee")):
    key, info = resolve_dataset(dataset)
    reports_dir = info["reports"]
    return {
        "dataset": key,
        "dataset_label": info["label"],
        "gate_decisions": read_csv("gate_decisions.csv", reports_dir),
        "gate_performance_ci": read_csv("gate_performance_ci.csv", reports_dir),
        "risk_coverage": read_csv("risk_coverage.csv", reports_dir),
        "uncertainty": read_csv("uncertainty_error_detection.csv", reports_dir),
        "novelty": read_csv("novelty_models_test.csv", reports_dir),
        "review_budget": read_csv("review_budget_evaluation.csv", reports_dir),
    }


@app.get("/api/drift")
def drift(dataset: str = Query("ieee")):
    key, info = resolve_dataset(dataset)
    reports_dir = info["reports"]
    return {
        "dataset": key,
        "dataset_label": info["label"],
        "drift_report": read_csv("drift_report.csv", reports_dir),
        "benign_shift": read_csv("benign_shift_stress_test.csv", reports_dir),
        "delayed_feedback": read_csv("delayed_feedback_calibration.csv", reports_dir),
    }


@app.get("/api/reports")
def reports(dataset: str = Query("ieee")):
    key, info = resolve_dataset(dataset)
    reports_dir = info["reports"]
    plots_dir = info["plots"]
    files = []

    if reports_dir.exists():
        for path in sorted(reports_dir.iterdir()):
            if path.is_file():
                files.append({
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "type": path.suffix.lower(),
                    "category": get_report_category(path.name),
                    "previewable": path.suffix.lower() in {".csv", ".json"},
                    "modified_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
                })

    plots = []
    if plots_dir.exists():
        for path in sorted(plots_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
                plots.append({
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "type": path.suffix.lower(),
                })

    return {
        "dataset": key,
        "dataset_label": info["label"],
        "reports": files,
        "plots": plots,
    }


@app.get("/api/reports/{filename}/preview")
def preview_report(filename: str, dataset: str = Query("ieee"), limit: int = Query(150, ge=1, le=500)):
    key, info = resolve_dataset(dataset)
    reports_dir = info["reports"].resolve()
    path = (reports_dir / filename).resolve()

    if path.parent != reports_dir or not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
        total_rows = int(len(df))
        rows = sanitize_records(df.head(limit))
        return {
            "dataset": key,
            "name": path.name,
            "format": "csv",
            "columns": list(df.columns),
            "total_rows": total_rows,
            "shown_rows": len(rows),
            "rows": rows,
        }
    if suffix == ".json":
        content = read_json(path)
        return {
            "dataset": key,
            "name": path.name,
            "format": "json",
            "content": content,
        }

    raise HTTPException(status_code=400, detail="Preview is only supported for CSV and JSON reports.")


@app.get("/api/reports/{filename}")
def download_report(filename: str, dataset: str = Query("ieee")):
    _, info = resolve_dataset(dataset)
    reports_dir = info["reports"].resolve()
    path = (reports_dir / filename).resolve()

    if path.parent != reports_dir or not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")

    return FileResponse(path, filename=path.name)


@app.get("/api/plots/{filename}")
def get_plot(filename: str, dataset: str = Query("ieee"), download: bool = Query(False)):
    _, info = resolve_dataset(dataset)
    plots_dir = info["plots"].resolve()
    path = (plots_dir / filename).resolve()

    if path.parent != plots_dir or not path.is_file():
        raise HTTPException(status_code=404, detail="Plot not found")

    if download:
        return FileResponse(path, filename=path.name)
    return FileResponse(path)


@app.get("/api/pipeline-summary")
def pipeline_summary():
    return read_json(RESULTS_DIR / "pipeline_summary.json")


@app.get("/api/investigations/export")
def export_investigations():
    try:
        with get_db_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM investigations ORDER BY id DESC"
            ).fetchall()

        output = io.StringIO()
        columns = [
            "id", "created_at", "transaction_type", "amount", "step",
            "sender_id", "receiver_id", "model", "fraud_probability",
            "risk_percentage", "status", "analyst_notes"
        ]
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))

        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="vigil_r_investigations.csv"'},
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/api/predict/paysim")
def predict_paysim(transaction: PaySimTransaction):
    allowed_types = {"CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"}
    if transaction.type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid transaction type. Expected one of: {', '.join(sorted(allowed_types))}."
        )

    try:
        from src.encoding import TabEncoder  # noqa: F401
        from src.models import pred_xgb

        encoder, model = load_paysim_artifacts()

        step = transaction.step
        amount = transaction.amount

        sender_history = get_history_features(
            "nameOrig", transaction.nameOrig.strip(), step, amount
        )

        receiver_history = get_history_features(
            "nameDest", transaction.nameDest.strip(), step, amount
        )

        features = pd.DataFrame([{
            "type": transaction.type,
            "nameOrig_past_count": sender_history[0],
            "nameOrig_time_since_previous": sender_history[1],
            "nameOrig_past_mean_amount": sender_history[2],
            "nameOrig_amount_ratio": sender_history[3],
            "nameDest_past_count": receiver_history[0],
            "nameDest_time_since_previous": receiver_history[1],
            "nameDest_past_mean_amount": receiver_history[2],
            "nameDest_amount_ratio": receiver_history[3],
            "amount_log": np.log1p(amount)
        }])

        features = features[encoder.cols]

        Xt = encoder.transform_tree(features)

        probability = float(pred_xgb(model, Xt)[0])
        risk_percentage = round(probability * 100, 2)

        update_history("nameOrig", transaction.nameOrig.strip(), step, amount)
        update_history("nameDest", transaction.nameDest.strip(), step, amount)

        with get_db_connection() as connection:
            cursor = connection.execute("""
                INSERT INTO investigations (
                    created_at,
                    transaction_type,
                    amount,
                    step,
                    sender_id,
                    receiver_id,
                    model,
                    fraud_probability,
                    risk_percentage
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now(timezone.utc).isoformat(),
                transaction.type,
                amount,
                step,
                transaction.nameOrig.strip(),
                transaction.nameDest.strip(),
                "PaySim XGBoost",
                probability,
                risk_percentage
            ))

            investigation_id = cursor.lastrowid
            connection.commit()

        return {
            "status": "success",
            "model": "PaySim XGBoost",
            "fraud_probability": round(probability, 6),
            "risk_percentage": risk_percentage,
            "investigation_id": investigation_id,
            "transaction": {
                "type": transaction.type,
                "amount": amount,
                "step": step,
                "nameOrig": transaction.nameOrig.strip(),
                "nameDest": transaction.nameDest.strip(),
            },
            "note": "Model risk score, not a confirmed fraud determination."
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
    
@app.get("/api/investigations")
def get_investigations():
    try:
        with get_db_connection() as connection:
            rows = connection.execute("""
                SELECT *
                FROM investigations
                ORDER BY id DESC
            """).fetchall()

        return {
            "count": len(rows),
            "investigations": [dict(row) for row in rows]
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
class InvestigationUpdate(BaseModel):
    status: str
    analyst_notes: str = ""


@app.patch("/api/investigations/{investigation_id}")
def update_investigation(
    investigation_id: int,
    update: InvestigationUpdate
):
    allowed_statuses = ["Pending", "Reviewed", "Escalated"]

    if update.status not in allowed_statuses:
        raise HTTPException(
            status_code=400,
            detail="Invalid investigation status."
        )

    try:
        with get_db_connection() as connection:
            cursor = connection.execute(
                """
                UPDATE investigations
                SET status = ?, analyst_notes = ?
                WHERE id = ?
                """,
                (
                    update.status,
                    update.analyst_notes,
                    investigation_id
                )
            )

            connection.commit()

            if cursor.rowcount == 0:
                raise HTTPException(
                    status_code=404,
                    detail="Investigation not found."
                )

        return {
            "status": "success",
            "message": "Investigation updated successfully.",
            "investigation_id": investigation_id,
            "updated_status": update.status,
            "analyst_notes": update.analyst_notes,
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))