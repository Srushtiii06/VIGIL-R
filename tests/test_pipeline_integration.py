import json
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.pipeline import run_pipeline


def test_end_to_end_synthetic_ieee_pipeline(tmp_path):
    rng = np.random.default_rng(42)
    n = 1500
    tx_ids = np.arange(1, n + 1)
    dts = np.arange(n) * 1800  # 30 minutes per tx (~31 days)

    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    amt = np.exp(rng.normal(3.5, 0.8, size=n))
    p_fraud = 1.0 / (1.0 + np.exp(-(-2.2 + 1.8 * x1 - 1.4 * x2)))
    fraud = (rng.uniform(size=n) < p_fraud).astype(int)

    # Ensure every chronological split block contains fraud & legit examples
    for start in [0, 900, 960, 1050, 1155, 1200]:
        fraud[start : start + 4] = 1
        fraud[start + 4 : start + 8] = 0

    tx_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "TransactionDT": dts,
            "TransactionAmt": amt,
            "isFraud": fraud,
            "ProductCD": rng.choice(["W", "H", "C"], size=n, p=[0.6, 0.25, 0.15]),
            "card1": rng.integers(1000, 1040, size=n),
            "card2": rng.integers(100, 110, size=n),
            "card3": rng.integers(150, 155, size=n),
            "card5": rng.integers(200, 205, size=n),
            "addr1": rng.integers(10, 20, size=n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n),
            "R_emaildomain": rng.choice(["gmail.com", "outlook.com", None], size=n),
            "V1": x1,
            "V2": x2,
            "V3": rng.normal(size=n),
        }
    )
    id_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "DeviceInfo": rng.choice(["Windows", "iOS", "Android"], size=n),
        }
    )

    tx_path = tmp_path / "train_transaction.csv"
    id_path = tmp_path / "train_identity.csv"
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)

    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        mode="dev",
        datasets=["ieee"],
        ieee_rows=None,
        trees=20,
        cat_iters=20,
        es_rounds=5,
        n_tune=1,
        seeds=[42],
        n_ens=2,
        cohort_n_ens=2,
        mlp_epochs=2,
        ae_epochs=2,
        svdd_epochs=2,
        ae_rows=500,
        if_rows=500,
        if_trees=20,
        mc_passes=3,
        n_boot=50,
        run_cohorts=True,
        cohorts_per_def=1,
        cohort_min_support=10,
        cohort_min_test=3,
        run_delay_experiment=True,
        label_delays=[0, 7],
        refit_days=2,
        run_shap=True,
        shap_rows=50,
        shap_random_draws=10,
        use_gpu=False,
        ieee_tx_path=str(tx_path),
        ieee_id_path=str(id_path),
        output_dir=str(out_dir),
    )

    manifests = run_pipeline(cfg, project_root=tmp_path)
    assert "ieee" in manifests

    reports = out_dir / "reports"
    plots = out_dir / "plots"
    models = out_dir / "models"

    expected_reports = [
        "model_comparison.csv",
        "tuning_log.csv",
        "calibration_comparison.csv",
        "delayed_feedback_calibration.csv",
        "review_budget_evaluation.csv",
        "gate_performance_ci.csv",
        "gate_decisions.csv",
        "uncertainty_error_detection.csv",
        "risk_coverage.csv",
        "novelty_models_test.csv",
        "drift_report.csv",
        "benign_shift_stress_test.csv",
        "feature_importance.csv",
        "shap_faithfulness.csv",
        "shap_stability.csv",
        "benchmarks.csv",
        "split_summary.csv",
        "reproducibility_manifest.json",
    ]
    for fname in expected_reports:
        assert (reports / fname).exists(), f"Missing report: {fname}"

    comp = pd.read_csv(reports / "model_comparison.csv")
    trained_models = set(comp["model"].unique())
    assert {"XGBoost", "LightGBM", "CatBoost", "LogisticRegression", "MLP"}.issubset(trained_models)

    expected_plots = [
        "model_comparison.png",
        "roc_curves.png",
        "pr_curves.png",
        "calibration_curves.png",
        "drift_psi.png",
        "feature_importance.png",
        "recall_at_k.png",
        "risk_coverage.png",
        "delay_calibration.png",
    ]
    for pname in expected_plots:
        assert (plots / pname).exists(), f"Missing plot: {pname}"

    for mname in ["XGBoost.joblib", "LightGBM.joblib", "CatBoost.joblib", "LogisticRegression.joblib", "MLP.pt"]:
        assert (models / mname).exists(), f"Missing saved model: {mname}"

    manifest = json.loads((reports / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    assert manifest["methodology_checks"]["g4_delay_leakage_invariance"] is True
    assert manifest["methodology_checks"]["closed_gate_fallback_verified"] is True
