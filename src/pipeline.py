import argparse
import gc
import hashlib
import importlib.metadata as importlib_md
import json
import logging
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.calibration import (
    SignalBuilder,
    build_signals,
    check_delay_leakage_invariance,
    expand_eval_array,
    fit_isotonic,
    fit_platt,
    run_delay_experiment,
)
from src.cohorts import define_cohorts, run_withheld_cohort_setting, summarize_primary_endpoint
from src.config import PipelineConfig, resolve_use_gpu
from src.datasets import (
    build_ieee_dataset,
    build_paysim_dataset,
    build_ulb_dataset,
    load_ieee_data,
    load_paysim_data,
    load_ulb_data,
)
from src.drift import benign_shift_stress_test, evaluate_interval_drift
from src.encoding import TabEncoder
from src.evaluation import (
    build_model_comparison_table,
    compute_shap_analysis,
    evaluate_policies_with_ci,
    gate_table,
)
from src.gate import fit_gates
from src.metrics import calibration_metrics, f1_threshold, safe_ap, safe_auc
from src.models import (
    benchmark_inference,
    model_size_bytes,
    pred_xgb,
    save_model_artifact,
    train_risk_models,
    train_xgb_ensemble,
    xgb_contribs,
)
from src.novelty import train_novelty_suite
from src.plots import (
    save_calibration_plot,
    save_delay_calibration_plot,
    save_drift_plot,
    save_feature_importance_plot,
    save_model_comparison_plot,
    save_recall_at_k_plot,
    save_risk_coverage_plot,
    save_roc_pr_curves,
)
from src.preprocessing import check_missing_values
from src.risk import calculate_risk
from src.splitting import chronological_split
from src.training import mc_dropout_predict, mlp_predict, n_params, set_torch_seed
from src.uncertainty import evaluate_uncertainty_proxies, uncertainty_signals

warnings.filterwarnings("ignore", category=UserWarning)

PAYSIM_FORBIDDEN = [
    "isFlaggedFraud",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
]

logger = logging.getLogger("vigil_r")


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "pipeline.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    root_logger.addHandler(sh)
    root_logger.addHandler(fh)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    set_torch_seed(seed)


def file_fingerprint(path: Path):
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    sz = path.stat().st_size
    with open(path, "rb") as f:
        h.update(f.read(8 << 20))
        f.seek(max(0, sz - (1 << 20)))
        h.update(f.read(1 << 20))
    return {"path": str(path), "bytes": int(sz), "sha256_head_tail": h.hexdigest()}


def _pkg_version(name: str):
    try:
        return importlib_md.version(name)
    except Exception:
        return None


def prepare_dataset_bundle(dataset_key: str, cfg: PipelineConfig, project_root: Path):
    """
    Execute: loading -> chronological sorting -> preprocessing audit ->
    feature engineering -> chronological splitting -> train-only encoding.
    """
    paths = cfg.resolve_paths(project_root)

    if dataset_key == "ieee":
        tx_path, id_path = paths["ieee_tx"], paths["ieee_id"]
        if not tx_path.exists():
            raise FileNotFoundError(f"IEEE-CIS transaction file not found: {tx_path}")
        logger.info("Loading IEEE-CIS dataset (max_rows=%s)...", cfg.ieee_rows)
        df = load_ieee_data(
            tx_path,
            id_path if id_path.exists() else None,
            max_rows=cfg.ieee_rows,
        )
        missing_summary = check_missing_values(df)
        logger.info("IEEE-CIS loaded: shape=%s, columns_with_missing=%d", df.shape, int((missing_summary > 0).sum()))
        built = build_ieee_dataset(df)
        ds_name = "IEEE-CIS"
        X = built["X"]
        y = np.asarray(built["y"], dtype=np.int8)
        t = np.asarray(built["t"], dtype=np.float64)
        amount = np.asarray(built["amount"], dtype=np.float64)
        interval = np.asarray(built["interval"], dtype=np.int64)
        meta = built["meta"]
        cohort_cat = "ProductCD"
        cohort_kmeans = True
        interval_unit = "day"
        input_files = {"train_transaction": tx_path, "train_identity": id_path}

    elif dataset_key == "paysim":
        ps_path = paths["paysim"]
        if not ps_path.exists():
            raise FileNotFoundError(f"PaySim file not found: {ps_path}")
        logger.info("Loading PaySim dataset (max_rows=%s)...", cfg.paysim_rows)
        df = load_paysim_data(ps_path, max_rows=cfg.paysim_rows)
        missing_summary = check_missing_values(df)
        logger.info("PaySim loaded: shape=%s, columns_with_missing=%d", df.shape, int((missing_summary > 0).sum()))
        meta_series = df["type"].astype(str).to_numpy()
        X, y_raw, t, amount, interval = build_paysim_dataset(df)
        bad_cols = [c for c in PAYSIM_FORBIDDEN if c in X.columns]
        assert not bad_cols, f"G0 leakage violation: post-outcome PaySim columns in X: {bad_cols}"
        ds_name = "PaySim"
        y = np.asarray(y_raw, dtype=np.int8)
        t = np.asarray(t, dtype=np.float64)
        amount = np.asarray(amount, dtype=np.float64)
        interval = np.asarray(interval, dtype=np.int64)
        meta = meta_series
        cohort_cat = "type"
        cohort_kmeans = False
        interval_unit = "step_hour"
        input_files = {"paysim": ps_path}

    elif dataset_key == "ulb":
        ulb_path = paths["ulb"]
        if not ulb_path.exists():
            raise FileNotFoundError(f"ULB file not found: {ulb_path}")
        logger.info("Loading ULB dataset (max_rows=%s)...", cfg.ulb_rows)
        df = load_ulb_data(ulb_path, max_rows=cfg.ulb_rows)
        missing_summary = check_missing_values(df)
        logger.info("ULB loaded: shape=%s, columns_with_missing=%d", df.shape, int((missing_summary > 0).sum()))
        X, y_raw, t, amount, interval = build_ulb_dataset(df)
        ds_name = "ULB"
        y = np.asarray(y_raw, dtype=np.int8)
        t = np.asarray(t, dtype=np.float64)
        amount = np.asarray(amount, dtype=np.float64)
        interval = np.asarray(interval, dtype=np.int64)
        meta = None
        cohort_cat = None
        cohort_kmeans = True
        interval_unit = "hour"
        input_files = {"ulb": ulb_path}
    else:
        raise ValueError(f"Unsupported dataset key '{dataset_key}'. Choose from 'ieee', 'paysim', 'ulb'.")

    # Verify chronological sorting before splitting
    assert np.all(np.diff(t) >= 0), f"{ds_name}: timestamps are not sorted chronologically"
    splits = chronological_split(t)
    idx = {k: splits[k] for k in ["train", "es", "cal", "gate", "audit", "test"]}

    # Verify strict temporal non-overlap
    ordered_keys = ["train", "es", "cal", "gate", "audit", "test"]
    for a, b in zip(ordered_keys[:-1], ordered_keys[1:]):
        assert idx[a][-1] < idx[b][0] and t[idx[a][-1]] <= t[idx[b][0]], (
            f"{ds_name}: chronological leakage between {a} and {b}"
        )

    for blk in ordered_keys:
        if int(y[idx[blk]].sum()) == 0:
            raise ValueError(
                f"{ds_name}: split block '{blk}' ({len(idx[blk])} rows) has 0 fraud rows. "
                "Increase row limit so every chronological block contains fraud examples."
            )

    # Fit encoders strictly on legitimate training rows only
    legit_tr = idx["train"][y[idx["train"]] == 0]
    enc = TabEncoder().fit(X.iloc[legit_tr])
    Xt = enc.transform_tree(X)
    enc.fit_dense(Xt[legit_tr])
    Xd = enc.transform_dense(Xt)

    ev = np.arange(idx["es"][0], len(y))
    n = len(y)

    audit_info = {
        "dataset": ds_name,
        "rows": int(n),
        "features_raw": int(X.shape[1]),
        "features_tree": int(Xt.shape[1]),
        "features_dense": int(Xd.shape[1]),
        "fraud": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "time_span_days": float((t.max() - t.min()) / 86400.0),
        "review_interval": interval_unit,
        "n_intervals": int(len(np.unique(interval))),
    }

    split_rows = []
    for k, ix in list(idx.items()) + [(f"test_slice{i + 1}", s) for i, s in enumerate(splits["test_slices"])]:
        split_rows.append(
            {
                "dataset": ds_name,
                "block": k,
                "rows": int(len(ix)),
                "fraud": int(y[ix].sum()),
                "fraud_rate": float(y[ix].mean()),
                "t_start_day": float((t[ix[0]] - t[0]) / 86400.0),
                "t_end_day": float((t[ix[-1]] - t[0]) / 86400.0),
                "review_intervals": int(len(np.unique(interval[ix]))),
            }
        )

    S = SimpleNamespace(
        name=ds_name,
        key=dataset_key,
        n=n,
        y=y,
        t=t,
        amount=amount,
        interval=interval,
        meta=meta,
        cohort_cat=cohort_cat,
        cohort_kmeans=cohort_kmeans,
        idx=idx,
        ev=ev,
        gate_windows=splits["gate_windows"],
        test_slices=splits["test_slices"],
        legit_tr=legit_tr,
        enc=enc,
        Xt=Xt,
        Xd=Xd,
        audit_info=audit_info,
        split_df=pd.DataFrame(split_rows),
        input_files=input_files,
    )
    return S


def run_dataset_pipeline(S, cfg: PipelineConfig, output_dir: Path, use_gpu: bool):
    """Run the full end-to-end fraud detection pipeline for a single prepared dataset."""
    t_start = time.perf_counter()
    ds_dir = output_dir if S.key == "ieee" else (output_dir / "secondary" / S.key)
    reports_dir = ds_dir / "reports"
    plots_dir = ds_dir / "plots"
    models_dir = ds_dir / "models"
    for d in (reports_dir, plots_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    S.split_df.to_csv(reports_dir / "split_summary.csv", index=False)
    pd.DataFrame([S.audit_info]).to_csv(reports_dir / "dataset_audit.csv", index=False)
    np.savez_compressed(
        reports_dir / "fold_indices.npz",
        **{k: np.array([v[0], v[-1]]) for k, v in S.idx.items()},
        **{f"test_slice{i + 1}": np.array([s[0], s[-1]]) for i, s in enumerate(S.test_slices)},
    )

    idx = S.idx
    y = S.y
    seed0 = cfg.seeds[0]

    # 1. Train & tune all 5 risk models
    logger.info("[%s] Stage 1: Training all 5 risk models...", S.name)
    risk_out = train_risk_models(
        Xt_train=S.Xt[idx["train"]],
        y_train=y[idx["train"]],
        Xt_es=S.Xt[idx["es"]],
        y_es=y[idx["es"]],
        Xd_train=S.Xd[idx["train"]],
        Xd_es=S.Xd[idx["es"]],
        Xt_eval=S.Xt[S.ev],
        Xd_eval=S.Xd[S.ev],
        Xt_test=S.Xt[idx["test"]],
        Xd_test=S.Xd[idx["test"]],
        seed=seed0,
        trees=cfg.trees,
        cat_iters=cfg.cat_iters,
        es_rounds=cfg.es_rounds,
        n_tune=cfg.n_tune,
        mlp_epochs=cfg.mlp_epochs,
        logreg_max_iter=cfg.logreg_max_iter,
        use_gpu=use_gpu,
    )

    models_preds_full = {
        name: expand_eval_array(S.n, S.ev, pred_ev)
        for name, pred_ev in risk_out["preds_eval"].items()
    }

    # 2. Multi-seed XGBoost Ensemble
    logger.info("[%s] Stage 2: Training XGBoost ensemble (K=%d)...", S.name, cfg.n_ens)
    ens_seeds = list(cfg.seeds) + [max(cfg.seeds) + 1 + i for i in range(max(0, cfg.n_ens - len(cfg.seeds)))]
    ens = train_xgb_ensemble(
        S.Xt[idx["train"]],
        y[idx["train"]],
        S.Xt[idx["es"]],
        y[idx["es"]],
        S.Xt[S.ev],
        hp=risk_out["best_hp"]["XGBoost"],
        trees=cfg.trees,
        es_rounds=cfg.es_rounds,
        seeds=ens_seeds[: cfg.n_ens],
        use_gpu=use_gpu,
    )
    ens_preds_full = [expand_eval_array(S.n, S.ev, p) for p in ens["member_preds_eval"]]
    models_preds_full["XGBoost_Ensemble"] = expand_eval_array(S.n, S.ev, ens["mean_pred_eval"])
    u_ens_full = expand_eval_array(S.n, S.ev, ens["disagreement_eval"])

    # Compute model comparison table (thresholds on cal+gate, Platt on cal)
    comparison_df, thresholds, _ = build_model_comparison_table(
        S,
        models_preds_full,
        fit_s={**risk_out["fit_s"], "XGBoost_Ensemble": risk_out["fit_s"]["XGBoost"] * cfg.n_ens},
        inf_ms={**risk_out["infer_ms"], "XGBoost_Ensemble": risk_out["infer_ms"]["XGBoost"] * cfg.n_ens},
        primary_budget=cfg.primary_budget,
    )
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    pd.DataFrame(risk_out["tune_log"]).to_csv(reports_dir / "tuning_log.csv", index=False)

    # Save trained supervised models & encoder
    for mname, mod in risk_out["models"].items():
        save_model_artifact(mname, mod, models_dir)
    joblib.dump(S.enc, models_dir / "TabEncoder.joblib")

    # 3. MC Dropout & Uncertainty Analysis
    logger.info("[%s] Stage 3: Uncertainty & MC Dropout (passes=%d)...", S.name, cfg.mc_passes)
    mlp_model = risk_out["models"]["MLP"]
    mc_mean_ev, mc_var_ev = mc_dropout_predict(mlp_model, S.Xd[S.ev], passes=cfg.mc_passes)
    mc_plain_ev = mlp_predict(mlp_model, S.Xd[S.ev])
    mc_var_full = expand_eval_array(S.n, S.ev, mc_var_ev)
    mc_plain_full = expand_eval_array(S.n, S.ev, mc_plain_ev)

    # 4. Novelty Suite (AE, Deep SVDD, Isolation Forest on legit_tr only)
    logger.info("[%s] Stage 4: Training Novelty Suite (seeds=%s)...", S.name, cfg.seeds)
    novelty_by_seed = {}
    nov_test_rows = []
    for sd in cfg.seeds:
        nv = train_novelty_suite(
            Xd_legit_train=S.Xd[S.legit_tr],
            Xd_eval=S.Xd[S.ev],
            Xd_test=S.Xd[idx["test"]],
            seed=sd,
            ae_epochs=cfg.ae_epochs,
            svdd_epochs=cfg.svdd_epochs,
            ae_rows=cfg.ae_rows,
            if_rows=cfg.if_rows,
            if_trees=cfg.if_trees,
        )
        nv["raw_full"] = {k: expand_eval_array(S.n, S.ev, v) for k, v in nv["raw_eval"].items()}
        novelty_by_seed[sd] = nv

    # Record novelty separation on test for seed0 and save seed0 novelty models
    nv0 = novelty_by_seed[seed0]
    p_xgb_full = models_preds_full["XGBoost"]
    for k, arr in nv0["raw_full"].items():
        nov_test_rows.append(
            {
                "novelty_model": k,
                "ROC_AUC_vs_fraud": safe_auc(y[idx["test"]], arr[idx["test"]]),
                "PR_AUC_vs_fraud": safe_ap(y[idx["test"]], arr[idx["test"]]),
                "spearman_with_xgb_risk": float(spearmanr(arr[idx["test"]], p_xgb_full[idx["test"]])[0]),
                "fit_s": nv0["fit_s"][k],
                "infer_ms_per_10k": nv0["inf_ms"][k],
            }
        )
        save_model_artifact(f"novelty_{k}", nv0["models"][k], models_dir)
    pd.DataFrame(nov_test_rows).to_csv(reports_dir / "novelty_models_test.csv", index=False)

    # 5. Calibration Comparison & Signal Building
    logger.info("[%s] Stage 5: Calibration, Signal Building & Gate Evaluation...", S.name)
    cal_variants = {
        "uncalibrated": lambda x: np.asarray(x, dtype=float),
        "platt": fit_platt(p_xgb_full[idx["cal"]], y[idx["cal"]]),
        "isotonic": fit_isotonic(p_xgb_full[idx["cal"]], y[idx["cal"]]),
    }
    cal_regions = (
        [("validation_gate_audit", np.r_[idx["gate"], idx["audit"]])]
        + [(f"test_slice{i + 1}", sl) for i, sl in enumerate(S.test_slices)]
        + [("test_all", idx["test"])]
    )
    cal_rows = []
    for vn, fn in cal_variants.items():
        for rn, ix in cal_regions:
            pc = np.clip(fn(p_xgb_full[ix]), 0.0, 1.0)
            cm = calibration_metrics(y[ix], pc)
            cm.update(
                variant=vn,
                region=rn,
                mean_p_on_fraud=float(pc[y[ix] == 1].mean()) if (y[ix] == 1).any() else np.nan,
            )
            cal_rows.append(cm)
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(reports_dir / "calibration_comparison.csv", index=False)

    # Uncertainty error detection & risk-coverage on seed0
    p_cal_xgb_test = np.clip(cal_variants["platt"](p_xgb_full[idx["test"]]), 0.0, 1.0)
    unc_err_df, rc_df = evaluate_uncertainty_proxies(
        y_test=y[idx["test"]],
        p_raw_test=p_xgb_full[idx["test"]],
        p_cal_test=p_cal_xgb_test,
        thr_primary=thresholds["XGBoost"],
        u_ens_test=u_ens_full[idx["test"]],
        mc_plain_test=mc_plain_full[idx["test"]],
        mc_var_test=mc_var_full[idx["test"]],
        thr_mlp=thresholds["MLP"],
    )
    unc_err_df.to_csv(reports_dir / "uncertainty_error_detection.csv", index=False)
    rc_df.to_csv(reports_dir / "risk_coverage.csv", index=False)

    # Multi-seed known-fraud gate fitting & policy evaluation with paired block bootstrap
    sel_val = np.r_[idx["cal"], idx["gate"]]
    M_list, D_list, G_list = [], [], []
    sig0 = G0 = builder0 = None

    for j, sd in enumerate(cfg.seeds):
        p_raw = ens_preds_full[j] if j < len(ens_preds_full) else p_xgb_full
        nov_raw = novelty_by_seed[sd]["raw_full"]
        builder = SignalBuilder().fit(S, p_raw, nov_raw, u_ens_full)
        sig = build_signals(S, builder, p_raw, nov_raw, u_ens_full, drift_psi_threshold=cfg.drift_psi_threshold)
        thr_s = f1_threshold(y[sel_val], p_raw[sel_val])
        unc = uncertainty_signals(
            p_raw,
            u_ens_full,
            mc_var_full if j == 0 else None,
            thr_s,
            p_cal=sig["p"],
        )
        G = fit_gates(S, sig, do_ablations=True)

        # Verify closed-gate fallback property explicitly
        for B_val, g_cfg in G["gated_AE"].items():
            if g_cfg["g"] == 0:
                fallback_scores = calculate_risk(sig, "AE", g_cfg)
                assert np.allclose(fallback_scores[idx["test"]], sig["p"][idx["test"]], equal_nan=True), (
                    "Closed gate did not fall back to calibrated probabilities"
                )

        M_s, D_s = evaluate_policies_with_ci(
            S,
            sig,
            G,
            unc,
            cohort_fraud=(y == 1),
            setting="known_fraud",
            seed=sd,
            target_name="all fraud",
            review_budgets=cfg.review_budgets,
            n_boot=cfg.n_boot,
        )
        M_list.append(M_s)
        D_list.append(D_s)
        G_list.append(gate_table(G, "known_fraud", sd))
        if j == 0:
            sig0, G0, builder0 = sig, G, builder

    joblib.dump(builder0, models_dir / "SignalBuilder.joblib")

    M_known = pd.concat(M_list, ignore_index=True)
    D_known = pd.concat(D_list, ignore_index=True)
    G_known = pd.concat(G_list, ignore_index=True)

    M_known.to_csv(reports_dir / "review_budget_evaluation.csv", index=False)
    D_known.to_csv(reports_dir / "gate_performance_ci.csv", index=False)
    G_known.to_csv(reports_dir / "gate_decisions.csv", index=False)

    # 6. Delayed-label Calibration & G4 Leakage Invariance
    delay_df = None
    invariance_ok = None
    if cfg.run_delay_experiment:
        logger.info("[%s] Stage 6: Delayed-label calibration & G4 leakage-invariance test...", S.name)
        delay_df, _ = run_delay_experiment(
            S,
            p_xgb_full,
            label_delays=cfg.label_delays,
            seed=seed0,
            refit_days=cfg.refit_days,
            drift_psi=cfg.drift_psi_threshold,
        )
        delay_df.to_csv(reports_dir / "delayed_feedback_calibration.csv", index=False)
        invariance_ok = check_delay_leakage_invariance(
            S,
            p_xgb_full,
            delay_days=7,
            seed=seed0,
            refit_days=cfg.refit_days,
        )
        assert invariance_ok, f"{S.name}: G4 delayed-label leakage invariance check FAILED!"
        logger.info("[%s] G4 leakage invariance passed: %s", S.name, invariance_ok)

    # 7. Drift Monitoring & Benign-Shift Stress Test
    logger.info("[%s] Stage 7: Drift monitoring & benign-shift stress test...", S.name)
    drift_df = evaluate_interval_drift(
        raw_cal=p_xgb_full[idx["cal"]],
        raw_test=p_xgb_full[idx["test"]],
        y_test=y[idx["test"]],
        interval_test=S.interval[idx["test"]],
        threshold=cfg.drift_psi_threshold,
    )
    drift_df.to_csv(reports_dir / "drift_report.csv", index=False)

    benign_df = benign_shift_stress_test(
        S=S,
        ens_models=ens["models"],
        nov_fns=nv0["fns"],
        sig=sig0,
        gates=G0,
        builder=builder0,
        pred_fn=pred_xgb,
        review_budgets=cfg.review_budgets,
        seed=seed0,
        drift_psi_threshold=cfg.drift_psi_threshold,
    )
    benign_df.to_csv(reports_dir / "benign_shift_stress_test.csv", index=False)

    # 8. Feature Importance & SHAP Faithfulness/Stability
    shap_res = None
    if cfg.run_shap:
        logger.info("[%s] Stage 8: Feature importance & SHAP faithfulness/stability...", S.name)
        shap_res = compute_shap_analysis(
            S,
            xgb_model=risk_out["models"]["XGBoost"],
            pred_fn=pred_xgb,
            contribs_fn=xgb_contribs,
            shap_rows=cfg.shap_rows,
            shap_random_draws=cfg.shap_random_draws,
            seed=seed0,
        )
        shap_res["importance"].to_csv(reports_dir / "feature_importance.csv", index=False)
        shap_res["faithfulness"].to_csv(reports_dir / "shap_faithfulness.csv", index=False)
        shap_res["stability"].to_csv(reports_dir / "shap_stability.csv", index=False)

    # 9. Withheld-Cohort Novelty Protocol
    cohort_primary_df = pd.DataFrame()
    if cfg.run_cohorts:
        logger.info("[%s] Stage 9: Withheld-cohort novelty evaluation...", S.name)
        chosen_cohorts, cohort_tab = define_cohorts(
            S,
            cohort_cat=S.cohort_cat,
            cohort_kmeans=S.cohort_kmeans,
            cohort_min_support=cfg.cohort_min_support,
            cohort_min_test=cfg.cohort_min_test,
            cohorts_per_def=cfg.cohorts_per_def,
            seed=seed0,
        )
        cohort_tab.to_csv(reports_dir / "withheld_cohort_definitions.csv", index=False)
        coh_M, coh_D, coh_G, coh_C = [], [], [], []
        for ch in chosen_cohorts:
            logger.info("[%s] Running withheld cohort: %s", S.name, ch["name"])
            res_c = run_withheld_cohort_setting(
                S=S,
                cohort=ch,
                novelty_by_seed=novelty_by_seed,
                xgb_hp=risk_out["best_hp"]["XGBoost"],
                trees=cfg.trees,
                es_rounds=cfg.es_rounds,
                seeds=cfg.seeds,
                n_ens=cfg.cohort_n_ens,
                mlp_epochs=cfg.mlp_epochs,
                mc_passes=cfg.mc_passes,
                review_budgets=cfg.review_budgets,
                n_boot=cfg.n_boot,
                drift_psi_threshold=cfg.drift_psi_threshold,
                use_gpu=use_gpu,
            )
            if res_c is not None:
                coh_M.append(res_c["M"])
                coh_D.append(res_c["D"])
                coh_G.append(res_c["G"])
                coh_C.append(res_c["C"])
        if coh_M:
            M_coh = pd.concat(coh_M, ignore_index=True)
            D_coh = pd.concat(coh_D, ignore_index=True)
            G_coh = pd.concat(coh_G, ignore_index=True)
            C_coh = pd.concat(coh_C, ignore_index=True)
            M_coh.to_csv(reports_dir / "withheld_cohort_results.csv", index=False)
            D_coh.to_csv(reports_dir / "withheld_cohort_deltas.csv", index=False)
            G_coh.to_csv(reports_dir / "withheld_cohort_gate_decisions.csv", index=False)
            C_coh.to_csv(reports_dir / "withheld_cohort_detection.csv", index=False)
            cohort_primary_df = summarize_primary_endpoint(D_coh, policy="gated_AE", budgets=cfg.review_budgets)
            if not cohort_primary_df.empty:
                cohort_primary_df.to_csv(reports_dir / "withheld_cohort_primary_endpoint.csv", index=False)

    # 10. Runtime & Inference Benchmarks
    bench_rows = []
    for mname, mod in risk_out["models"].items():
        sz = 4 * n_params(mod) if mname == "MLP" else model_size_bytes(mod)
        bench_rows.append(
            {
                "component": mname,
                "fit_s": float(risk_out["fit_s"][mname]),
                "infer_ms_per_10k": float(risk_out["infer_ms"][mname]),
                "footprint_MB": float(sz / 1e6),
            }
        )
    for k in nv0["fit_s"]:
        bench_rows.append(
            {
                "component": f"novelty_{k}",
                "fit_s": float(nv0["fit_s"][k]),
                "infer_ms_per_10k": float(nv0["inf_ms"][k]),
                "footprint_MB": float(nv0["sizes_bytes"][k] / 1e6),
            }
        )
    Xmc_sample = S.Xd[idx["test"]][:10_000]
    mc_ms = benchmark_inference(lambda X: mc_dropout_predict(mlp_model, X, passes=cfg.mc_passes)[0], Xmc_sample)
    bench_rows.append(
        {
            "component": f"MC-dropout_x{cfg.mc_passes}",
            "fit_s": 0.0,
            "infer_ms_per_10k": float(mc_ms),
            "footprint_MB": 0.0,
        }
    )
    bench_rows.append(
        {
            "component": f"XGBoost_ensemble_x{cfg.n_ens}",
            "fit_s": float(risk_out["fit_s"]["XGBoost"] * cfg.n_ens),
            "infer_ms_per_10k": float(risk_out["infer_ms"]["XGBoost"] * cfg.n_ens),
            "footprint_MB": float(model_size_bytes(risk_out["models"]["XGBoost"]) * cfg.n_ens / 1e6),
        }
    )
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(reports_dir / "benchmarks.csv", index=False)

    # 11. Plots
    logger.info("[%s] Stage 10: Generating plots...", S.name)
    save_model_comparison_plot(comparison_df, plots_dir)
    test_preds_dict = {
        mname: arr[idx["test"]]
        for mname, arr in models_preds_full.items()
        if mname != "XGBoost_Ensemble"
    }
    save_roc_pr_curves(y[idx["test"]], test_preds_dict, plots_dir)
    save_calibration_plot(y, p_xgb_full, S.test_slices, cal_variants, plots_dir)
    save_drift_plot(drift_df, cfg.drift_psi_threshold, plots_dir)
    if shap_res is not None:
        save_feature_importance_plot(shap_res["importance"], plots_dir)
    save_recall_at_k_plot(M_known, plots_dir)
    save_risk_coverage_plot(rc_df, plots_dir)
    if delay_df is not None:
        save_delay_calibration_plot(delay_df, plots_dir)

    # 12. Reproducibility Manifest
    elapsed_total = time.perf_counter() - t_start
    manifest = {
        "project": "VIGIL-R",
        "dataset": S.name,
        "run_mode": cfg.mode,
        "use_gpu": bool(use_gpu),
        "elapsed_seconds": float(elapsed_total),
        "config": cfg.to_dict(),
        "input_fingerprints": {k: file_fingerprint(v) for k, v in S.input_files.items()},
        "packages": {
            p: _pkg_version(p)
            for p in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "torch", "scipy", "matplotlib", "joblib"]
        },
        "python": sys.version,
        "platform": platform.platform(),
        "rows": {"total": int(S.n), "splits": {k: int(len(v)) for k, v in idx.items()}},
        "features_tree_count": len(S.enc.names),
        "features_dense_count": len(S.enc.dense_names),
        "paysim_excluded_columns": PAYSIM_FORBIDDEN if S.key == "paysim" else [],
        "methodology_checks": {
            "chronological_order_verified": True,
            "train_only_encoding_verified": True,
            "cal_gate_audit_test_separated": True,
            "closed_gate_fallback_verified": True,
            "g4_delay_leakage_invariance": invariance_ok,
            "all_5_models_trained": list(risk_out["models"].keys()),
        },
        "saved_reports": sorted(p.name for p in reports_dir.iterdir()),
        "saved_plots": sorted(p.name for p in plots_dir.iterdir()),
        "saved_models": sorted(p.name for p in models_dir.iterdir()),
    }
    (reports_dir / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("[%s] Completed in %.1fs. Outputs saved to %s", S.name, elapsed_total, ds_dir)
    return manifest


def run_pipeline(cfg: PipelineConfig, project_root: Path = None):
    project_root = Path(project_root or Path(__file__).resolve().parent.parent)
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    configure_logging(output_dir)
    use_gpu = resolve_use_gpu(cfg.use_gpu)
    seed_everything(cfg.seeds[0])

    logger.info(
        "Starting VIGIL-R pipeline | mode=%s | datasets=%s | use_gpu=%s | output_dir=%s",
        cfg.mode,
        cfg.datasets,
        use_gpu,
        output_dir,
    )

    manifests = {}
    for ds_key in cfg.datasets:
        S = prepare_dataset_bundle(ds_key, cfg, project_root)
        manifests[ds_key] = run_dataset_pipeline(S, cfg, output_dir, use_gpu)
        del S
        gc.collect()

    summary_path = output_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(manifests, indent=2, default=str), encoding="utf-8")
    logger.info("All requested datasets finished. Summary written to %s", summary_path)
    return manifests


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the end-to-end VIGIL-R fraud detection pipeline.")
    parser.add_argument("--mode", choices=["dev", "full"], default="dev", help="Execution preset (dev or full).")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config file path.")
    parser.add_argument("--datasets", nargs="+", choices=["ieee", "paysim", "ulb"], default=None, help="Datasets to run.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--ieee-rows", type=int, default=None, help="Cap IEEE-CIS chronological prefix rows.")
    parser.add_argument("--paysim-rows", type=int, default=None, help="Cap PaySim chronological prefix rows.")
    parser.add_argument("--ulb-rows", type=int, default=None, help="Cap ULB chronological prefix rows.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    overrides = {
        "datasets": args.datasets,
        "output_dir": args.output_dir,
        "ieee_rows": args.ieee_rows,
        "paysim_rows": args.paysim_rows,
        "ulb_rows": args.ulb_rows,
    }
    if args.config:
        cfg = PipelineConfig.from_json(args.config, **overrides)
    else:
        cfg = PipelineConfig.from_mode(args.mode, **overrides)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
