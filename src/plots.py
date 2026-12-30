from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def save_model_comparison_plot(comparison_df, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    sub = comparison_df[comparison_df["region"] == "test_all"].set_index("model")
    cols = [c for c in ["ROC_AUC", "PR_AUC", "F1", "Recall_at_primary_budget"] if c in sub.columns]
    if sub.empty or not cols:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sub[cols].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison (Chronological Locked Test)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    plt.xticks(rotation=20)
    plt.tight_layout()
    out = plots_dir / "model_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_roc_pr_curves(y_test, model_test_preds: dict, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    y_test = np.asarray(y_test, dtype=int)
    if len(np.unique(y_test)) < 2:
        return []

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    for name, scores in model_test_preds.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves (Locked Test)")
    ax_roc.legend(fontsize=8)
    plt.tight_layout()
    roc_path = plots_dir / "roc_curves.png"
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)

    fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
    for name, scores in model_test_preds.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax_pr.plot(rec, prec, label=f"{name} (AP={ap:.4f})")
    ax_pr.axhline(float(y_test.mean()), color="k", ls="--", lw=1, label="Base rate")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves (Locked Test)")
    ax_pr.legend(fontsize=8)
    plt.tight_layout()
    pr_path = plots_dir / "pr_curves.png"
    fig_pr.savefig(pr_path, dpi=150)
    plt.close(fig_pr)
    return [roc_path, pr_path]


def save_calibration_plot(y, raw_scores, test_slices, variants: dict, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, len(test_slices), figsize=(14, 4))
    if len(test_slices) == 1:
        axs = [axs]
    for idx_s, (ax, sl) in enumerate(zip(axs, test_slices)):
        yt = np.asarray(y[sl], dtype=float)
        for vname, fn in variants.items():
            pc = np.clip(fn(raw_scores[sl]), 1e-6, 1.0)
            order = np.argsort(pc)
            chunks = np.array_split(order, 10)
            xs = [float(pc[c].mean()) for c in chunks if len(c)]
            ys = [max(float(yt[c].mean()), 1e-4) for c in chunks if len(c)]
            ax.plot(xs, ys, "o-", label=vname)
        ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"Reliability - test_slice{idx_s + 1}")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Fraud Rate")
    axs[0].legend(fontsize=8)
    plt.tight_layout()
    out = plots_dir / "calibration_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_drift_plot(drift_df, psi_threshold: float, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if drift_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(drift_df["interval"], drift_df["PSI"], "o-")
    ax.axhline(psi_threshold, color="r", ls="--", label=f"Drift threshold ({psi_threshold:.2f})")
    ax.set_xlabel("Review Interval")
    ax.set_ylabel("PSI vs Calibration Reference")
    ax.set_title("Score Distribution Drift Over Test Intervals")
    ax.legend()
    plt.tight_layout()
    out = plots_dir / "drift_psi.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_feature_importance_plot(importance_df, plots_dir: Path, top_n: int = 15):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if importance_df is None or importance_df.empty:
        return None
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["mean_abs_shap_all_slices"])
    ax.set_xlabel("Mean |SHAP Contribution|")
    ax.set_title(f"Top {len(top)} Features by Mean |SHAP Contribution|")
    plt.tight_layout()
    out = plots_dir / "feature_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_recall_at_k_plot(metrics_df, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    keep = [
        "risk_only",
        "uncertainty_only_ensemble",
        "novelty_only_AE",
        "unconditional_OR_AE",
        "fixed_fusion_AE",
        "gated_AE",
    ]
    sub = metrics_df[(metrics_df["region"] == "all") & (metrics_df["policy"].isin(keep))]
    if sub.empty:
        return None
    piv = sub.pivot_table(index="budget", columns="policy", values="Recall_at_K")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    piv.plot(kind="bar", ax=ax)
    ax.set_title("Recall@K at Matched Review Budgets (Locked Test)")
    ax.set_ylabel("Recall@K")
    plt.xticks(rotation=0)
    plt.tight_layout()
    out = plots_dir / "recall_at_k.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_risk_coverage_plot(rc_df, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if rc_df is None or rc_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sig_name, grp in rc_df.groupby("signal"):
        ax.plot(grp["coverage"], grp["selective_error"], "o-", label=sig_name)
    ax.set_xlabel("Coverage (Most Confident Cases Auto-Decided First)")
    ax.set_ylabel("Selective Error Rate")
    ax.set_title("Risk-Coverage Curve (Locked Test)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = plots_dir / "risk_coverage.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_delay_calibration_plot(delay_df, plots_dir: Path):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if delay_df is None or delay_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for strat in ["static", "rolling_matured", "drift_triggered"]:
        d = delay_df[(delay_df["region"] == "all") & (delay_df["strategy"] == strat)]
        if not d.empty:
            ax.plot(d["delay_days"], d["Brier"], "o-", label=strat)
    ax.set_xlabel("Simulated Label Delay (Days)")
    ax.set_ylabel("Test Brier Score")
    ax.set_title("Calibration Freshness Under Delayed Labels")
    ax.legend()
    plt.tight_layout()
    out = plots_dir / "delay_calibration.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
