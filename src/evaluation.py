import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

from src.calibration import fit_platt
from src.gate import REVIEW_BUDGETS, gated_score
from src.metrics import (
    block_codes,
    calibration_metrics,
    f1_threshold,
    safe_ap,
    safe_auc,
    select_topk,
)

COSTS = {"c_review": 5.0, "c_fp": 25.0}
REVIEWERS = {"oracle": (1.0, 1.0), "imperfect": (0.90, 0.98)}


def evaluate_calibration(y, probabilities):
    """Evaluate the reliability of predicted probabilities."""
    return calibration_metrics(y, probabilities)


def evaluate_review_budget(y, scores, intervals, budget):
    """Evaluate fraud detection under a fixed review budget."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    intervals = np.asarray(intervals)

    selected = select_topk(scores, intervals, budget)
    reviewed = int(selected.sum())
    total_fraud = int(y.sum())
    captured_fraud = int(y[selected].sum())
    precision = captured_fraud / reviewed if reviewed > 0 else 0.0
    recall = captured_fraud / total_fraud if total_fraud > 0 else 0.0

    return {
        "review_budget": budget,
        "reviewed_transactions": reviewed,
        "captured_fraud": captured_fraud,
        "total_fraud": total_fraud,
        "precision": precision,
        "recall": recall,
    }


def evaluate_ranking(y, scores):
    """Evaluate the model's ability to rank fraudulent transactions above legitimate ones."""
    return {
        "ROC_AUC": safe_auc(y, scores),
        "PR_AUC": safe_ap(y, scores),
    }


def compare_baseline_and_gated(y, intervals, baseline_scores, gated_scores, budget):
    """Compare baseline and gated risk scores using the same review budget."""
    baseline = evaluate_review_budget(y, baseline_scores, intervals, budget)
    gated = evaluate_review_budget(y, gated_scores, intervals, budget)

    return {
        "baseline": baseline,
        "gated": gated,
        "additional_fraud_captured": gated["captured_fraud"] - baseline["captured_fraud"],
        "precision_change": gated["precision"] - baseline["precision"],
        "recall_change": gated["recall"] - baseline["recall"],
    }


def generate_evaluation_report(y, intervals, baseline_scores, gated_scores, budget):
    """Generate a combined evaluation report for baseline and gated models."""
    baseline_review = evaluate_review_budget(y, baseline_scores, intervals, budget)
    gated_review = evaluate_review_budget(y, gated_scores, intervals, budget)
    baseline_ranking = evaluate_ranking(y, baseline_scores)
    gated_ranking = evaluate_ranking(y, gated_scores)
    baseline_calibration = evaluate_calibration(y, baseline_scores)
    comparison = compare_baseline_and_gated(y, intervals, baseline_scores, gated_scores, budget)

    return {
        "baseline": {
            "review": baseline_review,
            "ranking": baseline_ranking,
            "calibration": baseline_calibration,
        },
        "gated": {
            "review": gated_review,
            "ranking": gated_ranking,
        },
        "comparison": comparison,
    }


def cost_per_10k(mask, y, c_fn=1000.0, se=0.90, sp=0.98):
    n = len(y)
    rev = int(mask.sum())
    fr_rev = int((mask & (y == 1)).sum())
    be_rev = rev - fr_rev
    fr = int((y == 1).sum())
    cost = COSTS["c_review"] * rev + COSTS["c_fp"] * (1.0 - sp) * be_rev + c_fn * (fr - se * fr_rev)
    return float(cost / max(1, n) * 1e4)


def summarize_mask(mask, y, cohort_fraud, amount, c_fn_main=1000.0):
    n = len(y)
    k = int(mask.sum())
    tp = int((mask & (y == 1)).sum())
    fr = int((y == 1).sum())
    ctot = int(cohort_fraud.sum())
    ctp = int((mask & cohort_fraud).sum())
    row = {
        "reviewed": k,
        "fraud_captured": tp,
        "Precision_at_K": tp / max(1, k),
        "Recall_at_K": tp / max(1, fr),
        "cohort_fraud_total": ctot,
        "cohort_captured": ctp,
        "cohort_Recall_at_K": (ctp / ctot) if ctot else np.nan,
        "false_reviews_per_10k": (k - tp) / max(1, n) * 1e4,
    }
    if amount is not None and fr:
        row["amount_weighted_capture"] = float(
            amount[mask & (y == 1)].sum() / max(1e-9, amount[y == 1].sum())
        )
    for rn, (se, sp) in REVIEWERS.items():
        row[f"cost10k_{rn}"] = cost_per_10k(mask, y, c_fn_main, se, sp)
    return row


def paired_block_bootstrap(a_counts, b_counts, n_boot=400, seed=0):
    """Paired day/interval-block bootstrap for difference in counts (a - b)."""
    d = np.asarray(a_counts, dtype=float) - np.asarray(b_counts, dtype=float)
    nb = len(d)
    if nb == 0:
        return 0.0, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, nb, size=(n_boot, nb))].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean())))
    return float(d.sum()), float(lo), float(hi), float(p)


def holm_correction(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return p
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = np.nan if np.isnan(p[idx]) else (m - rank) * p[idx]
        if np.isnan(val):
            adj[idx] = np.nan
        else:
            running = max(running, val)
            adj[idx] = min(1.0, running)
    return adj


def gate_table(gates, setting, seed):
    rows = []
    for pol, d in gates.items():
        for B, c in d.items():
            rows.append(
                {
                    "setting": setting,
                    "seed": seed,
                    "policy": pol,
                    "budget": B,
                    **{
                        k: c.get(k)
                        for k in [
                            "g",
                            "wn",
                            "wu",
                            "wd",
                            "val_mean_delta",
                            "val_pos_windows",
                            "val_prec_drop",
                            "audit_delta",
                            "audit_prec_drop",
                            "reason",
                        ]
                    },
                }
            )
    return pd.DataFrame(rows)


def policy_iter(sig, gates, unc, review_budgets=REVIEW_BUDGETS):
    for B in review_budgets:
        yield "risk_only", B, sig["p"]
        for k, v in unc.items():
            if v is not None:
                yield k, B, v
        for nm in sig["n"]:
            yield f"novelty_only_{nm}", B, sig["n"][nm]
        if "AE" in sig["n"]:
            yield "unconditional_OR_AE", B, np.maximum(sig["p_pct"], sig["n"]["AE"])
            yield "fixed_fusion_AE", B, 0.75 * sig["p_pct"] + 0.25 * sig["n"]["AE"]
        for pol, d in gates.items():
            nm = pol.split("_")[-1] if pol.startswith("gated_") else "AE"
            if nm in sig["n"]:
                yield pol, B, gated_score(sig, nm, d[B])


def evaluate_policies_with_ci(
    S,
    sig,
    gates,
    unc,
    cohort_fraud,
    setting: str,
    seed: int,
    target_name: str,
    review_budgets=REVIEW_BUDGETS,
    n_boot: int = 400,
):
    """Evaluate all policies on the locked test set with paired block bootstrap CIs."""
    idx = S.idx
    test = idx["test"]
    yt = S.y[test]
    ivt = S.interval[test]
    at = S.amount[test]
    cf = cohort_fraud[test]
    codes = block_codes(ivt)
    nb = int(codes.max()) + 1
    rr_all = np.arange(len(test))
    regions = [("all", rr_all)] + [(f"slice{i + 1}", r) for i, r in enumerate(np.array_split(rr_all, 3))]

    rows = []
    counts = {}
    for pol, B, score in policy_iter(sig, gates, unc, review_budgets):
        mask = select_topk(score[test], ivt, B)
        for rn, rr in regions:
            r = summarize_mask(mask[rr], yt[rr], cf[rr], at[rr])
            r.update(setting=setting, seed=seed, policy=pol, budget=B, region=rn)
            rows.append(r)
            counts[(pol, B, rn)] = (
                np.bincount(codes[rr][mask[rr] & cf[rr]], minlength=nb),
                np.bincount(codes[rr][mask[rr] & (yt[rr] == 1)], minlength=nb),
            )

    metrics_df = pd.DataFrame(rows)
    delta_rows = []
    for (pol, B, rn), (tc, fc) in counts.items():
        if pol == "risk_only":
            continue
        btc, bfc = counts[("risk_only", B, rn)]
        d, lo, hi, p = paired_block_bootstrap(tc, btc, n_boot=n_boot, seed=seed + int(B * 1000))
        delta_rows.append(
            {
                "setting": setting,
                "seed": seed,
                "policy": pol,
                "budget": B,
                "region": rn,
                "target": target_name,
                "delta_target_fraud": d,
                "ci_lo": lo,
                "ci_hi": hi,
                "p_boot": p,
                "delta_all_fraud": float(fc.sum() - bfc.sum()),
                "delta_false_reviews": float(bfc.sum() - fc.sum()),
            }
        )

    deltas_df = pd.DataFrame(delta_rows)
    if not deltas_df.empty:
        deltas_df["p_holm"] = deltas_df.groupby(["policy", "region"])["p_boot"].transform(
            lambda s: holm_correction(s.values)
        )
    return metrics_df, deltas_df


def build_model_comparison_table(
    S,
    models_preds_full,
    fit_s,
    inf_ms,
    primary_budget: float = 0.01,
):
    """
    Build model comparison table across test_all and test_slice1..3.
    Thresholds are frozen strictly on `cal + gate` (never `audit` or `test`).
    Platt calibration is fitted strictly on `cal`.
    """
    idx = S.idx
    y = S.y
    val_sel = np.r_[idx["cal"], idx["gate"]]
    thresholds = {k: f1_threshold(y[val_sel], v[val_sel]) for k, v in models_preds_full.items()}

    rows = []
    calibrators = {}
    for name, raw in models_preds_full.items():
        fcal = fit_platt(raw[idx["cal"]], y[idx["cal"]])
        calibrators[name] = fcal
        for rn, ix in [("test_all", idx["test"])] + [
            (f"test_slice{i + 1}", s) for i, s in enumerate(S.test_slices)
        ]:
            yt = y[ix]
            r = raw[ix]
            pred_cls = r >= thresholds[name]
            pc = np.clip(fcal(r), 0.0, 1.0)
            m1 = select_topk(r, S.interval[ix], primary_budget)
            cm = calibration_metrics(yt, pc)
            rows.append(
                {
                    "model": name,
                    "region": rn,
                    "ROC_AUC": safe_auc(yt, r),
                    "PR_AUC": safe_ap(yt, r),
                    "Precision": float(precision_score(yt, pred_cls, zero_division=0)),
                    "Recall": float(recall_score(yt, pred_cls, zero_division=0)),
                    "F1": float(f1_score(yt, pred_cls, zero_division=0)),
                    "threshold_val": float(thresholds[name]),
                    "Recall_at_primary_budget": float(yt[m1].sum() / max(1, yt.sum())),
                    "Brier": cm["Brier"],
                    "NLL": cm["NLL"],
                    "ECE_fixed": cm["ECE_fixed"],
                    "ECE_adaptive": cm["ECE_adaptive"],
                    "fit_s": float(fit_s.get(name, np.nan)),
                    "infer_ms_per_10k": float(inf_ms.get(name, np.nan)),
                }
            )
    return pd.DataFrame(rows), thresholds, calibrators


def compute_shap_analysis(
    S,
    xgb_model,
    pred_fn,
    contribs_fn,
    shap_rows: int = 500,
    shap_random_draws: int = 50,
    seed: int = 0,
):
    """
    Compute XGBoost native SHAP contributions across the three future test slices,
    evaluating rank stability, top-feature importance, and masking faithfulness.
    """
    names = np.array(S.enc.names)
    rng = np.random.default_rng(seed)
    imp = {}
    faith_rows = []

    for i, sl in enumerate(S.test_slices):
        ix = rng.choice(sl, min(shap_rows, len(sl)), replace=False)
        C = contribs_fn(xgb_model, S.Xt[ix])
        imp[i] = np.abs(C[:, :-1]).mean(axis=0)
        k_top = min(10, S.Xt.shape[1])
        top = np.argsort(-imp[i])[:k_top]

        fr = sl[S.y[sl] == 1][:3000]
        if len(fr) >= 10:
            X0 = S.Xt[fr]
            base_p = pred_fn(xgb_model, X0)
            Xm = X0.copy()
            Xm[:, top] = np.nan
            drop_top = float((base_p - pred_fn(xgb_model, Xm)).mean())

            drops = []
            for _ in range(shap_random_draws):
                Xr = X0.copy()
                Xr[:, rng.choice(X0.shape[1], k_top, replace=False)] = np.nan
                drops.append(float((base_p - pred_fn(xgb_model, Xr)).mean()))
            drops = np.asarray(drops)
            drop_rand = float(drops.mean())
            drop_rand_sd = float(drops.std())
            frac_above = float((drops >= drop_top).mean())
        else:
            drop_top = drop_rand = drop_rand_sd = frac_above = np.nan

        faith_rows.append(
            {
                "slice": i + 1,
                "n_fraud": int(len(fr)),
                "mean_risk_drop_mask_top10": drop_top,
                "mean_risk_drop_mask_random10": drop_rand,
                "sd_random10": drop_rand_sd,
                "share_random_draws_ge_top10": frac_above,
                "top3_features": ", ".join(names[np.argsort(-imp[i])[:3]]),
            }
        )

    stab_rows = []
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        top_a = set(np.argsort(-imp[a])[:15])
        top_b = set(np.argsort(-imp[b])[:15])
        stab_rows.append(
            {
                "pair": f"slice{a + 1}-slice{b + 1}",
                "spearman_rank_corr": float(spearmanr(imp[a], imp[b])[0]),
                "top15_jaccard": float(len(top_a & top_b) / max(1, len(top_a | top_b))),
            }
        )

    mean_imp = np.mean([imp[0], imp[1], imp[2]], axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap_all_slices": mean_imp,
            "mean_abs_shap_slice1": imp[0],
            "mean_abs_shap_slice2": imp[1],
            "mean_abs_shap_slice3": imp[2],
        }
    ).sort_values("mean_abs_shap_all_slices", ascending=False).reset_index(drop=True)

    return {
        "faithfulness": pd.DataFrame(faith_rows),
        "stability": pd.DataFrame(stab_rows),
        "importance": importance_df,
    }
