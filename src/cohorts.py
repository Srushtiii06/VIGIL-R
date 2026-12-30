from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.calibration import SignalBuilder, build_signals
from src.evaluation import evaluate_policies_with_ci, gate_table, holm_correction
from src.gate import fit_gates
from src.metrics import f1_threshold, safe_ap, safe_auc
from src.models import train_xgb_ensemble
from src.training import mc_dropout_predict, mlp_predict, train_mlp
from src.uncertainty import uncertainty_signals


def define_cohorts(
    S,
    cohort_cat: str = None,
    cohort_kmeans: bool = True,
    cohort_min_support: int = 40,
    cohort_min_test: int = 10,
    cohorts_per_def: int = 1,
    seed: int = 42,
):
    """
    Define historical fraud segments from training data only (never from test labels).
    """
    y = S.y
    idx = S.idx
    trf = np.zeros(S.n, dtype=bool)
    trf[idx["train"]] = True
    total_tr = int(((y == 1) & trf).sum())
    val_ix = np.r_[idx["gate"], idx["audit"]]

    candidates = []

    def consider(name, definition, member):
        fr = member & (y == 1)
        sup = int((fr & trf).sum())
        share = sup / max(1, total_tr)
        te = int(fr[idx["test"]].sum())
        candidates.append(
            {
                "name": name,
                "definition": definition,
                "member": member,
                "fraud": fr,
                "train_support": sup,
                "train_share": share,
                "val_fraud": int(fr[val_ix].sum()),
                "test_fraud": te,
                "eligible": bool(sup >= cohort_min_support and share <= 0.6 and te >= cohort_min_test),
            }
        )

    if cohort_cat and getattr(S, "meta", None) is not None:
        arr = np.asarray(S.meta)
        for v in sorted(set(arr), key=lambda x: str(x)):
            consider(f"{cohort_cat}={v}", f"{cohort_cat} == {v}", arr == v)

    if cohort_kmeans:
        tr_fraud = idx["train"][y[idx["train"]] == 1]
        if len(tr_fraud) >= 30 and S.Xd.shape[1] >= 2:
            n_comp = min(16, S.Xd.shape[1], len(tr_fraud))
            pca = PCA(n_components=n_comp, random_state=seed).fit(S.Xd[tr_fraud])
            km = KMeans(n_clusters=3, n_init=5, random_state=seed).fit(pca.transform(S.Xd[tr_fraud]))
            labels = np.concatenate(
                [km.predict(pca.transform(S.Xd[i : i + 100_000])) for i in range(0, S.n, 100_000)]
            )
            for c in range(3):
                consider(f"kmeans_cluster{c}", f"nearest historical-fraud cluster {c} (k=3, PCA{n_comp})", labels == c)

    tab = pd.DataFrame([{k: v for k, v in c.items() if k not in ("member", "fraud")} for c in candidates])
    chosen = []
    if not tab.empty:
        prefixes = sorted(set(t.split("=")[0] if "=" in t else "kmeans" for t in tab["name"]))
        for prefix in prefixes:
            sub = [
                c
                for c in candidates
                if c["eligible"] and (c["name"].split("=")[0] if "=" in c["name"] else "kmeans") == prefix
            ]
            sub = sorted(sub, key=lambda c: -c["train_support"])[:cohorts_per_def]
            chosen.extend(sub)
    return chosen, tab


def cohort_detection(S, sig, cohort, seed):
    """Evaluate withheld-cohort fraud vs same-segment benign controls on test."""
    test = S.idx["test"]
    mem = cohort["member"][test]
    yt = S.y[test]
    cf = cohort["fraud"][test]
    rows = []
    scores = {"risk_p": sig["p"][test]}
    for k in sig["n"]:
        scores[f"novelty_{k}"] = sig["n"][k][test]
        scores[f"residual_{k}"] = sig["nres"][k][test]

    for k, s in scores.items():
        lab = cf[mem]
        rows.append(
            {
                "cohort": cohort["name"],
                "seed": seed,
                "signal": k,
                "AUC_cohort_fraud_vs_same_segment_benign": safe_auc(lab, s[mem]),
                "AP_cohort_fraud_vs_all_test": safe_ap(cf, s),
                "cohort_fraud_test": int(cf.sum()),
                "same_segment_benign": int((mem & (yt == 0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_withheld_cohort_setting(
    S,
    cohort,
    novelty_by_seed: dict,
    xgb_hp: dict,
    trees: int,
    es_rounds: int,
    seeds: list,
    n_ens: int,
    mlp_epochs: int,
    mc_passes: int,
    review_budgets: list,
    n_boot: int,
    drift_psi_threshold: float,
    use_gpu: bool = False,
):
    """
    Withhold cohort fraud from train and es; hide cohort fraud labels during cal/gate/audit
    tuning (`St.y`) to prevent label leakage; evaluate on true test labels (`S.y`).
    """
    drop = cohort["fraud"]
    idx = S.idx
    tr = idx["train"][~drop[idx["train"]]]
    es = idx["es"][~drop[idx["es"]]]

    if S.y[tr].sum() == 0 or S.y[es].sum() == 0:
        return None

    ens_seeds = list(seeds) + [max(seeds) + 1 + i for i in range(max(0, n_ens - len(seeds)))]
    ens = train_xgb_ensemble(
        S.Xt[tr],
        S.y[tr],
        S.Xt[es],
        S.y[es],
        S.Xt[S.ev],
        xgb_hp,
        trees,
        es_rounds,
        seeds=ens_seeds[:n_ens],
        use_gpu=use_gpu,
    )

    raws_full = []
    for p_ev in ens["member_preds_eval"]:
        arr = np.full(S.n, np.nan, dtype=np.float32)
        arr[S.ev] = p_ev
        raws_full.append(arr)
    u_ens_full = np.full(S.n, np.nan, dtype=np.float32)
    u_ens_full[S.ev] = ens["disagreement_eval"]

    mlp = train_mlp(S.Xd[tr], S.y[tr], S.Xd[es], S.y[es], seed=seeds[0], epochs=mlp_epochs)
    _, mc_var_ev = mc_dropout_predict(mlp, S.Xd[S.ev], passes=mc_passes)
    mc_var_full = np.full(S.n, np.nan, dtype=np.float32)
    mc_var_full[S.ev] = mc_var_ev

    # Hide withheld-cohort labels during tuning (cal, gate, audit) to prevent leakage
    St = SimpleNamespace(**vars(S))
    St.y = np.where(cohort["fraud"], 0, S.y).astype(S.y.dtype)

    sel = np.r_[S.idx["cal"], S.idx["gate"]]
    M_list, D_list, G_list, C_list = [], [], [], []
    setting = f"withheld:{cohort['name']}"

    for j, sd in enumerate(seeds):
        nov_raw = novelty_by_seed[sd]["raw_full"]
        p_raw = raws_full[j]
        builder = SignalBuilder().fit(St, p_raw, nov_raw, u_ens_full)
        sig = build_signals(S, builder, p_raw, nov_raw, u_ens_full, drift_psi_threshold=drift_psi_threshold)
        thr = f1_threshold(St.y[sel], p_raw[sel])
        unc = uncertainty_signals(p_raw, u_ens_full, mc_var_full if j == 0 else None, thr, p_cal=sig["p"])
        G = fit_gates(St, sig, do_ablations=True)
        M, D = evaluate_policies_with_ci(
            S, sig, G, unc, cohort["fraud"], setting, sd, f"withheld cohort {cohort['name']}", review_budgets, n_boot
        )
        M_list.append(M)
        D_list.append(D)
        G_list.append(gate_table(G, setting, sd))
        C_list.append(cohort_detection(S, sig, cohort, sd))

    return {
        "M": pd.concat(M_list, ignore_index=True),
        "D": pd.concat(D_list, ignore_index=True),
        "G": pd.concat(G_list, ignore_index=True),
        "C": pd.concat(C_list, ignore_index=True),
    }


def summarize_primary_endpoint(D_coh: pd.DataFrame, policy: str = "gated_AE", budgets=None) -> pd.DataFrame:
    if D_coh.empty:
        return pd.DataFrame()
    budgets = budgets or sorted(D_coh["budget"].unique())
    rows = []
    for B in budgets:
        sub_b = D_coh[(D_coh["policy"] == policy) & (D_coh["budget"] == B)]
        for st, d in sub_b.groupby("setting"):
            a = d[d["region"] == "all"]
            s0 = a[a["seed"] == a["seed"].min()].iloc[0]
            sl = d[d["region"].str.startswith("slice") & (d["seed"] == a["seed"].min())]
            rows.append(
                {
                    "setting": st,
                    "target": s0["target"],
                    "policy": policy,
                    "budget": B,
                    "delta_cohort_fraud_mean_over_seeds": float(a["delta_target_fraud"].mean()),
                    "sd_over_seeds": float(a["delta_target_fraud"].std(ddof=0)),
                    "seed0_CI95": f"[{s0['ci_lo']:.1f}, {s0['ci_hi']:.1f}]",
                    "seed0_p_boot": float(s0["p_boot"]),
                    "seeds_with_CI_above_0": int((a["ci_lo"] > 0).sum()),
                    "n_seeds": int(len(a)),
                    "slices_with_CI_above_0": int((sl["ci_lo"] > 0).sum()),
                    "delta_false_reviews": float(a["delta_false_reviews"].mean()),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm_over_family"] = holm_correction(df["seed0_p_boot"].values)
    return df
