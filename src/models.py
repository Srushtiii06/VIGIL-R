import io
import logging
from pathlib import Path
import time
import joblib
import numpy as np
import torch
import xgboost as xgb
from xgboost import XGBClassifier
import lightgbm as lgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

from src.metrics import safe_ap
from src.training import MLP, train_mlp, mlp_predict, n_params

logger = logging.getLogger(__name__)

HP_GRID = [
    {"depth": 7, "colsample": 0.6, "min_child": 3},
    {"depth": 9, "colsample": 0.4, "min_child": 5},
    {"depth": 6, "colsample": 0.8, "min_child": 1},
]

LOGREG_C_GRID = [0.1, 0.01, 1.0]
MLP_LR_GRID = [1e-3, 5e-4, 2e-3]

XGB_MAJOR = int(xgb.__version__.split(".")[0])


def compute_scale_pos_weight(y) -> float:
    y_arr = np.asarray(y)
    n_neg = float((y_arr == 0).sum())
    n_pos = float(max(1, (y_arr == 1).sum()))
    return float(np.sqrt(n_neg / n_pos))


def _xgb_device_kwargs(use_gpu: bool) -> dict:
    if not use_gpu:
        return {"device": "cpu"} if XGB_MAJOR >= 2 else {}
    return {"device": "cuda"} if XGB_MAJOR >= 2 else {"tree_method": "gpu_hist"}


def fit_xgb(Xtr, ytr, Xes, yes, seed, hp, trees, es_rounds, use_gpu=False):
    kw = dict(
        n_estimators=trees,
        learning_rate=0.05,
        max_depth=hp["depth"],
        subsample=0.8,
        colsample_bytree=hp["colsample"],
        min_child_weight=hp["min_child"],
        reg_lambda=5.0,
        reg_alpha=0.1,
        scale_pos_weight=compute_scale_pos_weight(ytr),
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        early_stopping_rounds=es_rounds,
        random_state=seed,
        n_jobs=-1,
    )
    kw.update(_xgb_device_kwargs(use_gpu))
    model = XGBClassifier(**kw)
    model.fit(Xtr, ytr, eval_set=[(Xes, yes)], verbose=False)
    return model


def pred_xgb(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float32)


def xgb_contribs(model, X):
    """Native SHAP-style additive contributions (last column is bias)."""
    booster = model.get_booster()
    dmat = xgb.DMatrix(X)
    best_iter = getattr(model, "best_iteration", None)
    if best_iter is not None:
        try:
            return booster.predict(dmat, pred_contribs=True, iteration_range=(0, int(best_iter) + 1))
        except Exception:
            pass
    return booster.predict(dmat, pred_contribs=True)


def fit_lgbm(Xtr, ytr, Xes, yes, seed, hp, trees, es_rounds, use_gpu=False):
    model = LGBMClassifier(
        n_estimators=trees,
        learning_rate=0.05,
        num_leaves=int(min(255, 2 ** hp["depth"] - 1)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=hp["colsample"],
        min_child_samples=20,
        reg_lambda=5.0,
        scale_pos_weight=compute_scale_pos_weight(ytr),
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        Xtr,
        ytr,
        eval_set=[(Xes, yes)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(es_rounds, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def pred_lgbm(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float32)


def fit_cat(Xtr, ytr, Xes, yes, seed, hp, iters, es_rounds, use_gpu=False):
    model = CatBoostClassifier(
        iterations=iters,
        learning_rate=0.08,
        depth=min(8, hp["depth"]),
        loss_function="Logloss",
        eval_metric="AUC",
        scale_pos_weight=compute_scale_pos_weight(ytr),
        random_seed=seed,
        early_stopping_rounds=es_rounds,
        verbose=0,
        thread_count=-1,
        task_type="GPU" if use_gpu else "CPU",
    )
    model.fit(Xtr, ytr, eval_set=(Xes, yes))
    return model


def pred_cat(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float32)


def fit_logreg(Xtr, ytr, seed, C=0.1, max_iter=300):
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(Xtr, ytr)
    return model


def pred_logreg(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float32)


def model_size_bytes(model) -> int:
    if isinstance(model, torch.nn.Module) or (isinstance(model, tuple) and isinstance(model[0], torch.nn.Module)):
        buf = io.BytesIO()
        state = model[0].state_dict() if isinstance(model, tuple) else model.state_dict()
        torch.save(state, buf)
        return int(buf.getbuffer().nbytes)
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return int(buf.getbuffer().nbytes)


def benchmark_inference(pred_fn, X) -> float:
    """Return inference latency in milliseconds per 10,000 rows."""
    t0 = time.perf_counter()
    _ = pred_fn(X)
    elapsed = time.perf_counter() - t0
    return float((elapsed / max(1, len(X))) * 1e7)


def save_model_artifact(name: str, model, models_dir: Path) -> Path:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, MLP):
        path = models_dir / f"{name}.pt"
        in_dim = model.net[0].in_features
        torch.save({"arch": "MLP", "in_dim": in_dim, "state_dict": model.state_dict()}, path)
        return path
    if isinstance(model, torch.nn.Module):
        path = models_dir / f"{name}.pt"
        torch.save({"arch": type(model).__name__, "state_dict": model.state_dict()}, path)
        return path
    if isinstance(model, tuple) and isinstance(model[0], torch.nn.Module):
        path = models_dir / f"{name}.pt"
        net, center = model
        in_dim = net.enc[0].in_features
        torch.save({"arch": "SVDDNet", "in_dim": in_dim, "state_dict": net.state_dict(), "center": center.cpu()}, path)
        return path
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def load_model_artifact(path: Path):
    path = Path(path)
    if path.suffix == ".pt":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("arch") == "MLP":
            m = MLP(payload["in_dim"])
            m.load_state_dict(payload["state_dict"])
            m.eval()
            return m
        return payload
    return joblib.load(path)


def train_risk_models(
    Xt_train,
    y_train,
    Xt_es,
    y_es,
    Xd_train,
    Xd_es,
    Xt_eval,
    Xd_eval,
    Xt_test,
    Xd_test,
    seed: int = 42,
    trees: int = 300,
    cat_iters: int = 300,
    es_rounds: int = 30,
    n_tune: int = 3,
    mlp_epochs: int = 10,
    logreg_max_iter: int = 300,
    use_gpu: bool = False,
):
    """
    Train and tune all five risk models (XGBoost, LightGBM, CatBoost, LogisticRegression, MLP)
    strictly using train for fitting and es for hyperparameter tuning / early stopping.
    Raises immediately if any model fails (never silently skips).
    """
    models = {}
    preds_eval = {}
    fit_times = {}
    infer_ms = {}
    best_hp = {}
    tune_log = []

    tree_specs = [
        ("XGBoost", fit_xgb, pred_xgb, trees),
        ("LightGBM", fit_lgbm, pred_lgbm, trees),
        ("CatBoost", fit_cat, pred_cat, cat_iters),
    ]

    for name, fit_fn, pred_fn, budget in tree_specs:
        logger.info("Training and tuning %s (n_tune=%d, budget=%d, es=%d, gpu=%s)", name, n_tune, budget, es_rounds, use_gpu)
        best = None
        for hp in HP_GRID[:n_tune]:
            t0 = time.perf_counter()
            model = fit_fn(Xt_train, y_train, Xt_es, y_es, seed, hp, budget, es_rounds, use_gpu=use_gpu)
            dt = time.perf_counter() - t0
            es_pred = pred_fn(model, Xt_es)
            ap = safe_ap(y_es, es_pred)
            score = ap if np.isfinite(ap) else -1.0
            tune_log.append({"model": name, "hp": str(hp), "V_es_PR_AUC": ap, "fit_s": dt})
            if best is None or score > best[0]:
                best = (score, model, hp, dt)

        models[name] = best[1]
        best_hp[name] = best[2]
        fit_times[name] = best[3]
        preds_eval[name] = pred_fn(best[1], Xt_eval)
        infer_ms[name] = benchmark_inference(lambda X, m=best[1], fn=pred_fn: fn(m, X), Xt_test)
        logger.info("%s done: best_es_AP=%.4f, fit=%.2fs, infer=%.2f ms/10k", name, best[0], best[3], infer_ms[name])

    # Logistic Regression (tuned on ES PR-AUC)
    logger.info("Training and tuning LogisticRegression (n_tune=%d)", n_tune)
    best_lr = None
    for c_val in LOGREG_C_GRID[:n_tune]:
        t0 = time.perf_counter()
        lr = fit_logreg(Xd_train, y_train, seed=seed, C=c_val, max_iter=logreg_max_iter)
        dt = time.perf_counter() - t0
        ap = safe_ap(y_es, pred_logreg(lr, Xd_es))
        score = ap if np.isfinite(ap) else -1.0
        tune_log.append({"model": "LogisticRegression", "hp": str({"C": c_val}), "V_es_PR_AUC": ap, "fit_s": dt})
        if best_lr is None or score > best_lr[0]:
            best_lr = (score, lr, {"C": c_val}, dt)

    models["LogisticRegression"] = best_lr[1]
    best_hp["LogisticRegression"] = best_lr[2]
    fit_times["LogisticRegression"] = best_lr[3]
    preds_eval["LogisticRegression"] = pred_logreg(best_lr[1], Xd_eval)
    infer_ms["LogisticRegression"] = benchmark_inference(lambda X, m=best_lr[1]: pred_logreg(m, X), Xd_test)
    logger.info("LogisticRegression done: best_es_AP=%.4f, fit=%.2fs, infer=%.2f ms/10k", best_lr[0], best_lr[3], infer_ms["LogisticRegression"])

    # MLP (early stopping on ES PR-AUC inside train_mlp)
    logger.info("Training MLP (epochs=%d, es_selection=PR-AUC)", mlp_epochs)
    t0 = time.perf_counter()
    mlp = train_mlp(Xd_train, y_train, Xd_es, y_es, seed=seed, epochs=mlp_epochs)
    dt_mlp = time.perf_counter() - t0
    ap_mlp = safe_ap(y_es, mlp_predict(mlp, Xd_es))
    tune_log.append({"model": "MLP", "hp": str({"epochs": mlp_epochs, "lr": 1e-3}), "V_es_PR_AUC": ap_mlp, "fit_s": dt_mlp})

    models["MLP"] = mlp
    best_hp["MLP"] = {"epochs": mlp_epochs, "lr": 1e-3}
    fit_times["MLP"] = dt_mlp
    preds_eval["MLP"] = mlp_predict(mlp, Xd_eval)
    infer_ms["MLP"] = benchmark_inference(lambda X, m=mlp: mlp_predict(m, X), Xd_test)
    logger.info("MLP done: es_AP=%.4f, fit=%.2fs, infer=%.2f ms/10k", ap_mlp if np.isfinite(ap_mlp) else -1.0, dt_mlp, infer_ms["MLP"])

    return {
        "models": models,
        "preds_eval": preds_eval,
        "fit_s": fit_times,
        "infer_ms": infer_ms,
        "best_hp": best_hp,
        "tune_log": tune_log,
    }


def train_xgb_ensemble(
    Xt_train,
    y_train,
    Xt_es,
    y_es,
    Xt_eval,
    hp,
    trees: int,
    es_rounds: int,
    seeds: list,
    use_gpu: bool = False,
):
    """Train K independently-seeded XGBoost models with matched hyperparameters."""
    models = []
    eval_preds = []
    for s in seeds:
        m = fit_xgb(Xt_train, y_train, Xt_es, y_es, s, hp, trees, es_rounds, use_gpu=use_gpu)
        models.append(m)
        eval_preds.append(pred_xgb(m, Xt_eval))
    stacked = np.stack(eval_preds, axis=0)
    disagreement = np.std(stacked, axis=0).astype(np.float32)
    mean_pred = np.mean(stacked, axis=0).astype(np.float32)
    return {
        "models": models,
        "member_preds_eval": eval_preds,
        "mean_pred_eval": mean_pred,
        "disagreement_eval": disagreement,
    }
