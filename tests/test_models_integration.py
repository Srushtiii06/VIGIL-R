import numpy as np
import pytest

from src.models import (
    load_model_artifact,
    model_size_bytes,
    pred_cat,
    pred_lgbm,
    pred_logreg,
    pred_xgb,
    save_model_artifact,
    train_risk_models,
    train_xgb_ensemble,
)
from src.training import mlp_predict


def test_all_five_models_train_tune_save_load_and_time(tmp_path):
    rng = np.random.default_rng(42)
    n_train, n_es, n_eval = 240, 80, 100
    d = 12
    X = rng.normal(size=(n_train + n_es + n_eval, d)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * X[:, 2]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=len(X)) < probs).astype(np.int8)

    # Guarantee both classes exist in train and es
    y[:5] = 1
    y[5:10] = 0
    y[n_train : n_train + 5] = 1
    y[n_train + 5 : n_train + 10] = 0

    Xtr, ytr = X[:n_train], y[:n_train]
    Xes, yes = X[n_train : n_train + n_es], y[n_train : n_train + n_es]
    Xev = X[n_train + n_es :]

    out = train_risk_models(
        Xt_train=Xtr,
        y_train=ytr,
        Xt_es=Xes,
        y_es=yes,
        Xd_train=Xtr,
        Xd_es=Xes,
        Xt_eval=Xev,
        Xd_eval=Xev,
        Xt_test=Xev,
        Xd_test=Xev,
        seed=42,
        trees=30,
        cat_iters=30,
        es_rounds=10,
        n_tune=2,
        mlp_epochs=3,
        use_gpu=False,
    )

    expected = {"XGBoost", "LightGBM", "CatBoost", "LogisticRegression", "MLP"}
    assert set(out["models"].keys()) == expected
    assert set(out["preds_eval"].keys()) == expected
    assert set(out["fit_s"].keys()) == expected
    assert set(out["infer_ms"].keys()) == expected
    assert len(out["tune_log"]) >= 5

    pred_fns = {
        "XGBoost": pred_xgb,
        "LightGBM": pred_lgbm,
        "CatBoost": pred_cat,
        "LogisticRegression": pred_logreg,
        "MLP": mlp_predict,
    }

    for name, model in out["models"].items():
        preds = out["preds_eval"][name]
        assert preds.shape == (n_eval,)
        assert np.all((preds >= 0.0) & (preds <= 1.0))
        assert out["fit_s"][name] >= 0.0
        assert out["infer_ms"][name] >= 0.0
        assert model_size_bytes(model) > 0

        saved = save_model_artifact(name, model, tmp_path)
        assert saved.exists()
        reloaded = load_model_artifact(saved)
        reloaded_preds = pred_fns[name](reloaded, Xev)
        assert np.allclose(preds, reloaded_preds, atol=1e-5)

    ens = train_xgb_ensemble(
        Xtr, ytr, Xes, yes, Xev, out["best_hp"]["XGBoost"], trees=25, es_rounds=10, seeds=[42, 43], use_gpu=False
    )
    assert len(ens["models"]) == 2
    assert ens["disagreement_eval"].shape == (n_eval,)
    assert np.all(ens["disagreement_eval"] >= 0.0)


def test_models_do_not_silently_skip_on_error():
    with pytest.raises(Exception):
        train_risk_models(
            Xt_train=np.zeros((10, 4), dtype=np.float32),
            y_train=np.zeros(10, dtype=np.int8),  # single class triggers error
            Xt_es=np.zeros((5, 4), dtype=np.float32),
            y_es=np.zeros(5, dtype=np.int8),
            Xd_train=np.zeros((10, 4), dtype=np.float32),
            Xd_es=np.zeros((5, 4), dtype=np.float32),
            Xt_eval=np.zeros((5, 4), dtype=np.float32),
            Xd_eval=np.zeros((5, 4), dtype=np.float32),
            Xt_test=np.zeros((5, 4), dtype=np.float32),
            Xd_test=np.zeros((5, 4), dtype=np.float32),
            trees=10,
            cat_iters=10,
            es_rounds=5,
            n_tune=1,
            mlp_epochs=1,
        )
