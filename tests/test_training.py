import numpy as np
from src.training import (
    train_mlp,
    mlp_predict,
    mc_dropout_predict,
    train_ae,
    ae_score,
    train_svdd,
    svdd_score,
    n_params,
)


def test_torch_models_mlp_mc_ae_svdd():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 10)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)

    X_train, y_train = X[:150], y[:150]
    X_val, y_val = X[150:], y[150:]

    mlp = train_mlp(X_train, y_train, X_val, y_val, seed=42, epochs=3)
    predictions = mlp_predict(mlp, X_val)
    assert predictions.shape == (50,)
    assert np.all((predictions >= 0) & (predictions <= 1))

    mean, variance = mc_dropout_predict(mlp, X_val, passes=5)
    assert mean.shape == (50,)
    assert variance.shape == (50,)
    assert np.all(variance >= 0)

    ae = train_ae(X_train, seed=42, epochs=3, max_rows=150)
    ae_scores = ae_score(ae, X_val)
    assert ae_scores.shape == (50,)
    assert np.all(ae_scores >= 0)

    svdd = train_svdd(X_train, seed=42, epochs=3, max_rows=150)
    svdd_scores = svdd_score(svdd, X_val)
    assert svdd_scores.shape == (50,)
    assert np.all(svdd_scores >= 0)

    assert n_params(mlp) > 0
    assert n_params(ae) > 0
    assert n_params(svdd) > 0
