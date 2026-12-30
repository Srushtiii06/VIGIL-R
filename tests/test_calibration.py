import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.calibration import calibrate_model, get_calibrated_probabilities


def test_calibrate_model_and_probabilities():
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        weights=[0.9, 0.1],
        random_state=42,
    )
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    calibrated_model = calibrate_model(model, X_train, y_train)
    probabilities = get_calibrated_probabilities(calibrated_model, X_test)

    assert len(probabilities) == len(X_test)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert np.isfinite(probabilities).all()
