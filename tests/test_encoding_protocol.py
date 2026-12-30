import numpy as np
import pandas as pd
from src.encoding import TabEncoder


def test_tab_encoder_legit_only_dense_stats():
    train = pd.DataFrame({
        "amount": [100.0, 200.0, 9999.0],
        "merchant": ["A", "B", "FRAUD_ONLY"],
    })
    labels = np.array([0, 0, 1])

    encoder = TabEncoder().fit(train)
    Xt = encoder.transform_tree(train)

    legit_mask = labels == 0
    encoder.fit_dense(Xt[legit_mask])

    assert "FRAUD_ONLY" in encoder.cat_map["merchant"]
    assert np.allclose(encoder.med, [150.0, 1 / 3])

    Xd = encoder.transform_dense(Xt)
    assert Xd.shape == (3, 2)
    assert np.isfinite(Xd).all()
