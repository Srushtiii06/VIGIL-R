import numpy as np
import pandas as pd
from src.encoding import TabEncoder


def test_tab_encoder_unseen_category_and_dense():
    train = pd.DataFrame({
        "amount": [10, 20],
        "category": ["A", "A"],
    })
    all_data = pd.DataFrame({
        "amount": [10, 20, 30],
        "category": ["A", "A", "B"],
    })

    encoder = TabEncoder().fit(train)
    Xt = encoder.transform_tree(all_data)

    assert Xt.shape == (3, 3)
    assert np.isnan(Xt[2, 1])
    assert Xt[2, 2] == 0

    encoder.fit_dense(Xt[:2])
    Xd = encoder.transform_dense(Xt)

    assert Xd.shape == (3, 2)
    assert np.isfinite(Xd).all()
