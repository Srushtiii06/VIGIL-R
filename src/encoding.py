
import numpy as np
import pandas as pd


class TabEncoder:

    def fit(self, df):
        self.cols = list(df.columns)

        self.cat_cols = [
            c for c in self.cols
            if not pd.api.types.is_numeric_dtype(df[c])
        ]

        cat_set = set(self.cat_cols)

        self.num_cols = [
            c for c in self.cols
            if c not in cat_set
        ]

        self.cat_map = {}
        self.cat_freq = {}

        for c in self.cat_cols:
            vc = df[c].astype("object").value_counts(dropna=True)

            self.cat_map[c] = {
                k: i for i, k in enumerate(vc.index)
            }

            self.cat_freq[c] = (
                vc / max(1, len(df))
            ).to_dict()

        self.names = (
            self.num_cols
            + [f"{c}__ord" for c in self.cat_cols]
            + [f"{c}__freq" for c in self.cat_cols]
        )

        self.dense_mask = np.array(
            [True] * len(self.num_cols)
            + [False] * len(self.cat_cols)
            + [True] * len(self.cat_cols)
        )

        self.dense_names = [
            name
            for name, mask in zip(self.names, self.dense_mask)
            if mask
        ]

        return self

    def transform_tree(self, df):
        nn = len(self.num_cols)
        nc = len(self.cat_cols)

        out = np.empty(
            (len(df), nn + 2 * nc),
            dtype=np.float32
        )

        if nn:
            out[:, :nn] = df[self.num_cols].to_numpy(
                np.float32,
                na_value=np.nan
            )

        for j, c in enumerate(self.cat_cols):
            s = df[c].astype("object")

            out[:, nn + j] = s.map(
                self.cat_map[c]
            ).to_numpy(
                np.float32,
                na_value=np.nan
            )

            out[:, nn + nc + j] = s.map(
                self.cat_freq[c]
            ).fillna(0).to_numpy(np.float32)

        out[~np.isfinite(out)] = np.nan

        return out

    def fit_dense(self, Xt_legit_train, max_rows=100_000):

        Xd = Xt_legit_train[:, self.dense_mask]

        if len(Xd) > max_rows:
            rng = np.random.default_rng(0)
            Xd = Xd[
                rng.choice(len(Xd), max_rows, replace=False)
            ]

        with np.errstate(all="ignore"):
            self.med = np.nan_to_num(
                np.nanmedian(Xd, axis=0),
                nan=0.0
            )

            Xf = np.where(np.isnan(Xd), self.med, Xd)

            self.mu = Xf.mean(0)
            self.sd = Xf.std(0)

            self.sd[self.sd < 1e-6] = 1.0

        return self

    def transform_dense(self, Xt):

        Xd = Xt[:, self.dense_mask]

        Xd = np.where(
            np.isnan(Xd),
            self.med,
            Xd
        )

        return np.clip(
            (Xd - self.mu) / self.sd,
            -8,
            8
        ).astype(np.float32)
