"""Chronological loading, train-only transformations and endpoint resampling.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Methodology (pp. 24-26): data loading and exploration, preprocessing, min-max
    scaling, correlation pruning, PCA, and class balancing by undersampling and SMOTE.
    The paper's bank data is not public; the public ULB credit-card dataset stands in.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

CATS = ["merchant_category", "transaction_type"]
COMPONENTS = [f"V{i}" for i in range(1, 29)]
NUM = [
    "amount",
    "elapsed",
    "hour",
    "weekday",
    "age",
    "latitude",
    "longitude",
    "user_lat",
    "user_lon",
] + COMPONENTS
ULB_HASH = "a0360ce715992212e9ac72d8ccdca97f4be87dc1fdf2bed011358f7ab409a28a"
# creditcard.csv inside the v3 archive (also the file Kaggle mounts as a dataset input).
ULB_CSV_HASH = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def is_ulb(path):
    path = Path(path)
    if path.suffix == ".zip":
        return digest(path) == ULB_HASH
    return path.name == "creditcard.csv" and digest(path) == ULB_CSV_HASH


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    path = Path(path)
    if path.name == "creditcard.csv" and not is_ulb(path):
        raise ValueError("creditcard.csv does not match the ULB v3 hash")
    if is_ulb(path):
        df = pd.read_csv(path)
        assert list(df) == ["Time", *COMPONENTS, "Amount", "Class"]
        assert len(df) == 284807 and df.Class.value_counts().to_dict() == {
            0: 284315,
            1: 492,
        }
        assert np.isfinite(df.to_numpy()).all()
        df.rename(
            columns={"Time": "elapsed", "Amount": "amount", "Class": "fraud"},
            inplace=True,
        )
        df["time"] = pd.to_timedelta(df.elapsed, unit="s")
        df["source_row"] = np.arange(len(df), dtype=np.int32)
        df.sort_values("time", kind="stable", inplace=True, ignore_index=True)
        df["fraud"] = df.fraud.astype("i1")
        return df
    raise ValueError("Expected the ULB credit-card fraud dataset, version 3 (creditcard.csv)")


def splits(df):
    t = df.time.array.asi8
    if (np.diff(t) < 0).any():
        raise ValueError("unordered data")

    def cut(i):
        return int(t.searchsorted(t[i], side="left"))

    n = cut(len(df) * 4 // 5)
    a, b = cut(n // 2), cut(3 * n // 4)
    if not 0 < a < b < n < len(df):
        raise ValueError("insufficient distinct timestamps")
    return [(a, b), (b, n), (n, len(df))]


def histories(df, width):
    """Index matrix. Current event last, prior events strictly earlier, -1 padding."""
    if not df.time.is_monotonic_increasing or width < 1:
        raise ValueError("sorted transactions and positive width required")
    # No identifiers in ULB. Only the arrival stream is observable.
    order = (
        np.argsort(df.account.to_numpy(), kind="stable")
        if "account" in df
        else np.arange(len(df))
    )
    cards = (
        df.account.to_numpy()[order]
        if "account" in df
        else np.zeros(len(df), dtype=np.int8)
    )
    times = df.time.array.asi8[order]
    idx = np.arange(len(df), dtype=np.int32)
    new = np.r_[True, cards[1:] != cards[:-1]]
    start = np.maximum.accumulate(np.where(new, idx, 0))
    tie_start = np.maximum.accumulate(
        np.where(new | np.r_[True, np.diff(times) != 0], idx, 0)
    )
    h = np.full((len(df), width), -1, dtype=np.int32)
    h[:, -1] = idx
    for lag in range(1, width):
        prior = tie_start - lag
        ok = prior >= start
        h[order[ok], -lag - 1] = order[prior[ok]]
    return h


class Features:
    def fit(self, train):
        available = [k for k in NUM + CATS + ["status"] if k in train]
        self.drop = [k for k in available if train[k].isna().mean() > 0.5]
        self.numeric = [k for k in NUM if k in available and k not in self.drop]
        self.cat = [k for k in CATS if k in available and k not in self.drop]
        self.ordinal = "status" in available and "status" not in self.drop
        self.modes = {
            k: train[k].mode().iloc[0]
            for k in self.cat + (["status"] if self.ordinal else [])
        }
        if self.ordinal:
            self.ord = OrdinalEncoder(categories=[["low", "medium", "high"]]).fit(
                train[["status"]].fillna(self.modes)
            )
        if self.cat:
            self.one = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype="f4"
            )
            self.one.fit(train[self.cat].fillna(self.modes))
        self.medians = train[self.numeric].median()
        values = train[self.numeric].fillna(self.medians)
        corr = values.corr().abs()
        self.keep = []
        for k in self.numeric:
            if values[k].nunique() > 1 and all(corr.at[k, j] < 0.95 for j in self.keep):
                self.keep.append(k)
        if not self.keep:
            raise ValueError("no usable numeric fields")
        self.scale = MinMaxScaler(clip=True)
        scaled = self.scale.fit_transform(values[self.keep].astype("f4"))
        self.pca = PCA(n_components=0.95, svd_solver="covariance_eigh").fit(scaled)
        return self

    def transform(self, frame):
        v = frame[self.keep].fillna(self.medians).astype("f4")
        parts = [self.pca.transform(self.scale.transform(v))]
        if self.cat:
            parts.append(
                self.one.transform(frame[self.cat].astype(object).fillna(self.modes))
            )
        if self.ordinal:
            parts.append(self.ord.transform(frame[["status"]].fillna(self.modes)))
        return np.column_stack(parts).astype("f4", copy=False)

    def encode(self, df):
        x = np.zeros((len(df) + 1, self.transform(df.iloc[:1]).shape[1]), dtype="f4")
        for i in range(0, len(df), 65536):
            j = min(len(df), i + 65536)
            x[i:j] = self.transform(df.iloc[i:j])
        return x  # final all-zero row is selected by index -1


def balance(x, history, y_train, seed):
    """Random majority reduction and SMOTE on whole windows, never on the stream."""
    pos, neg = (np.flatnonzero(y_train == v) for v in [1, 0])
    if len(pos) < 2 or len(neg) <= len(pos):
        raise ValueError("training needs at least two frauds and a negative majority")
    target = min(len(neg), 2 * len(pos))
    chosen = np.r_[pos, np.random.default_rng(seed).choice(neg, target, replace=False)]
    h = history[chosen]
    if (h >= len(y_train)).any() or (h > chosen[:, None]).any():
        raise ValueError("future history")
    w = x[h]
    sm = SMOTE(
        sampling_strategy={1: target},
        random_state=seed,
        k_neighbors=min(5, len(pos) - 1),
    )
    data, labels = sm.fit_resample(w.reshape(len(w), -1), y_train[chosen])
    return data.reshape(-1, *w.shape[1:]), labels, chosen
