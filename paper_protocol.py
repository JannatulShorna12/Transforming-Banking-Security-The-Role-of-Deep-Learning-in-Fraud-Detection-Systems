"""Paper-literal and random-split protocols, for comparison with run.py.

paper   Al-Imran et al. (2024, pp.24-26) describe scaling, undersampling, SMOTE
        and PCA before an 80/20 split of "the balanced dataset". Read literally,
        the test set is balanced and part of its frauds are SMOTE interpolations
        between real frauds. Neighbours come from both sides of the split, so
        synthetic training frauds carry information from real test frauds and
        synthetic test frauds from real training frauds. Every transformation is fitted on the full dataset,
        as the described order implies. Hyperparameters are chosen on an inner
        10% split of the balanced training data.
random  Random stratified 80/20 split of the real transactions first. Scaling,
        PCA, undersampling and SMOTE use training rows only and the test set
        keeps the natural fraud rate. Hyperparameters are chosen on an inner
        split of real training rows at the natural fraud rate.

run.py implements the third, chronological protocol. Models, inputs and
hyperparameter grids match run.py and neural.py: the four classical models see
the current transaction, the LSTM sees it with the seven preceding arrivals.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Methodology (pp. 24-26) and Model Training and Evaluation (p. 26), in the order the
    paper describes them: scaling, PCA and balancing on the whole dataset, then an
    80/20 split. The results are compared with the published table (p. 28).
"""

import os

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    NUMEXPR_NUM_THREADS="2",
)
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from xgboost import XGBClassifier

from neural import Network
from run import GRID, forest_score, metrics, save
from transactions import Features, histories, load

MODELS = ["Logistic", "RF", "GBM", "XGBoost", "LSTM", "Current"]


def balance_rows(x, h, y, rows, seed):
    """Undersample legitimate rows to twice the frauds, then SMOTE frauds to parity.

    Same ratio and SMOTE settings as transactions.balance, for arbitrary rows.
    imblearn appends synthetic samples after the originals.
    """
    rows = np.asarray(rows)
    pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
    target = min(len(neg), 2 * len(pos))
    chosen = np.r_[pos, np.random.default_rng(seed).choice(neg, target, replace=False)]
    w = x[h[chosen]]
    sm = SMOTE(
        sampling_strategy={1: target},
        random_state=seed,
        k_neighbors=min(5, len(pos) - 1),
    )
    data, labels = sm.fit_resample(w.reshape(len(w), -1), y[chosen])
    extra = len(data) - len(chosen)
    source = np.r_[chosen, np.full(extra, -1)]
    return data.reshape(-1, *w.shape[1:]).astype("f4"), labels, source


@torch.no_grad()
def score_lstm(model, w):
    model.eval()
    return np.concatenate(
        [
            torch.sigmoid(model(torch.as_tensor(np.ascontiguousarray(w[i : i + 4096]))))
            .numpy()
            for i in range(0, len(w), 4096)
        ]
    )


def train_lstm(w, y, epochs, seed, valid=None, patience=5):
    """Batch 64, Adam 1e-3, BCE, as neural.py. Early stopping on validation AP."""
    torch.manual_seed(seed)
    train = torch.as_tensor(np.ascontiguousarray(w))
    target = torch.as_tensor(y, dtype=torch.float32)
    model = Network(train.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    lossfn = nn.BCEWithLogitsLoss()
    best, stop, trace = -1.0, epochs, []
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(target)).split(64):
            opt.zero_grad(set_to_none=True)
            lossfn(model(train[index]), target[index]).backward()
            opt.step()
        if valid is not None:
            ap = average_precision_score(valid[1], score_lstm(model, valid[0]))
            trace.append(ap)
            if ap > best:
                best, stop = ap, epoch
            if epoch - stop >= patience:
                break
    return model, stop, trace


def select(w, y, valid, seed):
    """Choose GBM grid point, XGBoost rounds and LSTM epochs on the validation set."""
    vx, vy = valid
    cur, vcur = np.ascontiguousarray(w[:, -1]), np.ascontiguousarray(vx[:, -1])
    grid = {}
    for rate, trees in GRID:
        model = GradientBoostingClassifier(
            learning_rate=rate, n_estimators=trees, random_state=seed
        ).fit(cur, y)
        grid[f"{rate}_{trees}"] = average_precision_score(
            vy, model.predict_proba(vcur)[:, 1]
        )
    best = max(grid, key=grid.get)
    xgb = XGBClassifier(
        n_estimators=400,
        early_stopping_rounds=15,
        **XGB,
        random_state=seed,
    ).fit(cur, y, eval_set=[(vcur, vy)], verbose=False)
    chosen = dict(
        gbm=[float(v) for v in best.split("_")],
        gbm_grid=grid,
        xgb_trees=int(xgb.best_iteration + 1),
    )
    for name, width in [("LSTM", w.shape[1]), ("Current", 1)]:
        _, stop, trace = train_lstm(
            w[:, -width:], y, 50, seed, (vx[:, -width:], vy)
        )
        chosen[name] = dict(epochs=int(stop), validation_ap=trace)
    return chosen


XGB = dict(
    max_depth=6,
    learning_rate=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=2,
    eval_metric="aucpr",
)


def fit_score(w, y, test, chosen, seed):
    cur, tcur = np.ascontiguousarray(w[:, -1]), np.ascontiguousarray(test[:, -1])
    out = {}
    out["Logistic"] = (
        LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        .fit(cur, y)
        .predict_proba(tcur)[:, 1]
    )
    forest = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed)
    out["RF"] = forest_score(forest.fit(cur, y), tcur)
    rate, trees = chosen["gbm"]
    out["GBM"] = (
        GradientBoostingClassifier(
            learning_rate=rate, n_estimators=int(trees), random_state=seed
        )
        .fit(cur, y)
        .predict_proba(tcur)[:, 1]
    )
    out["XGBoost"] = (
        XGBClassifier(n_estimators=chosen["xgb_trees"], **XGB, random_state=seed)
        .fit(cur, y)
        .predict_proba(tcur)[:, 1]
    )
    for name, width in [("LSTM", w.shape[1]), ("Current", 1)]:
        model, _, _ = train_lstm(
            w[:, -width:], y, max(1, chosen[name]["epochs"]), seed
        )
        out[name] = score_lstm(model, test[:, -width:])
    return out


def paper(df, x_all, h, seed):
    y = df.fraud.to_numpy()
    w, labels, source = balance_rows(x_all, h, y, np.arange(len(df)), seed)
    idx = np.arange(len(labels))
    train, test = train_test_split(
        idx, test_size=0.2, stratify=labels, random_state=seed
    )
    inner, valid = train_test_split(
        train, test_size=0.1, stratify=labels[train], random_state=seed
    )
    chosen = select(w[inner], labels[inner], (w[valid], labels[valid]), seed)
    scores = fit_score(w[train], labels[train], w[test], chosen, seed)
    origin = source[test]
    frame = pd.DataFrame(
        dict(
            row=np.where(origin >= 0, df.source_row.to_numpy()[np.maximum(origin, 0)], -1),
            fraud=labels[test],
            synthetic=source[test] < 0,
            **scores,
        )
    )
    info = dict(
        balanced_rows=int(len(labels)),
        balanced_frauds=int(labels.sum()),
        synthetic_frauds=int((source < 0).sum()),
        test_rows=int(len(test)),
        test_frauds=int(labels[test].sum()),
        test_synthetic_frauds=int((source[test] < 0).sum()),
        test_prevalence=float(labels[test].mean()),
    )
    return frame, chosen, info


def random_split(df, h, seed):
    y = df.fraud.to_numpy()
    rows = np.arange(len(df))
    train, test = train_test_split(rows, test_size=0.2, stratify=y, random_state=seed)
    inner, valid = train_test_split(
        train, test_size=0.125, stratify=y[train], random_state=seed
    )
    pre = Features().fit(df.iloc[np.sort(inner)])
    x = pre.encode(df)
    w, labels, _ = balance_rows(x, h, y, inner, seed)
    chosen = select(w, labels, (x[h[valid]], y[valid]), seed)
    pre = Features().fit(df.iloc[np.sort(train)])
    x = pre.encode(df)
    w, labels, _ = balance_rows(x, h, y, train, seed)
    scores = fit_score(w, labels, x[h[test]], chosen, seed)
    frame = pd.DataFrame(
        dict(row=df.source_row.to_numpy()[test], fraud=y[test], synthetic=False, **scores)
    )
    info = dict(
        train_rows=int(len(train)),
        train_frauds=int(y[train].sum()),
        balanced_rows=int(len(labels)),
        test_rows=int(len(test)),
        test_frauds=int(y[test].sum()),
        test_synthetic_frauds=0,
        test_prevalence=float(y[test].mean()),
    )
    return frame, chosen, info


def main(data, out, seeds, width, protocols):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    df = load(data)
    h = histories(df, width)
    x_all = Features().fit(df).encode(df) if "paper" in protocols else None
    for protocol in protocols:
        for seed in seeds:
            t = time.perf_counter()
            if protocol == "paper":
                frame, chosen, info = paper(df, x_all, h, seed)
            else:
                frame, chosen, info = random_split(df, h, seed)
            folder = out / protocol / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            y = frame.fraud.to_numpy()
            table = pd.DataFrame.from_dict(
                {
                    name: metrics(y, frame[name].to_numpy(), strict=name == "RF")
                    for name in MODELS
                },
                orient="index",
            )
            table.to_csv(folder / "metrics.csv")
            frame.to_csv(folder / "predictions.csv.gz", index=False, float_format="%.17g")
            save(
                folder / "info.json",
                dict(
                    protocol=protocol,
                    seed=seed,
                    width=width,
                    seconds=time.perf_counter() - t,
                    selection=chosen,
                    **info,
                ),
            )
            print(protocol, seed, f"{time.perf_counter() - t:.0f}s", flush=True)
            print(table[["accuracy", "precision", "recall", "f1", "auc"]].round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--width", type=int, default=8)
    p.add_argument(
        "--protocols", nargs="+", choices=["paper", "random"], default=["paper", "random"]
    )
    a = p.parse_args()
    main(a.data, a.out, a.seeds, a.width, a.protocols)
