"""Prepare fold-specific inputs and fit comparison models locally.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Model Selection (pp. 25-26): logistic regression, random forest, GBM and XGBoost.
    Model Training and Evaluation, Performance Metrics, Hyperparameters and Training
    (pp. 26-28). Here the models are scored on a time-ordered 80/20 split of the real
    transactions instead of a random split of the balanced data.
"""

import os

# Apply the thread budget before importing numeric libraries.
os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    NUMEXPR_NUM_THREADS="2",
)
from pathlib import Path
import time
import json
import sys
import argparse
import platform
import itertools
import gc
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier
from transactions import Features, load, histories, splits, digest, balance

GRID = list(itertools.product([0.05, 0.1], [50, 100]))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf8")


def forest_score(model, x):
    """Fraction of trees voting for fraud, as distinct from leaf probabilities."""
    votes = np.zeros(len(x), dtype=np.int32)
    for tree in model.estimators_:
        votes += tree.predict(x).astype(np.int32)
    return votes / len(model.estimators_)


def metrics(y, prob, strict=False, threshold=0.5):
    if not np.all((prob >= 0) & (prob <= 1)) or len(np.unique(y)) != 2:
        raise ValueError("finite [0,1] scores and both classes required")
    hard = prob > threshold if strict else prob >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, hard).ravel())
    return dict(
        accuracy=accuracy_score(y, hard),
        precision=precision_score(y, hard, zero_division=0),
        recall=recall_score(y, hard),
        f1=f1_score(y, hard),
        auc=roc_auc_score(y, prob),
        ap=average_precision_score(y, prob),
        fpr=fp / (fp + tn),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def stats(df):
    return dict(
        n=len(df),
        frauds=int(df.fraud.sum()),
        prevalence=float(df.fraud.mean()),
        accounts=int(df.account.nunique()) if "account" in df else None,
        start=str(df.time.iloc[0]),
        end=str(df.time.iloc[-1]),
    )


def eda(df, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    numeric = df.select_dtypes(include="number").drop(
        columns=["source_row", "account", "time"], errors="ignore"
    )
    numeric.describe().T.to_csv(out / "summary.csv")
    numeric.corr().to_csv(out / "correlation.csv")
    df.isna().mean().to_csv(out / "missing.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    a = numeric.amount.dropna()
    axes[0].hist(a, bins=80, log=True, color="#156b77")
    axes[0].set(xlabel="Amount", ylabel="Transactions (log scale)")
    axes[1].boxplot(
        [numeric.loc[numeric.fraud == i, "amount"].dropna() for i in [0, 1]],
        tick_labels=["Legitimate", "Fraud"],
        flierprops={"markersize": 1, "alpha": 0.2},
    )
    axes[1].set(yscale="symlog", ylabel="Amount (symmetric log scale)")
    fig.suptitle("Training transactions before balancing")
    fig.savefig(out / "distribution.png", dpi=160)
    plt.close(fig)


def prepare(path, out, seed, width, strict_forest=True):
    df = load(path)
    folds = splits(df)
    meta = dict(
        source=str(path),
        sha256=digest(path),
        seed=seed,
        width=width,
        strict_forest=strict_forest,
        python=sys.version,
        platform=platform.platform(),
        command=sys.argv,
        all=stats(df),
        out_of_order_rows=int((df.source_row != np.arange(len(df))).sum()),
        stream="per-account" if "account" in df else "global",
        tied_events=int(
            df.duplicated([k for k in ["account", "time"] if k in df], keep=False).sum()
        ),
        folds=[],
    )
    print(meta, flush=True)
    eda(df.iloc[: folds[-1][0]], out)
    h = histories(df, width)
    np.save(out / "history.npy", h)
    np.save(out / "labels.npy", df.fraud.to_numpy())
    np.save(out / "source_row.npy", df.source_row.to_numpy())
    for i, (n, end) in enumerate(folds):
        train, val = df.iloc[:n], df.iloc[n:end]
        assert train.time.max() < val.time.min()
        if val.fraud.nunique() != 2:
            raise ValueError("single-class evaluation segment")
        pre = Features().fit(train)
        x = pre.encode(df.iloc[:end])
        windows, y, selected = balance(x, h, train.fraud.to_numpy(), seed)
        np.save(out / f"x{i}.npy", x)
        np.savez(out / f"train{i}.npz", windows=windows, y=y, selected=selected)
        joblib.dump(pre, out / f"pre{i}.joblib")
        fold = dict(
            n=n,
            end=end,
            train=stats(train),
            evaluation=stats(val),
            balanced_counts=np.bincount(y).tolist(),
            selection=pre.keep,
            missing_drops=pre.drop,
            nominal=pre.cat,
            pca=pre.pca.explained_variance_ratio_.tolist(),
            features=x.shape[1],
            complete_windows=float((h[n:end, 0] >= 0).mean()),
        )
        meta["folds"].append(fold)
        print(i, fold, flush=True)
        del x, windows
        gc.collect()
    save(out / "manifest.json", meta)


def get_fold(out, i):
    meta = json.loads((out / "manifest.json").read_text())
    fold = meta["folds"][i]
    sl = slice(fold["n"], fold["end"])
    with np.load(out / f"train{i}.npz") as z:
        return (
            z["windows"],
            z["y"],
            np.load(out / f"x{i}.npy", mmap_mode="r"),
            np.load(out / "history.npy", mmap_mode="r")[sl],
            np.load(out / "labels.npy")[sl],
        )


def classical(out):
    config = json.loads((out / "manifest.json").read_text())
    seed = config["seed"]
    strict_forest = config.get("strict_forest", False)
    records = []
    rounds = []
    grid = {p: [] for p in GRID}
    for i in range(3):
        w, y, x, h, truth = get_fold(out, i)
        train = np.ascontiguousarray(w[:, -1])
        test = x[h[:, -1]]
        final = i == 2

        def fit(name, model, **kwargs):
            t = time.perf_counter()
            model.fit(train, y, **kwargs)
            train_s = time.perf_counter() - t
            t = time.perf_counter()
            pred = (
                forest_score(model, test)
                if name == "RF" and strict_forest
                else model.predict_proba(test)[:, 1]
            )
            record = dict(
                fold=i,
                model=name,
                fit_s=train_s,
                predict_s=time.perf_counter() - t,
                **metrics(truth, pred, strict=name == "RF" and strict_forest),
            )
            records.append(record)
            print(record, flush=True)
            if final:
                joblib.dump(model, out / (name + ".joblib"), compress=2)
                np.save(out / (name + ".npy"), pred)
            return record["ap"]

        fit("Logistic", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))
        fit("RF", RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed))
        selected = max(grid, key=lambda key: np.mean(grid[key])) if final else None
        for rate, trees in [selected] if final else GRID:
            ap = fit(
                "GBM" if final else f"GBM_{rate}_{trees}",
                GradientBoostingClassifier(
                    learning_rate=rate, n_estimators=trees, random_state=seed
                ),
            )
            grid[(rate, trees)].append(ap)
        ntrees = int(np.ceil(np.median(rounds))) if final else 400
        xgb = XGBClassifier(
            n_estimators=ntrees,
            max_depth=6,
            learning_rate=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
            eval_metric="aucpr",
            early_stopping_rounds=None if final else 15,
        )
        fit(
            "XGBoost",
            xgb,
            **({} if final else dict(eval_set=[(test, truth)], verbose=False)),
        )
        if not final:
            rounds.append(xgb.best_iteration + 1)
            save(out / f"xgb_validation{i}.json", xgb.evals_result())
        pd.DataFrame(records).to_csv(out / "classical.csv", index=False)
    save(out / "selected.json", dict(gbm=selected, xgb_best=rounds, xgb_refit=ntrees))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--out", type=Path, default=Path("results/chronological/seed42"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=8)
    p.add_argument(
        "--stage",
        choices=["prepare", "classical", "neural", "report", "all"],
        default="all",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for stage in (
        ["prepare", "classical", "neural", "report"]
        if args.stage == "all"
        else [args.stage]
    ):
        print(stage, time.ctime(), flush=True)
        if stage == "prepare":
            prepare(args.data, args.out, args.seed, args.width)
        elif stage == "classical":
            classical(args.out)
        elif stage == "neural":
            from neural import train

            train(args.out)
        else:
            from report import report

            report(args.out)
        print("Finished", stage, time.ctime(), flush=True)
