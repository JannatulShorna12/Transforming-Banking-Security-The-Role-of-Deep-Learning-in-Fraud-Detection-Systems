"""Improved detector on the chronological timeline. Test labels play no part in selection.

The split matches run.py's last two folds: fit on transactions before the 60%
time point, validate on the next 20%, test on the final 20% (the same
56,962-transaction holdout that run.py scores). Candidates use the raw ULB
inputs (V1-V28, log amount, time of day) with class weighting in place of
SMOTE and PCA. Validation average precision picks the model family and its
hyperparameters. Validation F1 picks the alert threshold. The test period is
then scored once, at the default 0.5 cut-off and at the chosen threshold.

The same holdout was inspected in an earlier analysis, so it is not
a pristine test set for design choices made afterwards. Every choice below is
made on the validation period only.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Not in the paper. An improved detector scored on the same holdout as run.py, for
    comparison with the paper's five models.
"""

import os

os.environ.update(
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    NUMEXPR_NUM_THREADS="4",
)
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier

from development import choices
from run import metrics, save
from transactions import COMPONENTS, load, splits

NAMES = COMPONENTS + ["log_amount", "hour_sin", "hour_cos"]


def features(df):
    angle = 2 * np.pi * (df.elapsed.to_numpy() % 86400) / 86400
    return np.column_stack(
        [
            df[COMPONENTS].to_numpy(),
            np.log1p(df.amount.to_numpy()),
            np.sin(angle),
            np.cos(angle),
        ]
    ).astype("f4")


def run_seed(df, seed, out, explain=False):
    t0 = time.perf_counter()
    (fit_end, val_end), (_, test_end) = splits(df)[1:]
    fit, val, test = slice(0, fit_end), slice(fit_end, val_end), slice(val_end, test_end)
    x, y = features(df), df.fraud.to_numpy()
    z = StandardScaler().fit(x[fit]).transform(x)
    ratio = float((y[fit] == 0).sum() / (y[fit] == 1).sum())
    grid, best = [], {}

    def keep(family, model, s, **config):
        ap = average_precision_score(y[val], s)
        grid.append(dict(family=family, val_ap=ap, **config))
        if family not in best or ap > best[family][0]:
            best[family] = (ap, model, s, config)

    for c in [0.01, 0.1, 1.0, 10.0]:
        for weight in [None, "balanced"]:
            model = LogisticRegression(
                C=c, class_weight=weight, max_iter=5000, random_state=seed
            ).fit(z[fit], y[fit])
            keep("Logistic", model, model.predict_proba(z[val])[:, 1], C=c, class_weight=str(weight))
    for depth in [3, 5, 7]:
        for label, spw in [("1", 1.0), ("sqrt", np.sqrt(ratio)), ("full", ratio)]:
            model = XGBClassifier(
                n_estimators=2000,
                learning_rate=0.05,
                max_depth=depth,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                tree_method="hist",
                eval_metric="aucpr",
                early_stopping_rounds=100,
                n_jobs=4,
                random_state=seed,
            ).fit(x[fit], y[fit], eval_set=[(x[val], y[val])], verbose=False)
            keep(
                "XGBoost",
                model,
                model.predict_proba(x[val])[:, 1],
                max_depth=depth,
                scale_pos_weight=label,
                trees=int(model.best_iteration + 1),
            )
    lr, xgb = best["Logistic"][1], best["XGBoost"][1]
    validation = {
        "Logistic_raw": best["Logistic"][2],
        "XGBoost_raw": best["XGBoost"][2],
    }
    validation["Blend"] = (validation["Logistic_raw"] + validation["XGBoost_raw"]) / 2
    grid.append(
        dict(family="Blend", val_ap=average_precision_score(y[val], validation["Blend"]))
    )
    scores = {
        "Logistic_raw": lr.predict_proba(z[test])[:, 1],
        "XGBoost_raw": xgb.predict_proba(x[test])[:, 1],
    }
    scores["Blend"] = (scores["Logistic_raw"] + scores["XGBoost_raw"]) / 2
    val_ap = {k: average_precision_score(y[val], v) for k, v in validation.items()}
    selected = max(val_ap, key=val_ap.get)
    rows = []
    for name, s in scores.items():
        cut = choices(y[val], validation[name])["f1"]
        for rule, threshold in [("default", 0.5), ("validation_f1", cut)]:
            rows.append(
                dict(
                    model=name,
                    rule=rule,
                    threshold=threshold,
                    selected=name == selected,
                    val_ap=val_ap[name],
                    **metrics(y[test], s, threshold=threshold),
                )
            )
    folder = out / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(folder / "candidates.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(
        dict(
            row=df.source_row.to_numpy()[test],
            fraud=y[test],
            amount=df.amount.to_numpy()[test],
            **scores,
        )
    ).to_csv(folder / "predictions.csv.gz", index=False, float_format="%.17g")
    save(
        folder / "selection.json",
        dict(
            seed=seed,
            fit=[0, fit_end],
            validation=[fit_end, val_end],
            test=[val_end, test_end],
            fit_frauds=int(y[fit].sum()),
            validation_frauds=int(y[val].sum()),
            test_frauds=int(y[test].sum()),
            selected=selected,
            validation_ap=val_ap,
            logistic=best["Logistic"][3],
            xgboost=best["XGBoost"][3],
            thresholds={r["model"]: r["threshold"] for r in rows if r["rule"] != "default"},
            seconds=time.perf_counter() - t0,
        ),
    )
    if explain:
        booster = xgb.get_booster()
        contrib = booster.predict(
            DMatrix(x[test], feature_names=NAMES),
            pred_contribs=True,
            iteration_range=(0, xgb.best_iteration + 1),
        )[:, :-1]
        truth = y[test]
        rng = np.random.default_rng(seed)
        pick = np.r_[
            np.flatnonzero(truth == 1),
            rng.choice(np.flatnonzero(truth == 0), 3000, replace=False),
        ]
        np.savez_compressed(
            folder / "shap.npz",
            names=np.array(NAMES),
            mean_abs=np.abs(contrib).mean(axis=0),
            mean_abs_fraud=np.abs(contrib[truth == 1]).mean(axis=0),
            values=contrib[pick].astype("f4"),
            data=x[test][pick],
            labels=truth[pick],
        )
    print(seed, "selected", selected, f"{time.perf_counter() - t0:.0f}s", flush=True)
    print(table[["model", "rule", "precision", "recall", "f1", "auc", "ap"]].round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--out", type=Path, default=Path("results/improved"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = p.parse_args()
    frame = load(a.data)
    for s in a.seeds:
        run_seed(frame, s, a.out, explain=s == a.seeds[0])
