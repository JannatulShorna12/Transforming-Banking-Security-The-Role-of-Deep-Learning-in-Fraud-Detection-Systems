"""Aggregate the runs into tables for figures.py: seeds, protocols, bootstrap, EDA.

Reads results/{chronological,paper,random,improved}/seed*/ and writes
results/tables/. Bootstrap intervals resample the seed-42 chronological
holdout transactions with replacement (percentile method).

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Results table (p. 28): the published values become the "published" rows of
    results/tables/protocol_summary.csv. The other tables extend the paper.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from report import PAPER
from run import metrics
from transactions import load

MODELS = ["Logistic", "RF", "GBM", "XGBoost", "LSTM", "Current"]
KEYS = ["accuracy", "precision", "recall", "f1", "auc", "ap", "fpr", "tp", "fp", "fn"]


def seeds(folder):
    return sorted(folder.glob("seed*"), key=lambda p: int(p.name[4:]))


def stack(folder, index_col=0):
    frames = []
    for d in seeds(folder):
        t = pd.read_csv(d / "metrics.csv", index_col=index_col)
        t["seed"] = int(d.name[4:])
        frames.append(t)
    return pd.concat(frames)


def summary(frame, by):
    g = frame.groupby(by)
    numeric = [k for k in KEYS if k in frame]
    out = g[numeric].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["seeds"] = g.size()
    return out


def bootstrap(y, scores, cuts, strict, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in scores}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        if yb.min() == yb.max():
            continue
        for name, s in scores.items():
            sb = s[i]
            hit = sb > cuts[name] if strict.get(name) else sb >= cuts[name]
            tp = np.sum(hit & (yb == 1))
            fp = np.sum(hit & (yb == 0))
            fn = np.sum(~hit & (yb == 1))
            draws[name].append(
                dict(
                    auc=roc_auc_score(yb, sb),
                    ap=average_precision_score(yb, sb),
                    precision=tp / max(tp + fp, 1),
                    recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn),
                )
            )
    rows = []
    for name, d in draws.items():
        d = pd.DataFrame(d)
        s = scores[name]
        hit = s > cuts[name] if strict.get(name) else s >= cuts[name]
        tp, fp, fn = (
            np.sum(hit & (y == 1)),
            np.sum(hit & (y == 0)),
            np.sum(~hit & (y == 1)),
        )
        point = dict(
            auc=roc_auc_score(y, s),
            ap=average_precision_score(y, s),
            precision=tp / max(tp + fp, 1),
            recall=tp / (tp + fn),
            f1=2 * tp / (2 * tp + fp + fn),
        )
        for metric in d:
            rows.append(
                dict(
                    model=name,
                    metric=metric,
                    threshold=cuts[name],
                    estimate=point[metric],
                    low=d[metric].quantile(0.025),
                    high=d[metric].quantile(0.975),
                    resamples=len(d),
                )
            )
    return pd.DataFrame(rows)


def paired(y, scores, cuts, strict, n_boot, ref="Improved", seed=0):
    """Paired bootstrap of ref minus every other model: both scored on the same resamples.

    Uses the same random stream and skip rule as bootstrap(), so the resamples are identical.
    """

    def point(yb, s, name):
        hit = s > cuts[name] if strict.get(name) else s >= cuts[name]
        tp = np.sum(hit & (yb == 1))
        fp = np.sum(hit & (yb == 0))
        fn = np.sum(~hit & (yb == 1))
        return dict(ap=average_precision_score(yb, s), f1=2 * tp / (2 * tp + fp + fn))

    rng = np.random.default_rng(seed)
    others = [m for m in scores if m != ref]
    draws = {m: [] for m in others}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        if yb.min() == yb.max():
            continue
        r = point(yb, scores[ref][i], ref)
        for m in others:
            o = point(yb, scores[m][i], m)
            draws[m].append({k: r[k] - o[k] for k in r})
    r = point(y, scores[ref], ref)
    rows = []
    for m in others:
        d = pd.DataFrame(draws[m])
        o = point(y, scores[m], m)
        for k in d:
            rows.append(
                dict(
                    reference=ref,
                    model=m,
                    metric=k,
                    difference=r[k] - o[k],
                    low=d[k].quantile(0.025),
                    high=d[k].quantile(0.975),
                    share_above_zero=float((d[k] > 0).mean()),
                    resamples=len(d),
                )
            )
    return pd.DataFrame(rows)


def main(root, data, n_boot):
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    chrono = stack(root / "chronological")
    chrono.index.name = "model"
    chrono.to_csv(tables / "chronological_by_seed.csv")
    summary(chrono.reset_index(), "model").to_csv(tables / "chronological_summary.csv")
    parts = []
    for protocol in ["paper", "random"]:
        t = stack(root / protocol)
        t.index.name = "model"
        t["protocol"] = protocol
        t.to_csv(tables / f"{protocol}_by_seed.csv")
        parts.append(t.reset_index())
        info = [json.loads((d / "info.json").read_text()) for d in seeds(root / protocol)]
        pd.DataFrame(info).drop(columns=["selection"]).to_csv(
            tables / f"{protocol}_info.csv", index=False
        )
    c = chrono.reset_index()
    c["protocol"] = "chronological"
    parts.append(c[c.model.isin(MODELS)])
    published = PAPER.reset_index(names="model")
    published["protocol"] = "published"
    published["seed"] = 0
    parts.append(published)
    allp = pd.concat(parts, ignore_index=True)
    summary(allp, ["protocol", "model"]).to_csv(tables / "protocol_summary.csv")

    # Paper protocol scored on its real test rows only (SMOTE-generated frauds removed).
    rows = []
    for d in seeds(root / "paper"):
        pred = pd.read_csv(d / "predictions.csv.gz")
        real = pred[~pred.synthetic.astype(bool)]
        y_real = real.fraud.to_numpy()
        for m in MODELS:
            rows.append(dict(model=m, seed=int(d.name[4:]), rows=len(real), frauds=int(y_real.sum()),
                             prevalence=float(y_real.mean()),
                             **metrics(y_real, real[m].to_numpy(), strict=m == "RF")))
    real = pd.DataFrame(rows)
    real.to_csv(tables / "paper_real_rows_by_seed.csv", index=False)
    summary(real, "model").join(real.groupby("model").prevalence.agg(["min", "max"]).add_prefix("prevalence_")).to_csv(
        tables / "paper_real_rows_summary.csv")

    improved = stack(root / "improved", index_col=None)
    improved.to_csv(tables / "improved_by_seed.csv", index=False)
    summary(improved, ["model", "rule"]).to_csv(tables / "improved_summary.csv")

    # Bootstrap on the seed-42 holdout: paper models at 0.5, improved at its validation threshold.
    base = root / "chronological" / "seed42"
    pred = pd.read_csv(base / "predictions.csv.gz")
    y = pred.fraud.to_numpy()
    scores = {m: pred[m].to_numpy() for m in MODELS}
    cuts = {m: 0.5 for m in MODELS}
    imp = pd.read_csv(root / "improved" / "seed42" / "predictions.csv.gz")
    sel = json.loads((root / "improved" / "seed42" / "selection.json").read_text())
    assert (imp.row.to_numpy() == pred.row.to_numpy()).all()
    scores["Improved"] = imp[sel["selected"]].to_numpy()
    cuts["Improved"] = sel["thresholds"][sel["selected"]]
    bootstrap(y, scores, cuts, {"RF": True}, n_boot).to_csv(
        tables / "bootstrap_seed42.csv", index=False
    )
    paired(y, scores, cuts, {"RF": True}, n_boot).to_csv(
        tables / "bootstrap_paired_seed42.csv", index=False
    )

    # Two-by-two on the seed-42 holdout, all fitted on the earliest 60%: training data
    # (SMOTE-balanced PCA windows from development.py, or every row with raw features from
    # improved.py) x alert threshold (0.5, or the validation-F1 threshold of that model).
    dev = pd.read_csv(root / "development" / "test.csv")
    dev = dev[dev.model == "XGBoost"].set_index("rule")
    raw = pd.read_csv(root / "improved" / "seed42" / "metrics.csv")
    raw = raw[raw.model == "XGBoost_raw"].set_index("rule")
    keep = ["threshold", "precision", "recall", "f1", "ap", "fp", "tp"]
    grid = [
        ("smote_pca", "0.5", dev.loc["raw", keep]),
        ("smote_pca", "validation_f1", dev.loc["f1", keep]),
        ("all_rows_raw", "0.5", raw.loc["default", keep]),
        ("all_rows_raw", "validation_f1", raw.loc["validation_f1", keep]),
    ]
    pd.DataFrame(
        [dict(training=tr, rule=rule, **row.to_dict()) for tr, rule, row in grid]
    ).to_csv(tables / "gain_decomposition_seed42.csv", index=False)

    # Fraud value caught on the seed-42 holdout at each model's operating threshold.
    df = load(data)
    amount = df.set_index("source_row").amount.reindex(pred.row).to_numpy()
    rows = []
    for name, s in scores.items():
        hit = s > cuts[name] if name == "RF" else s >= cuts[name]
        rows.append(
            dict(
                model=name,
                threshold=cuts[name],
                fraud_amount=amount[y == 1].sum(),
                caught_amount=amount[(y == 1) & hit].sum(),
                alerts=int(hit.sum()),
                frauds_caught=int((hit & (y == 1)).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(tables / "fraud_amount_seed42.csv", index=False)

    # Dataset overview.
    hours = (df.elapsed // 3600).astype(int)
    pd.DataFrame(
        dict(transactions=hours.value_counts().sort_index(), frauds=df.fraud.groupby(hours).sum())
    ).rename_axis("hour").to_csv(tables / "eda_hourly.csv")
    q = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    df.groupby("fraud").amount.quantile(q).unstack().to_csv(tables / "eda_amount_quantiles.csv")
    df.groupby("fraud").size().rename("transactions").to_csv(tables / "eda_class.csv")
    edges = np.r_[0, np.geomspace(0.5, 30000, 60)]
    pd.DataFrame(
        dict(
            low=edges[:-1],
            high=edges[1:],
            legitimate=np.histogram(df.amount[df.fraud == 0], edges)[0],
            fraud=np.histogram(df.amount[df.fraud == 1], edges)[0],
        )
    ).to_csv(tables / "eda_amount_hist.csv", index=False)
    meta = json.loads((base / "manifest.json").read_text())
    t = df.elapsed.to_numpy() / 3600
    bounds = [0] + [f["n"] for f in meta["folds"]] + [len(df)]
    segs = []
    for name, (a, b) in zip(
        ["train-1", "eval-1", "eval-2", "test"], zip(bounds[:-1], bounds[1:])
    ):
        segs.append(
            dict(
                segment=name,
                start_row=a,
                end_row=b,
                start_hour=t[a],
                end_hour=t[b - 1],
                transactions=b - a,
                frauds=int(df.fraud.iloc[a:b].sum()),
            )
        )
    pd.DataFrame(segs).to_csv(tables / "timeline.csv", index=False)
    print(pd.read_csv(tables / "protocol_summary.csv").round(4).to_string())
    print(pd.read_csv(tables / "bootstrap_seed42.csv").round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    main(a.results, a.data, a.bootstrap)
