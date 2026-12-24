"""Metrics and comparison tables from saved predictions. No model selection here.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Performance Metrics (pp. 26, 28) and the published results table (p. 28), stored
    in PAPER. paper_checks() tests whether each published row fits one test set.
"""

import json
import itertools
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from run import metrics

PAPER = pd.DataFrame.from_dict(
    {
        "Logistic": [0.713, 0.558, 0.421, 0.480, 0.67],
        "RF": [0.886, 0.785, 0.733, 0.758, 0.81],
        "GBM": [0.902, 0.813, 0.765, 0.788, 0.85],
        "XGBoost": [0.925, 0.845, 0.802, 0.823, 0.87],
        "LSTM": [0.985, 0.872, 0.847, 0.859, 0.94],
    },
    orient="index",
    columns=["accuracy", "precision", "recall", "f1", "auc"],
)
COLORS = ["#325488", "#1b786c", "#c46d1b", "#8b5576", "#aa2939", "#7e878e"]


def implied(a, p, r):
    q = (1 - a) / (1 - 2 * r + r / p)
    return q, q * r * (1 - p) / p / (1 - q), 2 * p * r / (p + r)


def paper_checks():
    records = []
    for model, row in PAPER.iterrows():
        a, p, r = row.iloc[:3]
        interval = np.array(
            [
                implied(a + i, p + j, r + k)
                for i, j, k in itertools.product([-0.0005, 0.0005], repeat=3)
            ]
        )
        record = dict(model=model)
        for key, x, low, high in zip(
            ["prevalence", "fpr", "harmonic"],
            implied(a, p, r),
            interval.min(axis=0),
            interval.max(axis=0),
        ):
            record.update({key: x, key + "_low": low, key + "_high": high})
        records.append(record)
    return pd.DataFrame(records).set_index("model")


def report(out):
    out = Path(out)
    meta = json.loads((out / "manifest.json").read_text())
    n = meta["folds"][-1]["n"]
    y = np.load(out / "labels.npy")[n:]
    names = list(PAPER.index) + ["Current"]
    predictions = {name: np.load(out / (name + ".npy")) for name in names}
    predictions["NoAlerts"] = np.zeros(len(y))
    frame = pd.DataFrame.from_dict(
        {
            k: metrics(y, v, strict=k == "RF" and meta.get("strict_forest", False))
            for k, v in predictions.items()
        },
        orient="index",
    )
    frame.to_csv(out / "metrics.csv")
    print(frame.to_string())
    frame.loc[PAPER.index, PAPER.columns].sub(PAPER).to_csv(out / "difference.csv")
    PAPER.to_csv(out / "published.csv")
    checks = paper_checks()
    checks.to_csv(out / "consistency.csv")
    print(checks.to_string())
    pd.DataFrame(
        dict(row=np.load(out / "source_row.npy")[n:], fraud=y, **predictions)
    ).to_csv(out / "predictions.csv.gz", index=False, float_format="%.17g")
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(11, 4.4))
    for ax, table, title in zip(
        axes,
        [PAPER, frame.loc[PAPER.index, PAPER.columns]],
        [
            "Published  •  page 28",
            "Local  •  " + str(meta["source"]).replace(chr(92), "/").split("/")[-1],
        ],
    ):
        table.plot.bar(ax=ax, rot=0, color=COLORS[:5], width=0.84, legend=False)
        ax.set(ylim=(0, 1.04), title=title)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(
        ncol=5, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08), frameon=False
    )
    fig.suptitle(
        "Different populations and test protocols  •  descriptive comparison only",
        fontsize=11,
    )
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)
    fig, (a, b) = plt.subplots(1, 2, layout="constrained", figsize=(10, 4.5))
    for name, color in zip(names, COLORS):
        fp, tp, _ = roc_curve(y, predictions[name])
        p, r, _ = precision_recall_curve(y, predictions[name])
        a.plot(fp, tp, color=color, label=name, lw=1.5)
        b.step(r, p, where="post", color=color, lw=1.5)
    a.plot([0, 1], [0, 1], ls=":", color="grey")
    b.axhline(y.mean(), ls=":", color="grey")
    a.set(xlabel="False positive rate", ylabel="Fraud recall", title="ROC")
    b.set(xlabel="Fraud recall", ylabel="Fraud precision", title="Precision and recall")
    a.legend(loc="lower right")
    for ax in [a, b]:
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.2)
    fig.savefig(out / "curves.png", dpi=170)
    plt.close(fig)
    fig, (a, b) = plt.subplots(
        1, 2, layout="constrained", figsize=(9, 3.9), sharey=True
    )
    for ax, col, title in [
        (a, "tp", "Frauds detected"),
        (b, "fp", "Legitimate transactions flagged"),
    ]:
        bars = ax.barh(names, frame.loc[names, col], color=COLORS)
        ax.bar_label(bars, padding=4)
        ax.set(title=title, xlim=(0, frame.loc[names, col].max() * 1.20))
        ax.spines[["right", "top"]].set_visible(False)
    a.invert_yaxis()
    fig.suptitle(f"Model alerts  •  {sum(y == 1):,} frauds in {len(y):,} transactions")
    fig.savefig(out / "alerts.png", dpi=150)
    plt.close(fig)
    hist = pd.read_csv(out / "history.csv")
    fig, (a, b) = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for (model, i), g in hist.groupby(["model", "fold"]):
        if i == 2:
            a.plot(g.epoch, g.loss, label=model)
        else:
            b.plot(g.epoch, g.val_ap, label=f"{model} fold {i + 1}")
    for ax, title in [(a, "Refit training loss"), (b, "Validation average precision")]:
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out / "learning.png", dpi=170)
    plt.close(fig)
