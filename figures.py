"""Draw every figure in figures/ from results/. Plotting only: no model fitting.

Inputs are the files written by run.py, paper_protocol.py, improved.py and
analysis.py. Colours follow the entity: each model keeps one colour in every
figure, legitimate transactions are grey and frauds red.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Results chart (p. 29): figures 01-03 redraw it from the published values and from
    the two re-runs. The other figures extend the paper.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e8e8e8", "#ffffff"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PAPER_MODELS = ["Logistic", "RF", "GBM", "XGBoost", "LSTM"]
MODELS = PAPER_MODELS + ["Current", "Improved"]
COLOR = dict(zip(MODELS, SLOTS))
LEGIT, FRAUD, FRAUD_LIGHT = "#9c9c9c", "#ec4647", "#f6b3b3"
LABEL = {
    "Logistic": "Logistic regression",
    "RF": "Random forest",
    "GBM": "GBM",
    "XGBoost": "XGBoost",
    "LSTM": "LSTM",
    "Current": "LSTM, current event only",
    "Improved": "Improved",
    "NoAlerts": "Never flag fraud",
}
PAPER_TICK = {
    "Logistic": "Logistic\nregression",
    "RF": "Random\nforest",
    "GBM": "GBM",
    "XGBoost": "XGBoost",
    "LSTM": "LSTM\n(deep learning)",
}
# Seed-aggregated figures: validation may pick a different family per seed.
AGG = {"Improved": "Improved model (validation-selected)"}
METRICS = ["accuracy", "precision", "recall", "f1", "auc"]
METRIC_LABEL = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "auc": "ROC AUC",
    "ap": "Average precision",
}
METRIC_COLOR = dict(zip(METRICS, SLOTS[:5]))
# Values printed in Al-Imran et al. (2024), table p.28 and chart p.29.
PAPER = pd.DataFrame(
    {
        "Logistic": [0.713, 0.558, 0.421, 0.480, 0.67],
        "RF": [0.886, 0.785, 0.733, 0.758, 0.81],
        "GBM": [0.902, 0.813, 0.765, 0.788, 0.85],
        "XGBoost": [0.925, 0.845, 0.802, 0.823, 0.87],
        "LSTM": [0.985, 0.872, 0.847, 0.859, 0.94],
    },
    index=METRICS,
).T
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1b64be", "#84b9f3", "#d9d9d9", "#f4a3a3", "#c8282a"])

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.edgecolor": "#c4c4c4",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def heading(ax, title, subtitle=None, width=115):
    lines = subtitle.count("\n") + 1 if subtitle else 0
    ax.set_title(title, loc="left", pad=6 + 11.5 * lines)
    if subtitle:
        ax.text(
            0,
            1.01,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.3,
            color=MUTED,
            va="bottom",
            ha="left",
        )


def seeds_text(k):
    return f"{k} seed" if k == 1 else f"{k} seeds"


def wrap(text, width=118):
    return "\n".join(textwrap.wrap(text, width))


class Figures:
    def __init__(self, root, out):
        self.root, self.out = Path(root), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        t = self.root / "tables"
        self.chrono = pd.read_csv(t / "chronological_by_seed.csv")
        self.proto = pd.read_csv(t / "protocol_summary.csv")
        self.improved = pd.read_csv(t / "improved_by_seed.csv")
        self.boot = pd.read_csv(t / "bootstrap_seed42.csv")
        self.t = t
        base = self.root / "chronological" / "seed42"
        self.pred = pd.read_csv(base / "predictions.csv.gz")
        self.history = pd.read_csv(base / "history.csv")
        self.sel = json.loads((self.root / "improved" / "seed42" / "selection.json").read_text())
        imp = pd.read_csv(self.root / "improved" / "seed42" / "predictions.csv.gz")
        self.selected = self.sel["selected"]
        self.cut = self.sel["thresholds"][self.selected]
        family = {"XGBoost_raw": "XGBoost", "Logistic_raw": "logistic regression", "Blend": "blend"}
        LABEL["Improved"] = f"Improved {family[self.selected]} (raw features)"
        self.y = self.pred.fraud.to_numpy()
        self.scores = {m: self.pred[m].to_numpy() for m in MODELS[:-1]}
        self.scores["Improved"] = imp[self.selected].to_numpy()
        self.cuts = {m: 0.5 for m in MODELS}
        self.cuts["Improved"] = self.cut
        self.nseeds = self.chrono.seed.nunique()

    def hits(self, name):
        s = self.scores[name]
        return s > self.cuts[name] if name == "RF" else s >= self.cuts[name]

    def save(self, fig, name):
        fig.savefig(self.out / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", name)

    def summary(self, protocol):
        p = self.proto[self.proto.protocol == protocol].set_index("model")
        mean = p[[f"{m}_mean" for m in METRICS]].set_axis(METRICS, axis=1)
        std = p[[f"{m}_std" for m in METRICS]].set_axis(METRICS, axis=1)
        return mean, std, int(p.seeds.max())

    # Figures 1-3: the paper's chart, three ways ----------------------------------
    def paper_bars(self, ax, mean, std=None, auc_digits=2, pct_digits=1):
        x = np.arange(len(PAPER_MODELS))
        width = 0.16
        for j, m in enumerate(METRICS):
            pos = x + (j - 2) * width
            vals = mean.loc[PAPER_MODELS, m].to_numpy(float)
            err = np.zeros_like(vals) if std is None else np.nan_to_num(std.loc[PAPER_MODELS, m].to_numpy(float))
            ax.bar(pos, vals, width * 0.88, color=METRIC_COLOR[m], label=METRIC_LABEL[m], zorder=2)
            if err.any():
                ax.errorbar(pos, vals, yerr=err, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.6, zorder=3)
            for p, v, e in zip(pos, vals, err):
                text = f"{v:.{auc_digits}f}" if m == "auc" else f"{100 * v:.{pct_digits}f}%"
                ax.text(p, v + e + 0.015, text, rotation=90, ha="center", va="bottom", fontsize=6.6, color=TEXT)
        ax.set_xticks(x, [PAPER_TICK[k] for k in PAPER_MODELS])
        ax.set_ylim(0, 1.25)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylabel("Score (AUC on the same 0–1 scale)")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)

    def paper_figures(self):
        info_p = pd.read_csv(self.t / "paper_info.csv")
        tl = pd.read_csv(self.t / "timeline.csv").set_index("segment").loc["test"]
        mp, sp, kp = self.summary("paper")
        mc, sc, kc = self.summary("chronological")
        prev = info_p.test_prevalence.mean()
        syn = (info_p.test_synthetic_frauds / info_p.test_frauds).mean()
        panels = [
            (
                "01_paper_figure_published",
                "A. Published: Al-Imran et al. (2024), table p.28 and chart p.29",
                wrap(
                    "Transcribed from the paper; nothing here was computed. The paper names no dataset release, "
                    "split or code, so these values cannot be re-derived."
                ),
                PAPER,
                None,
                2,
            ),
            (
                "02_paper_figure_paper_protocol",
                "B. Paper protocol re-run on real data: balance first, then random 80/20 split",
                wrap(
                    f"ULB credit-card transactions (284,807 rows, 492 frauds). Undersampling + SMOTE on the whole dataset, "
                    f"then 80/20 split, as described on pp.24–26. Test set: {prev:.0%} fraud, "
                    f"{syn:.0%} of test frauds are synthetic SMOTE rows interpolated between real frauds from both sides of the split. "
                    f"Threshold 0.5. Mean ± sd over {seeds_text(kp)}."
                ),
                mp,
                sp,
                3,
            ),
            (
                "03_paper_figure_chronological",
                "C. Same models on a realistic holdout: chronological split, natural fraud rate",
                wrap(
                    f"Train on the earliest 80% of transactions, test on the latest 20%: {int(tl.transactions):,} real transactions, "
                    f"{int(tl.frauds)} frauds ({tl.frauds / tl.transactions:.2%}). Balancing on training rows only. "
                    f"Threshold 0.5. Mean ± sd over {seeds_text(kc)}."
                ),
                mc,
                sc,
                3,
            ),
        ]
        for name, title, sub, mean, std, digits in panels:
            fig, ax = plt.subplots(figsize=(9.6, 4.6), layout="constrained")
            self.paper_bars(ax, mean, std, auc_digits=digits)
            heading(ax, title, sub)
            ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
            self.save(fig, name)
        fig, axes = plt.subplots(3, 1, figsize=(9.6, 13.2), layout="constrained")
        for ax, (_, title, sub, mean, std, digits) in zip(axes, panels):
            self.paper_bars(ax, mean, std, auc_digits=digits)
            heading(ax, title, sub)
        axes[-1].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        self.save(fig, "00_paper_figure_three_ways")

    # Figure 4: where the gap comes from ------------------------------------------
    def protocol_gap(self):
        order = ["published", "paper", "random", "chronological"]
        ticks = ["Published", "Paper\nprotocol", "Random\nsplit", "Chrono-\nlogical"]
        metrics = ["precision", "recall", "f1", "auc", "accuracy"]
        fig, axes = plt.subplots(1, 5, figsize=(15, 4.3), sharey=True, layout="constrained")
        p = self.proto.set_index(["protocol", "model"])
        for ax, metric in zip(axes, metrics):
            for model in PAPER_MODELS:
                vals = [p.loc[(k, model), f"{metric}_mean"] for k in order]
                errs = [np.nan_to_num(p.loc[(k, model), f"{metric}_std"]) for k in order]
                ax.errorbar(
                    range(4), vals, yerr=errs, color=COLOR[model], marker="o", markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=1, elinewidth=0.8, capsize=0, label=LABEL[model],
                )
            ax.set_xticks(range(4), ticks, fontsize=8.3)
            ax.set_title(METRIC_LABEL[metric], loc="left")
            ax.set_ylim(-0.02, 1.04)
            ax.set_xlim(-0.3, 3.3)
            ax.axvspan(1.5, 3.3, color="#f3f3f3", zorder=0, lw=0)
        axes[0].set_ylabel("Score at threshold 0.5 (AUC threshold-free)")
        axes[0].text(2.4, 1.0, "real fraud rate\nin test", ha="center", va="top", fontsize=7.5, color=MUTED)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.09))
        fig.suptitle(
            "Precision collapses once the test set has the real fraud rate. Ranking quality (AUC) does not.",
            x=0.01, ha="left", fontsize=12, color=TEXT,
        )
        self.save(fig, "04_protocol_gap")

    # Figure 5: dataset -------------------------------------------------------------
    def dataset(self):
        cls = pd.read_csv(self.t / "eda_class.csv").set_index("fraud").transactions
        hist = pd.read_csv(self.t / "eda_amount_hist.csv")
        hourly = pd.read_csv(self.t / "eda_hourly.csv")
        tl = pd.read_csv(self.t / "timeline.csv")
        fig = plt.figure(figsize=(11.5, 8.4), layout="constrained")
        gs = GridSpec(3, 2, figure=fig, height_ratios=[1.1, 1, 1])
        a = fig.add_subplot(gs[0, 0])
        total = cls.sum()
        bars = a.barh(["Fraud", "Legitimate"], [cls[1], cls[0]], color=[FRAUD, LEGIT], height=0.55)
        a.set_xscale("log")
        a.set_xlim(1, total * 40)
        for b, v in zip(bars, [cls[1], cls[0]]):
            a.text(v * 1.3, b.get_y() + b.get_height() / 2, f"{v:,}  ({v / total:.3%})", va="center", fontsize=9, color=TEXT)
        a.set_xlabel("Transactions (log scale)")
        a.grid(axis="y", visible=False)
        heading(a, "Class balance", "1 fraud in every 579 transactions")
        b = fig.add_subplot(gs[0, 1])
        h = hist[hist.low > 0]
        centers = np.sqrt(h.low * h.high)
        for col, color, lab in [("legitimate", LEGIT, "Legitimate"), ("fraud", FRAUD, "Fraud")]:
            b.step(centers, h[col] / hist[col].sum(), where="mid", color=color, label=lab)
        b.set_xscale("log")
        b.set_xlabel("Transaction amount (log scale)")
        b.set_ylabel("Share of class")
        b.legend(loc="upper right")
        heading(b, "Amount", "Frauds cluster at very small and at large amounts")
        names = {"train-1": "train", "eval-1": "validation 1", "eval-2": "validation 2", "test": "test (holdout)"}
        shades = ["#f7f7f7", "#eef4fd", "#e2ecfb", "#fdeeee"]
        for row, col, color, ylabel, title in [
            (1, "transactions", LEGIT, "Transactions per hour", "Transactions over the two recorded days"),
            (2, "frauds", FRAUD, "Frauds per hour", "Frauds over time, with the chronological split used for evaluation"),
        ]:
            ax = fig.add_subplot(gs[row, :])
            for (_, s), shade in zip(tl.iterrows(), shades):
                ax.axvspan(s.start_hour, s.end_hour + 1, color=shade, lw=0, zorder=0)
                if row == 2:
                    ax.text(
                        (s.start_hour + s.end_hour + 1) / 2, 0.97, f"{names[s.segment]}\n{s.frauds} frauds",
                        transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=TEXT,
                    )
            ax.bar(hourly.hour + 0.5, hourly[col], width=0.86, color=color, zorder=2)
            ax.set_xlim(0, 48)
            ax.set_ylabel(ylabel)
            ax.grid(axis="x", visible=False)
            ax.set_xticks(range(0, 49, 6))
            if row == 2:
                ax.set_xlabel("Hours since the first transaction")
                ax.set_ylim(0, hourly.frauds.max() * 1.45)
            heading(ax, title)
        fig.suptitle("ULB credit-card fraud data (Worldline / ULB, v3)", x=0.01, ha="left", fontsize=12.5)
        self.save(fig, "05_dataset_overview")

    # Figure 6: ROC and PR ------------------------------------------------------------
    def curves(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for m in MODELS:
            s = self.scores[m]
            fp, tp, _ = roc_curve(self.y, s)
            p, r, _ = precision_recall_curve(self.y, s)
            lw = 2.6 if m == "Improved" else 1.6
            a.plot(np.maximum(fp, 1e-5), tp, color=COLOR[m], lw=lw)
            b.step(r, p, where="post", color=COLOR[m], lw=lw,
                   label=f"{LABEL[m]}   AUC {roc_auc_score(self.y, s):.3f} · AP {average_precision_score(self.y, s):.3f}")
        a.set_xscale("log")
        a.set_xlim(1e-5, 1)
        a.set_ylim(0, 1.02)
        a.set_xlabel("False positive rate (log scale)")
        a.set_ylabel("Fraud recall (true positive rate)")
        heading(a, "ROC, log-scaled false positive rate", "On a linear axis every curve hugs the corner; the log axis shows the low-alarm region that matters")
        b.axhline(self.y.mean(), ls=":", color=MUTED, lw=1)
        b.text(0.02, self.y.mean() + 0.015, f"base rate {self.y.mean():.2%}", fontsize=7.5, color=MUTED, ha="left")
        b.set_xlim(0, 1.01)
        b.set_ylim(0, 1.02)
        b.set_xlabel("Fraud recall")
        b.set_ylabel("Fraud precision")
        heading(b, "Precision–recall", f"Chronological holdout, seed 42: {self.y.sum()} frauds in {len(self.y):,} transactions")
        h, l = b.get_legend_handles_labels()
        fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.13), fontsize=8.3)
        self.save(fig, "06_roc_pr_curves")

    # Figure 7: confusion matrices -----------------------------------------------------
    def confusion(self):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), layout="constrained")
        for ax, m in zip(axes.flat, MODELS):
            hit, y = self.hits(m), self.y
            cm = np.array([[np.sum(~hit & (y == 0)), np.sum(hit & (y == 0))], [np.sum(~hit & (y == 1)), np.sum(hit & (y == 1))]])
            rate = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rate, cmap=SEQ, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    pct = f"{rate[i, j]:.2%}" if 0 < rate[i, j] < 0.001 else f"{rate[i, j]:.1%}"
                    ax.text(j, i, f"{cm[i, j]:,}\n{pct}", ha="center", va="center", fontsize=9.5,
                            color=SURFACE if rate[i, j] > 0.55 else TEXT)
            ax.set_xticks([0, 1], ["Pass", "Alert"])
            ax.set_yticks([0, 1], ["Legit", "Fraud"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            ax.set_title(f"{LABEL[m]}\nthreshold {self.cuts[m]:.3g}", fontsize=9.5)
        last = axes.flat[-1]
        last.axis("off")
        last.text(0, 0.5, "Rows: actual class\nColumns: model decision\nShade: share of the actual class\n\n"
                  f"Chronological holdout, seed 42\n{self.y.sum()} frauds, {len(self.y) - self.y.sum():,} legitimate",
                  fontsize=9, color=MUTED, va="center")
        fig.suptitle("Confusion matrices on the real holdout (seed 42)", x=0.01, ha="left", fontsize=12.5)
        self.save(fig, "07_confusion_matrices")

    # Figure 8: threshold sweep --------------------------------------------------------
    def thresholds(self):
        names = ["XGBoost", "LSTM", "Improved"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, layout="constrained")
        for ax, m in zip(axes, names):
            p, r, t = precision_recall_curve(self.y, self.scores[m])
            p, r = p[:-1], r[:-1]
            f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
            for vals, metric in [(p, "precision"), (r, "recall"), (f1, "f1")]:
                ax.plot(t, vals, color=METRIC_COLOR[metric], label=METRIC_LABEL[metric], lw=1.8)
            ax.axvline(0.5, color=MUTED, ls="--", lw=1)
            ax.text(0.5, 1.03, "0.5", ha="center", fontsize=7.5, color=MUTED, transform=ax.get_xaxis_transform())
            if m == "Improved":
                ax.axvline(self.cut, color=TEXT, lw=1)
                ax.text(self.cut - 0.01, 1.03, f"chosen on validation: {self.cut:.3g}", ha="right", fontsize=7.5, color=TEXT,
                        transform=ax.get_xaxis_transform())
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Alert threshold")
            ax.set_title(LABEL[m], loc="left", pad=16)
        axes[0].set_ylabel("Score on the seed-42 holdout")
        axes[0].legend(loc="center left")
        fig.suptitle("Threshold choice decides precision. Models trained on SMOTE-balanced data need a cut-off far above 0.5.",
                     x=0.01, ha="left", fontsize=12)
        self.save(fig, "08_threshold_sweep")

    # Figure 9: calibration -------------------------------------------------------------
    def calibration(self):
        edges = np.array([0, 1e-3, 0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 1.0001])
        fig, ax = plt.subplots(figsize=(7, 5.6), layout="constrained")
        grid = np.geomspace(1e-4, 1, 200)
        ax.plot(np.r_[0, grid], np.r_[0, grid], color=MUTED, ls=":", lw=1, label="Perfect calibration")
        for m in ["Logistic", "GBM", "XGBoost", "LSTM", "Improved"]:
            s = self.scores[m]
            idx = np.digitize(s, edges) - 1
            px, py = [], []
            for k in range(len(edges) - 1):
                sel = idx == k
                if sel.sum() >= 30:
                    px.append(s[sel].mean())
                    py.append(self.y[sel].mean())
            ax.plot(px, py, marker="o", markersize=5, color=COLOR[m], label=LABEL[m], markeredgecolor=SURFACE, lw=1.6)
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Mean predicted fraud probability in bin (symlog)")
        ax.set_ylabel("Observed fraud rate in bin (symlog)")
        mid = [self.y[(self.scores[m] >= 0.4) & (self.scores[m] < 0.6)].mean() for m in ["Logistic", "GBM", "XGBoost", "LSTM"]]
        heading(ax, "Calibration on the real holdout (seed 42)",
                wrap(f"Models trained on 50/50 data overstate fraud risk: among holdout transactions they score 0.4–0.6, "
                     f"only {min(mid):.1%}–{max(mid):.1%} are fraud. Bins with fewer than 30 transactions are omitted.", 80))
        ax.legend(loc="upper left", fontsize=8)
        self.save(fig, "09_calibration")

    # Figure 10: score distributions -----------------------------------------------------
    def distributions(self):
        fig, axes = plt.subplots(2, 4, figsize=(13.5, 6), sharex=True, layout="constrained")
        bins = np.linspace(0, 1, 41)
        for ax, m in zip(axes.flat, MODELS):
            s = self.scores[m]
            ax.hist(s[self.y == 0], bins=bins, color=LEGIT, label="Legitimate", log=True)
            ax.hist(s[self.y == 1], bins=bins, color=FRAUD, label="Fraud", log=True, alpha=0.9)
            ax.axvline(self.cuts[m], color=TEXT, lw=1, ls="--")
            ax.set_title(LABEL[m], fontsize=9.5)
            ax.grid(axis="x", visible=False)
        h, l = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(h, l, loc="upper left", fontsize=9)
        axes.flat[-1].text(0, 0.45, "Dashed line: alert threshold\ny axis: transactions (log scale)", color=MUTED, fontsize=9, va="center")
        for ax in axes[1]:
            ax.set_xlabel("Model score")
        fig.suptitle("Score distributions by true class on the real holdout (seed 42)", x=0.01, ha="left", fontsize=12.5)
        self.save(fig, "10_score_distributions")

    # Figure 11: seed stability ----------------------------------------------------------
    def seeds(self):
        imp = self.improved[(self.improved.selected) & (self.improved.rule == "validation_f1")].copy()
        imp["model"] = "Improved"
        frame = pd.concat([self.chrono[self.chrono.model.isin(MODELS)], imp], ignore_index=True)
        metrics = ["ap", "auc", "precision", "recall", "f1"]
        fig, axes = plt.subplots(1, 5, figsize=(15, 4), sharey=True, layout="constrained")
        rng = np.random.default_rng(0)
        for ax, metric in zip(axes, metrics):
            for i, m in enumerate(MODELS):
                v = frame.loc[frame.model == m, metric].to_numpy()
                ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color=MUTED, lw=1.2, zorder=2)
                ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=34, color=COLOR[m], edgecolor=SURFACE, lw=0.8, zorder=3)
            ax.set_title(METRIC_LABEL[metric], loc="left")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, 1.02)
        axes[0].set_yticks(range(len(MODELS)), [AGG.get(m, LABEL[m]) for m in MODELS])
        axes[0].invert_yaxis()
        fig.suptitle(
            f"Run-to-run spread over {seeds_text(self.nseeds)} on the chronological holdout (dots: seeds, bar: mean). "
            "Paper models at threshold 0.5; Improved at its validation threshold.",
            x=0.01, ha="left", fontsize=11.5,
        )
        self.save(fig, "11_seed_stability")

    # Figure 12: bootstrap intervals --------------------------------------------------------
    def bootstrap(self):
        metrics = ["ap", "auc", "f1"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
        b = self.boot.set_index(["model", "metric"])
        for ax, metric in zip(axes, metrics):
            for i, m in enumerate(MODELS):
                r = b.loc[(m, metric)]
                ax.plot([r.low, r.high], [i, i], color=COLOR[m], lw=2.2, solid_capstyle="round")
                ax.scatter([r.estimate], [i], s=40, color=COLOR[m], edgecolor=SURFACE, lw=1.2, zorder=3)
                ax.text(r.high, i - 0.28, f" {r.estimate:.3f}", fontsize=7.5, color=TEXT, va="center")
            ax.set_title(METRIC_LABEL[metric] + (" at operating threshold" if metric == "f1" else ""), loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
        axes[0].invert_yaxis()
        n = int(self.boot.resamples.max())
        auc = self.boot[self.boot.metric == "auc"]
        overlap = auc.low.max() <= auc.high.min()
        note = "every AUC interval overlaps every other." if overlap else "intervals are wide."
        fig.suptitle(
            f"95% bootstrap intervals ({n:,} resamples of the seed-42 holdout). With only {self.y.sum()} test frauds, {note}",
            x=0.01, ha="left", fontsize=11.5,
        )
        self.save(fig, "12_bootstrap_intervals")

    # Figure 13: alert budget ---------------------------------------------------------------
    def budget(self):
        fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
        total = self.y.sum()
        for m in MODELS:
            s = self.scores[m]
            order = np.argsort(-s, kind="stable")
            ss, yy = s[order], self.y[order]
            ends = np.r_[ss[:-1] != ss[1:], True]
            k = np.r_[0, np.flatnonzero(ends) + 1]
            tp = np.r_[0, yy.cumsum()[ends]]
            grid = np.arange(1, len(s) + 1)
            # Expected frauds caught if tied scores are reviewed in random order.
            ax.plot(grid, np.interp(grid, k, tp), color=COLOR[m], lw=2.6 if m == "Improved" else 1.6, label=LABEL[m])
            hit = self.hits(m)
            ax.scatter([max(hit.sum(), 1)], [np.sum(hit & (self.y == 1))], s=34, color=COLOR[m], edgecolor=TEXT, lw=0.8, zorder=4)
        grid = np.arange(1, len(self.y) + 1)
        ax.plot(grid, np.minimum(grid, total), color=MUTED, ls=":", lw=1, label="Perfect ranking")
        ax.set_xscale("log")
        ax.set_xlim(1, len(self.y))
        ax.set_ylim(0, total * 1.05)
        ax.set_xlabel("Alerts reviewed, highest scores first (log scale)")
        ax.set_ylabel(f"Frauds caught (of {total})")
        for k in [100, 1000]:
            ax.axvline(k, color=GRID, lw=1.2, zorder=0)
        heading(ax, "Frauds caught per alert budget",
                "Seed-42 holdout. Dots mark each model's operating point (threshold 0.5, or the validation threshold for Improved)")
        ax.legend(loc="upper left", fontsize=8)
        self.save(fig, "13_alert_budget")

    # Figure 14: improved vs reproduced ------------------------------------------------------
    def improved_vs(self):
        imp = self.improved[(self.improved.selected) & (self.improved.rule == "validation_f1")].copy()
        imp["model"] = "Improved"
        frame = pd.concat([self.chrono[self.chrono.model.isin(MODELS)], imp], ignore_index=True)
        g = frame.groupby("model")
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True, layout="constrained")
        for ax, metric in zip(axes, ["precision", "recall", "f1", "fp"]):
            mean = g[metric].mean().reindex(MODELS)
            std = np.nan_to_num(g[metric].std().reindex(MODELS).to_numpy())
            ax.barh(range(len(MODELS)), mean, xerr=std, color=[COLOR[m] for m in MODELS], height=0.66,
                    error_kw=dict(ecolor=TEXT, elinewidth=0.8, capsize=0))
            for i, (v, e) in enumerate(zip(mean, std)):
                ax.text(v + e, i, f"  {v:,.0f}" if metric == "fp" else f"  {v:.2f}", va="center", fontsize=8.5, color=TEXT)
            ax.set_title("False alarms (legit flagged)" if metric == "fp" else METRIC_LABEL[metric], loc="left")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, (mean + std).max() * 1.25 if metric == "fp" else 1.1)
        axes[0].set_yticks(range(len(MODELS)), [AGG.get(m, LABEL[m]) for m in MODELS])
        axes[0].invert_yaxis()
        fig.suptitle(
            "Real holdout (75 frauds in 56,962): reproduced paper models at threshold 0.5 vs the improved model "
            f"at its validation threshold. Mean ± sd over {seeds_text(self.nseeds)}.",
            x=0.01, ha="left", fontsize=11.5,
        )
        self.save(fig, "14_improved_vs_reproduced")

    # Figure 15: SHAP ---------------------------------------------------------------------
    def shap(self):
        path = self.root / "improved" / "seed42" / "shap.npz"
        z = np.load(path, allow_pickle=False)
        names, values, data = z["names"], z["values"], z["data"]
        top = np.argsort(-z["mean_abs"])[:12]
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.8), width_ratios=[2.2, 1], layout="constrained")
        rng = np.random.default_rng(0)
        for row, j in enumerate(top):
            v = values[:, j]
            d = data[:, j]
            lo, hi = np.percentile(d, [5, 95])
            c = np.clip((d - lo) / (hi - lo + 1e-12), 0, 1)
            counts, edges = np.histogram(v, bins=60)
            dens = counts[np.clip(np.digitize(v, edges) - 1, 0, 59)] / counts.max()
            yj = row + rng.uniform(-1, 1, len(v)) * 0.38 * np.sqrt(dens)
            sc = a.scatter(v, yj, c=c, cmap=DIVERGING, s=7, lw=0, alpha=0.85, rasterized=True)
        a.axvline(0, color=MUTED, lw=0.8)
        a.set_yticks(range(len(top)), names[top])
        a.invert_yaxis()
        a.grid(axis="y", visible=False)
        a.set_xlabel("SHAP value (contribution to log-odds of fraud)")
        cb = fig.colorbar(sc, ax=a, shrink=0.6, pad=0.01)
        cb.set_ticks([0, 1], labels=["low", "high"])
        cb.set_label("Feature value")
        cb.outline.set_visible(False)
        heading(a, "What drives the improved XGBoost", f"Seed 42: {int(z['labels'].sum())} holdout frauds and 3,000 sampled legitimate transactions")
        w = 0.38
        idx = np.arange(len(top))
        a2 = b
        a2.barh(idx - w / 2, z["mean_abs"][top], height=w, color=LEGIT, label="All holdout transactions")
        a2.barh(idx + w / 2, z["mean_abs_fraud"][top], height=w, color=FRAUD, label="Holdout frauds")
        a2.set_yticks(idx, names[top])
        a2.invert_yaxis()
        a2.grid(axis="y", visible=False)
        a2.set_xlabel("Mean |SHAP|")
        a2.legend(loc="lower right")
        heading(a2, "Average importance", "V1–V28 are anonymised PCA components")
        if self.selected != "XGBoost_raw":
            fig.text(0.01, -0.02, "Note: the validation-selected model is not the XGBoost; SHAP shows its XGBoost component.",
                     fontsize=8, color=MUTED)
        self.save(fig, "15_shap_summary")

    # Figure 16: learning curves ------------------------------------------------------------
    def learning(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
        styles = {0: "-", 1: "--"}
        for (m, fold), g in self.history.groupby(["model", "fold"]):
            if fold == 2:
                a.plot(g.epoch, g.loss, color=COLOR[m], label=LABEL[m])
            else:
                b.plot(g.epoch, g.val_ap, color=COLOR[m], ls=styles[fold], label=f"{LABEL[m]}, validation {fold + 1}")
        a.set_xlabel("Epoch")
        a.set_ylabel("Binary cross-entropy")
        heading(a, "Training loss, final refit on balanced windows (seed 42)")
        a.legend()
        b.set_xlabel("Epoch")
        b.set_ylabel("Average precision")
        heading(b, "Validation average precision (early stopping, patience 5)")
        b.legend(fontsize=8)
        self.save(fig, "16_lstm_learning_curves")

    # Figure 17: alerts ------------------------------------------------------------------------
    def alerts(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
        tp = [int(np.sum(self.hits(m) & (self.y == 1))) for m in MODELS]
        fp = [int(np.sum(self.hits(m) & (self.y == 0))) for m in MODELS]
        for ax, vals, title in [(a, tp, f"Frauds caught (of {self.y.sum()})"), (b, fp, "Legitimate transactions flagged")]:
            bars = ax.barh(range(len(MODELS)), vals, color=[COLOR[m] for m in MODELS], height=0.66)
            ax.bar_label(bars, [f"{v:,}" for v in vals], padding=4, fontsize=8.5)
            ax.set_title(title, loc="left")
            ax.set_xlim(0, max(vals) * 1.2)
            ax.grid(axis="y", visible=False)
        a.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
        a.invert_yaxis()
        fig.suptitle("What each model's alerts would mean for an analyst team (seed 42 holdout)", x=0.01, ha="left", fontsize=12)
        self.save(fig, "17_alerts")

    # Figure 18: accuracy paradox ----------------------------------------------------------------
    def accuracy(self):
        c = self.chrono[self.chrono.seed == 42].set_index("model")
        names = PAPER_MODELS + ["Current", "NoAlerts"]
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True, layout="constrained")
        colors = [COLOR.get(m, LEGIT) for m in names]
        acc = c.loc[names, "accuracy"]
        a.hlines(range(len(names)), 0.96, acc, color=GRID, lw=1.5)
        a.scatter(acc, range(len(names)), s=60, color=colors, edgecolor=TEXT, lw=0.6, zorder=3)
        for i, v in enumerate(acc):
            a.text(v, i - 0.3, f"{v:.2%}", ha="center", fontsize=8, color=TEXT)
        a.set_xlim(0.96, 1.0)
        a.set_title("Accuracy (axis starts at 96%)", loc="left")
        f1 = c.loc[names, "f1"]
        bars = b.barh(range(len(names)), f1, color=colors, height=0.62)
        b.bar_label(bars, [f"{v:.3f}" for v in f1], padding=4, fontsize=8.5)
        b.set_xlim(0, 1)
        b.set_title("Fraud F1", loc="left")
        for ax in (a, b):
            ax.grid(axis="y", visible=False)
        a.set_yticks(range(len(names)), [LABEL[m] for m in names])
        a.invert_yaxis()
        fig.suptitle("The accuracy paradox: a rule that never flags fraud beats every reproduced model on accuracy (seed 42)", x=0.01, ha="left", fontsize=12)
        self.save(fig, "18_accuracy_paradox")

    # Figure 19: test-set composition ---------------------------------------------------------------
    def composition(self):
        info = pd.read_csv(self.t / "paper_info.csv").mean(numeric_only=True)
        tl = pd.read_csv(self.t / "timeline.csv").set_index("segment").loc["test"]
        rows = {
            "Paper protocol test set": (
                info.test_rows - info.test_frauds,
                info.test_frauds - info.test_synthetic_frauds,
                info.test_synthetic_frauds,
            ),
            "Chronological test set": (tl.transactions - tl.frauds, tl.frauds, 0),
        }
        fig, ax = plt.subplots(figsize=(10, 2.8), layout="constrained")
        for i, (name, (legit, real, syn)) in enumerate(rows.items()):
            n = legit + real + syn
            left = 0
            for v, color, hatch, lab in [
                (legit, LEGIT, None, "Legitimate"),
                (real, FRAUD, None, "Real fraud"),
                (syn, FRAUD_LIGHT, "////", "SMOTE-generated fraud"),
            ]:
                ax.barh(i, v / n, left=left, color=color, hatch=hatch, edgecolor=SURFACE, lw=1.5, height=0.6,
                        label=lab if i == 0 else None)
                if v / n > 0.05:
                    ax.text(left + v / n / 2, i, f"{v / n:.0%}", ha="center", va="center", fontsize=9, color=TEXT)
                left += v / n
            ax.text(1.01, i, f"{int(round(n)):,} rows, {int(round(real + syn)):,} frauds ({(real + syn) / n:.2%})",
                    va="center", fontsize=8.5, color=TEXT, transform=ax.get_yaxis_transform())
        ax.set_yticks([0, 1], list(rows))
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        heading(ax, "What the two test sets contain", "Balancing before the split puts SMOTE frauds, interpolated between real frauds from both sides of the split, into the test set")
        self.save(fig, "19_test_set_composition")

    # Figure 20: which change recovers precision ------------------------------------------
    def decomposition(self):
        t = pd.read_csv(self.t / "gain_decomposition_seed42.csv")
        train = {"smote_pca": ("SMOTE-balanced, PCA", COLOR["XGBoost"]),
                 "all_rows_raw": ("Every row, raw features", COLOR["Improved"])}
        rule = {"0.5": "threshold 0.5", "validation_f1": "validation threshold"}
        labels = [f"{train[a][0]},\n{rule[str(b)]}" for a, b in zip(t.training, t.rule)]
        colors = [train[a][1] for a in t.training]
        fixed = [str(b) == "0.5" for b in t.rule]
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True, layout="constrained")
        for ax, metric in zip(axes, ["precision", "recall", "f1", "fp"]):
            v = t[metric].to_numpy(dtype=float)
            for i, (val, c, light) in enumerate(zip(v, colors, fixed)):
                ax.barh(i, val, height=0.66, color=matplotlib.colors.to_rgba(c, 0.3 if light else 1.0),
                        edgecolor=c, hatch="///" if light else None, lw=0)
                ax.text(val, i, f"  {val:,.0f}" if metric == "fp" else f"  {val:.2f}", va="center", fontsize=8.5, color=TEXT)
            ax.set_title("False alarms (legit flagged)" if metric == "fp" else METRIC_LABEL[metric], loc="left")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, v.max() * 1.25 if metric == "fp" else 1.1)
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].invert_yaxis()
        fig.suptitle(
            "Either change alone recovers most of the precision. XGBoost fitted on the earliest 60%, seed-42 holdout "
            f"({self.y.sum()} frauds in {len(self.y):,}).",
            x=0.01, ha="left", fontsize=11.5,
        )
        self.save(fig, "20_gain_decomposition")

    def all(self):
        for f in [self.paper_figures, self.protocol_gap, self.dataset, self.curves, self.confusion, self.thresholds,
                  self.calibration, self.distributions, self.seeds, self.bootstrap, self.budget, self.improved_vs,
                  self.shap, self.learning, self.alerts, self.accuracy, self.composition, self.decomposition]:
            f()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args()
    Figures(a.results, a.out).all()
