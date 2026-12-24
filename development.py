"""Exploratory validation-only operating points on the predeclared ULB timeline.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Not in the paper. Validation-only study of calibration and alert thresholds for the
    paper's models.
"""

from run import (
    metrics,
    save,
    forest_score,
    LogisticRegression,
    RandomForestClassifier,
    GradientBoostingClassifier,
    XGBClassifier,
)
from neural import torch, Network, predict
from transactions import load, COMPONENTS
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.special import logit
import argparse
import json

BASE = Path("results/chronological/seed42")
SEED = 42


def choices(y, s):
    """One candidate per unique score. No interpolation across tied transactions."""
    order = np.argsort(-s, kind="stable")
    ends = np.r_[s[order][:-1] != s[order][1:], True]
    k = np.flatnonzero(ends) + 1
    tp = y[order].cumsum()[ends]
    precision = tp / k
    recall = tp / y.sum()
    fpr = (k - tp) / (len(y) - y.sum())
    f1 = 2 * tp / (k + y.sum())
    cutoff = s[order][ends]

    def best(mask, objective):
        if not np.any(mask):
            return None
        return float(cutoff[np.argmax(np.where(mask, objective, -1))])

    return dict(
        f1=best(k > 0, f1),
        r847=best(recall >= 0.847, precision),
        r850=best(recall >= 0.850, precision),
        p872=best(precision >= 0.872, recall),
        fpr005=best(fpr <= 0.005, recall),
        joint=best((recall >= 0.847) & (precision >= 0.872) & (fpr <= 0.005), f1),
    )


def logits(prob):
    return logit(np.clip(prob.astype(float), 1e-7, 1 - 1e-7))[:, None]


def fit_network(train, labels, weight, epochs, device):
    torch.manual_seed(SEED)
    model = Network(train.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.as_tensor(np.ascontiguousarray(train), device=device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    loss = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([float(weight)], device=device)
    )
    for _ in range(epochs):
        for ids in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            value = loss(model(x[ids]), y[ids])
            value.backward()
            opt.step()
    return model


def fit(out):
    out.mkdir(exist_ok=True, parents=True)
    meta = json.loads((BASE / "manifest.json").read_text())
    assert meta["seed"] == SEED and meta["width"] == 8
    df = load(meta["source"])
    n, e = [meta["folds"][i]["n"] for i in [1, 2]]
    assert n == 170882 and e == 227845
    ts = df.time.array.asi8
    mid = int(ts.searchsorted(ts[(n + e) // 2]))
    y = df.fraud.to_numpy()[:e]
    train = y[:n]
    cal = y[n:mid]
    valid = y[mid:e]
    manifest = dict(
        fit=n,
        cal_end=mid,
        validation_end=e,
        fit_positive=int(train.sum()),
        calibration_positive=int(cal.sum()),
        validation_positive=int(valid.sum()),
        seed=SEED,
    )
    save(out / "split.json", manifest)
    print(manifest, flush=True)
    h = np.load(BASE / "history.npy")
    x = joblib.load(BASE / "pre1.joblib").encode(df)
    orig = df[["elapsed", "amount", *COMPONENTS]].to_numpy(dtype="f4")
    scaler = StandardScaler().fit(orig[:n])
    raw = np.vstack([scaler.transform(orig), np.zeros((1, orig.shape[1]), "f4")])
    joblib.dump(scaler, out / "native_scaler.joblib")
    assert np.all(h[:n] < n)
    with np.load(BASE / "train1.npz") as z:
        w, b = z["windows"], z["y"]
    pos, neg = np.flatnonzero(train), np.flatnonzero(train == 0)

    def subset(ratio):
        return np.r_[
            pos,
            np.random.default_rng(SEED).choice(neg, len(pos) * ratio, replace=False),
        ]

    scores = {}
    # Hyperparameters come from the run in BASE: its GBM grid choice, the fold-0 XGBoost
    # early-stopping round and the fold-0 early-stopping epochs of the two networks.
    chosen = json.loads((BASE / "selected.json").read_text())
    rate, trees = chosen["gbm"]
    epochs0 = pd.read_csv(BASE / "neural.csv").query("fold == 0").set_index("model").chosen_epoch
    print("hyperparameters", dict(gbm=chosen["gbm"], xgb=chosen["xgb_best"][0], epochs=epochs0.to_dict()), flush=True)
    models = {
        "Logistic": LogisticRegression(C=1, max_iter=1000, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=SEED),
        "GBM": GradientBoostingClassifier(
            learning_rate=rate, n_estimators=int(trees), random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=int(chosen["xgb_best"][0]),
            max_depth=6,
            learning_rate=0.1,
            n_jobs=2,
            random_state=SEED,
            tree_method="hist",
            reg_lambda=1.0,
        ),
    }
    for name, model in models.items():
        model.fit(w[:, -1], b)
        test = x[n:-1]
        scores[name] = (
            forest_score(model, test)
            if name == "RF"
            else model.predict_proba(test)[:, 1]
        )
        joblib.dump(model, out / (name + ".joblib"))
    # 100 fixed trees. sqrt inverse frequency offers moderate class weighting.
    for name, weight in [
        ("XGB_all", 1.0),
        ("XGB_weighted", float(np.sqrt(len(neg) / len(pos)))),
    ]:
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=2,
            random_state=SEED,
            tree_method="hist",
            scale_pos_weight=weight,
        )
        model.fit(raw[:n], train)
        scores[name] = model.predict_proba(raw[n:-1])[:, 1]
        joblib.dump(model, out / (name + ".joblib"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for name, data, ratio, length in [
        ("LSTM", x, None, 8),
        ("Current", x, None, 1),
        ("LSTM_under", x, 1, 8),
        ("LSTM_weighted", x, 10, 8),
        ("LSTM_native", raw, 10, 8),
        ("Current_native", raw, 10, 1),
    ]:
        if ratio:
            sel = subset(ratio)
            batch, labels = data[h[sel, -length:]], train[sel]
        else:
            batch, labels = w[:, -length:], b
        epochs = int(epochs0["LSTM" if length == 8 else "Current"])
        print(
            name,
            device,
            batch.shape,
            "weight",
            ratio or 1,
            "epochs",
            epochs,
            flush=True,
        )
        model = fit_network(batch, labels, ratio or 1, epochs, device)
        scores[name] = predict(model, data, h[n:, -length:], device)
        torch.save(model.state_dict(), out / (name + ".pt"))
    np.savez(out / "scores.npz", **scores)
    select(out)


def select(out):
    # Test labels are deliberately excluded from this stage.
    info = json.loads((out / "split.json").read_text())
    n, m, e = info["fit"], info["cal_end"], info["validation_end"]
    y = np.load(BASE / "labels.npy", mmap_mode="r")
    cal, valid = y[n:m], y[m:e]
    policy = []
    with np.load(out / "scores.npz") as scores:
        for name in scores.files:
            s = scores[name][: e - n]
            platt = LogisticRegression(C=1, max_iter=1000, random_state=SEED).fit(
                logits(s[: m - n]), cal
            )
            joblib.dump(platt, out / (name + "_platt.joblib"))
            v = s[m - n :]
            calibrated = platt.predict_proba(logits(v))[:, 1]
            for label, cut in dict(
                raw=0.5, calibrated=0.5, **choices(valid, v)
            ).items():
                strict = name == "RF" and label == "raw"
                use = calibrated if label == "calibrated" else v
                row = dict(model=name, rule=label, threshold=cut, strict=strict)
                if cut is not None:
                    row.update(metrics(valid, use, strict, cut))
                policy.append(row)
    table = pd.DataFrame(policy)
    table.to_csv(out / "validation.csv", index=False)
    winners = []
    for scope in ["all", "sequence"]:
        for rule, criterion in [
            ("f1", "f1"),
            ("r847", "precision"),
            ("r850", "precision"),
            ("p872", "recall"),
            ("fpr005", "recall"),
            ("joint", "f1"),
        ]:
            subset = table.loc[(table.rule == rule) & table.threshold.notna()]
            if scope == "sequence":
                subset = subset[subset.model.str.startswith("LSTM")]
            name = (
                None
                if subset.empty
                else subset.loc[subset[criterion].idxmax(), "model"]
            )
            winners.append(dict(scope=scope, rule=rule, model=name))
    save(
        out / "locked.json",
        dict(
            winners=winners,
            policies=[
                {
                    k: v
                    for k, v in row.items()
                    if k in {"model", "rule", "threshold", "strict"}
                }
                for row in policy
            ],
        ),
    )
    print("Validation selections locked", winners)


def evaluate(out):
    info = json.loads((out / "split.json").read_text())
    lock = json.loads((out / "locked.json").read_text())
    n, m, e = info["fit"], info["cal_end"], info["validation_end"]
    y = np.load(BASE / "labels.npy")
    valid, test = y[m:e], y[e:]
    rows = []
    loss = []
    with np.load(out / "scores.npz") as scores:
        for name in scores.files:
            s = scores[name]
            platt = joblib.load(out / (name + "_platt.joblib"))
            calibrated = platt.predict_proba(logits(s))[:, 1]
            for kind, probs in [("raw", s), ("platt", calibrated)]:
                for part, labels, v in [
                    ("validation", valid, probs[m - n : e - n]),
                    ("test", test, probs[e - n :]),
                ]:
                    loss.append(
                        dict(
                            model=name,
                            kind=kind,
                            split=part,
                            brier=brier_score_loss(labels, v),
                            log_loss=log_loss(labels, v),
                        )
                    )
            for row in lock["policies"]:
                if row["model"] != name:
                    continue
                cut = row["threshold"]
                if cut is not None:
                    strict = row["strict"]
                    v = (calibrated if row["rule"] == "calibrated" else s)[e - n :]
                    row.update(metrics(test, v, strict, cut))
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "test.csv", index=False)
    pd.DataFrame(loss).to_csv(out / "calibration.csv", index=False)
    winners = pd.DataFrame(lock["winners"]).merge(
        table, how="left", on=["model", "rule"]
    )
    winners.to_csv(out / "selected.csv", index=False)
    print(winners.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "select", "evaluate"])
    p.add_argument("--out", type=Path, default=Path("results/development"))
    p.add_argument(
        "--base",
        type=Path,
        default=BASE,
        help="Seed-42 output directory of run.py (default results/chronological/seed42).",
    )
    args = p.parse_args()
    BASE = args.base
    {"fit": fit, "select": select, "evaluate": evaluate}[args.stage](args.out)
