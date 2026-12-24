"""Two-layer LSTM and a current-only control.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Model Selection and Hyperparameters and Training (pp. 26, 28): two LSTM layers of
    128 units with 30% dropout, a 64-unit ReLU layer and a sigmoid output, Adam
    (learning rate 0.001), batch size 64, up to 50 epochs with early stopping.
"""

import os
import json
import time
import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from run import get_fold, metrics, save


class Network(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lstm = nn.LSTM(dim, 128, num_layers=2, batch_first=True, dropout=0.30)
        self.head = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, x):
        seq, _ = self.lstm(x)
        return self.head(seq[:, -1]).squeeze(-1)


@torch.no_grad()
def predict(model, x, h, device):
    model.eval()
    return np.concatenate(
        [
            torch.sigmoid(model(torch.as_tensor(x[h[i : i + 2048]], device=device)))
            .cpu()
            .numpy()
            for i in range(0, len(h), 2048)
        ]
    )


def one_fold(out, device, i, name, epochs, seed):
    torch.manual_seed(seed)
    windows, labels, x, h, truth = get_fold(out, i)
    if name == "Current":
        windows, h = windows[:, -1:], h[:, -1:]
    train = torch.as_tensor(np.ascontiguousarray(windows), device=device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    model = Network(train.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    lossfn = nn.BCEWithLogitsLoss()
    best, stop = -1.0, 0
    records = []
    t = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for index in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            loss = lossfn(model(train[index]), y[index])
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(index)
        row = dict(model=name, fold=i, epoch=epoch, loss=float(loss_sum / len(y)))
        if not np.isfinite(row["loss"]):
            raise ArithmeticError("nonfinite loss")
        if i != 2:
            pred = predict(model, x, h, device)
            ap = average_precision_score(truth, pred)
            row.update(val_ap=ap)
            if ap > best:
                best, stop = ap, epoch
                best_pred = pred
        records.append(row)
        print(row, flush=True)
        if i != 2 and epoch - stop >= 5:
            break
    elapsed = time.perf_counter() - t
    if i == 2:
        stop = epochs
        torch.save(model.state_dict(), out / (name + ".pt"))
        t = time.perf_counter()
        best_pred = predict(model, x, h, device)
        infer = time.perf_counter() - t
        np.save(out / (name + ".npy"), best_pred)
    else:
        infer = None
    stats = dict(
        model=name,
        fold=i,
        chosen_epoch=stop,
        epochs_run=epoch,
        fit_s=elapsed,
        predict_s=infer,
        **metrics(truth, best_pred),
    )
    print(stats, flush=True)
    return stats, records


def train(out):
    seed = json.loads((out / "manifest.json").read_text())["seed"]
    cuda = torch.cuda.is_available() and not os.environ.get("BANK_FORCE_CPU")
    device = "cuda" if cuda else "cpu"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    hardware = dict(
        torch=str(torch.__version__), cuda_build=torch.version.cuda, device=device
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        hardware.update(
            name=torch.cuda.get_device_name(),
            capability=torch.cuda.get_device_capability(),
            cudnn=torch.backends.cudnn.version(),
            arch=torch.cuda.get_arch_list(),
        )
        probe = torch.arange(16.0, device=device).reshape(4, 4)
        assert (probe @ probe.T)[0, 0].item() == 14.0
    print(hardware, flush=True)
    save(out / "hardware.json", hardware)
    results, history = [], []
    for name in ["LSTM", "Current"]:
        stops = []
        for i in range(3):
            epochs = 50 if i < 2 else int(np.ceil(np.median(stops)))
            record, trace = one_fold(out, device, i, name, epochs, seed)
            stops.append(record["chosen_epoch"])
            results.append(record)
            history.extend(trace)
            pd.DataFrame(results).to_csv(out / "neural.csv", index=False)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if cuda:
        hardware.update(peak_bytes=torch.cuda.max_memory_allocated())
        torch.cuda.empty_cache()
        save(out / "hardware.json", hardware)
