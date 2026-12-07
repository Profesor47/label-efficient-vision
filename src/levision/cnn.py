"""Baseline: a small ResNet trained from scratch on the same labelled subsets.

    python -m levision.cnn --budgets 10 100 1000 --seeds 0 1 2 --out results/cnn.csv

The training recipe (SGD with momentum, cosine schedule, random crops and
flips) is fixed in advance and identical for every budget; only the number
of optimisation steps grows with the amount of data, with a floor so that
tiny subsets are still trained to convergence and a cap that keeps the
full-data run within a CPU budget.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_cifar10
from .probe import budget_subset, train_val_split

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.skip(x))


class SmallResNet(nn.Module):
    def __init__(self, widths=(32, 64, 128), n_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [Block(cin, w, 1 if i == 0 else 2), Block(w, w, 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.body(self.stem(x)), 1).flatten(1))


def to_tensor(x: np.ndarray) -> torch.Tensor:
    return (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random 32x32 crop from a 4-pixel reflect-padded image, then a random horizontal flip."""
    n = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), generator=g)
    j = torch.randint(0, 9, (n,), generator=g)
    rows = (i.view(n, 1) + torch.arange(32)).view(n, 1, 32, 1).expand(n, 3, 32, 40)
    cols = (j.view(n, 1) + torch.arange(32)).view(n, 1, 1, 32).expand(n, 3, 32, 32)
    out = xp.gather(2, rows).gather(3, cols)
    flip = torch.rand(n, generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def n_steps(n: int, batch: int, epochs: int = 50, floor: int = 400, cap: int = 6000) -> int:
    return int(min(cap, max(floor, epochs * math.ceil(n / batch))))


def train_eval(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, seed: int,
               lr: float = 0.05, wd: float = 5e-4) -> dict:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = SmallResNet().to(memory_format=torch.channels_last)  # faster convolutions on CPU
    X, Y = to_tensor(x_tr), torch.from_numpy(y_tr)
    batch = min(128, len(X))
    steps = n_steps(len(X), batch)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    model.train()
    t0 = time.time()
    perm, p = torch.randperm(len(X), generator=g), 0
    for _ in range(steps):
        if p + batch > len(X):
            perm, p = torch.randperm(len(X), generator=g), 0
        idx = perm[p:p + batch]
        p += batch
        xb = augment(X[idx], g).contiguous(memory_format=torch.channels_last)
        loss = F.cross_entropy(model(xb), Y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.time() - t0
    model.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(x_te), 1000):
            xb = to_tensor(x_te[i:i + 1000]).contiguous(memory_format=torch.channels_last)
            preds.append(model(xb).argmax(1).numpy())
    acc = float((np.concatenate(preds) == y_te).mean())
    return {"acc": acc, "steps": steps, "train_s": round(train_s, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--budgets", type=int, nargs="+", required=True, help="labelled images per class")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--out", default="results/cnn.csv")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    (xtr, ytr), (xte, yte) = load_cifar10()
    pool, _ = train_val_split(ytr)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, ["method", "per_class", "seed", "acc", "steps", "train_s"])
        if new:
            w.writeheader()
        for k in a.budgets:
            for s in a.seeds:
                idx = budget_subset(ytr, pool, k, s)
                r = train_eval(xtr[idx], ytr[idx], xte, yte, seed=s)
                w.writerow({"method": "ResNet from scratch", "per_class": k, "seed": s, **r})
                f.flush()
                print(f"cnn  k={k:5d} seed={s}  acc={r['acc']:.4f}  steps={r['steps']}  {r['train_s']} s", flush=True)


if __name__ == "__main__":
    main()
