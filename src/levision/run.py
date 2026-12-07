"""Label-budget experiments on frozen DINOv2 features, plus figures.

    python -m levision.run --features features --out results --figures assets

Requires the features from ``levision.features``. The ResNet baseline is run
separately (``levision.cnn``) and merged into the plot if its CSV exists.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES, load_cifar10
from .probe import LinearProbe, WeightedKNN, accuracy, budget_subset, train_val_split

BUDGETS = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 4500]
SEEDS = [0, 1, 2]
C_GRID = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
K_GRID = [1, 5, 10, 20, 50]
TUNE_BUDGET = 100


def tune(feat, y, pool, val) -> tuple[float, int, dict]:
    """Choose C and k on the validation split, using one subset of TUNE_BUDGET per class."""
    idx = budget_subset(y, pool, TUNE_BUDGET, seed=100)
    c_scores = {c: accuracy(LinearProbe(c).fit(feat[idx], y[idx]).predict(feat[val]), y[val]) for c in C_GRID}
    k_scores = {k: accuracy(WeightedKNN(k).fit(feat[idx], y[idx]).predict(feat[val]), y[val]) for k in K_GRID}
    return max(c_scores, key=c_scores.get), max(k_scores, key=k_scores.get), {"C": c_scores, "k": k_scores}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="features")
    p.add_argument("--out", default="results")
    p.add_argument("--figures", default="assets")
    a = p.parse_args()
    out, figs, fd = Path(a.out), Path(a.figures), Path(a.features)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    (xtr, ytr), (xte, yte) = load_cifar10()
    ftr, fte = np.load(fd / "dinov2_train.npy").astype(np.float32), np.load(fd / "dinov2_test.npy").astype(np.float32)
    assert (np.load(fd / "labels_train.npy") == ytr).all() and (np.load(fd / "labels_test.npy") == yte).all()
    ptr = xtr.reshape(len(xtr), -1).astype(np.float32) / 255.0      # raw pixels, for a reference baseline
    pte = xte.reshape(len(xte), -1).astype(np.float32) / 255.0
    pool, val = train_val_split(ytr)

    C, K, tuning = tune(ftr, ytr, pool, val)
    print(f"chosen on validation: C={C}, k={K}")
    (out / "tuning.json").write_text(json.dumps({"C": C, "k": K, "budget": TUNE_BUDGET,
                                                 "scores": {k: {str(kk): v for kk, v in d.items()}
                                                            for k, d in tuning.items()}}, indent=1))
    rows = []
    for k in BUDGETS:
        for s in (SEEDS if k < 4500 else [0]):
            idx = budget_subset(ytr, pool, k, s)
            t0 = time.time()
            for name, model, (a_tr, a_te) in [
                ("DINOv2 + linear probe", LinearProbe(C), (ftr, fte)),
                ("DINOv2 + k-NN", WeightedKNN(K), (ftr, fte)),
                ("Pixels + k-NN", WeightedKNN(K), (ptr, pte)),
            ]:
                acc = accuracy(model.fit(a_tr[idx], ytr[idx]).predict(a_te), yte)
                rows.append({"method": name, "per_class": k, "seed": s, "acc": acc})
            print(f"k={k:5d} seed={s}  " + "  ".join(f"{r['method']}: {r['acc']:.4f}" for r in rows[-3:])
                  + f"  ({time.time() - t0:.1f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "probe.csv", index=False)

    # full-data linear probe: confusion matrix and per-class accuracy
    full = budget_subset(ytr, pool, 4500, 0)
    probe = LinearProbe(C).fit(ftr[full], ytr[full])
    pred = probe.predict(fte)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yte, pred, normalize="true")
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / "confusion_full.csv")

    from . import plots
    cnn = pd.read_csv(out / "cnn.csv") if (out / "cnn.csv").exists() else None
    plots.data_efficiency(df, cnn, figs / "data_efficiency.png")
    plots.confusion(cm, figs / "confusion_matrix.png")
    plots.tsne(fte, yte, figs / "tsne_test.png")
    knn = WeightedKNN(K).fit(ftr[pool], ytr[pool])
    plots.retrieval(knn, fte, xte, yte, xtr[pool], ytr[pool], figs / "retrieval.png")
    print("done")


if __name__ == "__main__":
    main()
