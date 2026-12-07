"""CIFAR-10 loading and label-budget sampling."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

_DEFAULT_ROOTS = [
    Path(os.environ.get("CIFAR10_ROOT", "data/cifar-10-batches-py")),
    Path.home() / ".keras" / "datasets" / "cifar-10-batches-py-target" / "cifar-10-batches-py",
    Path.home() / ".keras" / "datasets" / "cifar-10-batches-py",
]


def find_root(root: str | os.PathLike | None = None) -> Path:
    candidates = [Path(root)] if root else _DEFAULT_ROOTS
    for c in candidates:
        if (c / "data_batch_1").is_file() and (c / "test_batch").is_file():
            return c
    raise FileNotFoundError(
        "CIFAR-10 (python version) not found. Download it from "
        "https://www.cs.toronto.edu/~kriz/cifar.html and set CIFAR10_ROOT "
        "to the extracted 'cifar-10-batches-py' folder.")


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # N,H,W,C uint8
    y = np.asarray(d[b"labels"], dtype=np.int64)
    return x, y


def load_cifar10(root: str | os.PathLike | None = None):
    """Return (x_train, y_train), (x_test, y_test) with images as uint8 NHWC."""
    r = find_root(root)
    parts = [_load_batch(r / f"data_batch_{i}") for i in range(1, 6)]
    x_train = np.concatenate([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    x_test, y_test = _load_batch(r / "test_batch")
    return (x_train, y_train), (x_test, y_test)


def sample_per_class(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Indices of exactly ``k`` examples per class, drawn without replacement.

    The draw for a given (k, seed) is deterministic, and the samples for a
    smaller k are not required to be a subset of those for a larger k.
    """
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if k > len(idx):
            raise ValueError(f"class {c} has only {len(idx)} examples, asked for {k}")
        out.append(rng.choice(idx, size=k, replace=False))
    return np.sort(np.concatenate(out))
