"""Classifiers trained on frozen features: a linear probe and a weighted k-NN.

Hyperparameters (the logistic-regression C and the k-NN neighbourhood size)
are chosen once, on a validation split held out from the training images,
and then kept fixed for every label budget. Tuning them separately for each
budget on 5,000 validation labels would use far more labels than the small
budgets claim to need.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import sample_per_class


def train_val_split(labels: np.ndarray, val_per_class: int = 500, seed: int = 12345):
    """Hold out ``val_per_class`` images per class for hyperparameter choice.

    Returns (pool, val): labelled subsets are drawn from ``pool`` only."""
    val = sample_per_class(labels, val_per_class, seed)
    pool = np.setdiff1d(np.arange(len(labels)), val)
    return pool, val


def budget_subset(labels: np.ndarray, pool: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    return pool[sample_per_class(labels[pool], per_class, seed)]


def l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


class LinearProbe:
    def __init__(self, C: float = 0.5):
        self.C = C

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler().fit(x)
        self.clf = LogisticRegression(C=self.C, max_iter=3000)
        self.clf.fit(self.scaler.transform(x), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(x))


class WeightedKNN:
    """Cosine-similarity k-NN with votes weighted by exp(similarity / T),
    as used to evaluate DINO features (Caron et al., 2021)."""

    def __init__(self, k: int = 20, temperature: float = 0.07, n_classes: int = 10):
        self.k, self.t, self.n_classes = k, temperature, n_classes

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = l2n(x), y
        return self

    def predict(self, x: np.ndarray, batch: int = 2048) -> np.ndarray:
        k = min(self.k, len(self.y))
        out = []
        for i in range(0, len(x), batch):
            sim = l2n(x[i:i + batch]) @ self.x.T
            nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            s = np.take_along_axis(sim, nn, axis=1)
            w = np.exp(s / self.t)
            votes = np.zeros((len(sim), self.n_classes))
            np.add.at(votes, (np.arange(len(sim))[:, None], self.y[nn]), w)
            out.append(votes.argmax(1))
        return np.concatenate(out)

    def neighbours(self, x: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        sim = l2n(x) @ self.x.T
        nn = np.argsort(-sim, axis=1)[:, :k]
        return nn, np.take_along_axis(sim, nn, axis=1)


def accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float((pred == y).mean())
