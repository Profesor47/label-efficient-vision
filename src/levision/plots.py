"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CLASSES

COLORS = {"DINOv2 + linear probe": "#2a78d6", "DINOv2 + k-NN": "#1baf7a",
          "ResNet from scratch": "#d6336c", "Pixels + k-NN": "#adb5bd"}
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#17becf", "#7f7f7f", "#bcbd22"]  # matplotlib tab10, one hue per class


def data_efficiency(df: pd.DataFrame, cnn: pd.DataFrame | None, out: Path) -> None:
    allr = pd.concat([df, cnn]) if cnn is not None else df
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in ["DINOv2 + linear probe", "DINOv2 + k-NN", "ResNet from scratch", "Pixels + k-NN"]:
        d = allr[allr.method == m]
        if d.empty:
            continue
        g = d.groupby("per_class")["acc"].agg(["mean", "std"]).fillna(0) * 100
        ax.plot(g.index, g["mean"], "o-", color=COLORS[m], lw=2.2 if m.startswith("DINOv2 + l") else 1.6,
                ms=4, label=m)
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COLORS[m], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 4500])
    ax.set_xticklabels(["1", "2", "5", "10", "25", "50", "100", "250", "500", "1k", "4.5k"])
    ax.set_xlabel("labelled training images per class")
    ax.set_ylabel("CIFAR-10 test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.axhline(10, color="#ced4da", lw=1, ls=":")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Accuracy against label budget (bands: ± s.d. over 3 random subsets, where run)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def confusion(cm: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm * 100, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            v = cm[i, j] * 100
            if round(v) >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 60 else "#343a40")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Linear probe, all 4,500 labels per class (row %)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def tsne(feat: np.ndarray, y: np.ndarray, out: Path, n: int = 5000, seed: int = 0) -> None:
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(feat), n, replace=False)
    f = feat[idx] / np.linalg.norm(feat[idx], axis=1, keepdims=True)
    z = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(f)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    for c in range(10):
        m = y[idx] == c
        ax.scatter(z[m, 0], z[m, 1], s=3, color=CLASS_COLORS[c], label=CLASSES[c], alpha=0.8, lw=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, markerscale=4, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title(f"t-SNE of frozen DINOv2 features ({n} test images, no labels used)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def retrieval(knn, fte, xte, yte, xpool, ypool, out: Path, n_queries: int = 6, k: int = 6, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    q = np.array([rng.choice(np.flatnonzero(yte == c)) for c in rng.choice(10, n_queries, replace=False)])
    nn, sim = knn.neighbours(fte[q], k)
    fig, axes = plt.subplots(n_queries, k + 1, figsize=(1.25 * (k + 1), 1.35 * n_queries))
    for r in range(n_queries):
        ax = axes[r, 0]
        ax.imshow(xte[q[r]])
        ax.set_title(f"query: {CLASSES[yte[q[r]]]}", fontsize=7)
        for s in ax.spines.values():
            s.set_edgecolor("#343a40")
            s.set_linewidth(2)
        for c in range(k):
            ax = axes[r, c + 1]
            ax.imshow(xpool[nn[r, c]])
            right = ypool[nn[r, c]] == yte[q[r]]
            for s in ax.spines.values():
                s.set_edgecolor("#1baf7a" if right else "#d6336c")
                s.set_linewidth(2)
            ax.set_title(f"{sim[r, c]:.2f}", fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Nearest training images by cosine similarity (green: same class, red: different)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
