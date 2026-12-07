"""Redraw the summary figures and print the results table from the saved CSVs.

    python -m levision.report --results results --figures assets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import plots

METHODS = ["DINOv2 + linear probe", "DINOv2 + k-NN", "ResNet from scratch", "Pixels + k-NN"]


def table(df: pd.DataFrame) -> str:
    g = df.groupby(["per_class", "method"])["acc"].agg(["mean", "std", "count"])
    lines = ["| Labels per class | Labelled images | " + " | ".join(METHODS) + " |",
             "|---|---|" + "---|" * len(METHODS)]
    for k in sorted(df.per_class.unique()):
        cells = []
        for m in METHODS:
            if (k, m) not in g.index:
                cells.append("-")
                continue
            r = g.loc[(k, m)]
            s = f"{100 * r['mean']:.1f}"
            if r["count"] > 1:
                s += f" ± {100 * r['std']:.1f}"
            cells.append(f"**{s}**" if m == "DINOv2 + linear probe" else s)
        lines.append(f"| {k:,} | {10 * k:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="assets")
    a = p.parse_args()
    res, figs = Path(a.results), Path(a.figures)
    probe = pd.read_csv(res / "probe.csv")
    cnn = pd.read_csv(res / "cnn.csv") if (res / "cnn.csv").exists() else None
    plots.data_efficiency(probe, cnn, figs / "data_efficiency.png")
    cm = pd.read_csv(res / "confusion_full.csv", index_col=0).to_numpy()
    plots.confusion(cm, figs / "confusion_matrix.png")
    print(table(pd.concat([probe, cnn]) if cnn is not None else probe))


if __name__ == "__main__":
    main()
