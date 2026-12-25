#!/usr/bin/env python3
"""Plot MoleculeACE XGBoost RMSE bars from metrics.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "test" / "results" / "metrics.csv"
FIGURE = ROOT / "test" / "figures" / "moleculeace.png"

GROUPS = (
    ("CHEMBL219_Ki", "rmse", "DRD4 RMSE"),
    ("CHEMBL219_Ki", "rmse_cliff", "DRD4 RMSE_cliff"),
    ("CHEMBL2971_Ki", "rmse", "JAK2 RMSE"),
    ("CHEMBL2971_Ki", "rmse_cliff", "JAK2 RMSE_cliff"),
)
COLORS = {"Morgan": "#0072B5", "Nesso": "#BC3C29"}


def main() -> None:
    metrics = pd.read_csv(METRICS)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = np.arange(len(GROUPS))
    width = 0.36
    ymax = 0.0

    for offset, representation in ((-width / 2, "Morgan"), (width / 2, "Nesso")):
        values = []
        for dataset, metric, _label in GROUPS:
            match = metrics[
                (metrics["dataset"] == dataset)
                & (metrics["representation"] == representation)
                & (metrics["regressor"] == "XGBoost")
            ]
            values.append(float(match.iloc[0][metric]) if not match.empty else np.nan)
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=COLORS[representation],
            label=representation,
        )
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ymax = max(ymax, value)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_title("XGBoost")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _d, _m, label in GROUPS], rotation=15, ha="right")
    ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1)
    ax.set_ylabel("Error")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGURE}")


if __name__ == "__main__":
    main()
