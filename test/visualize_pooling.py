#!/usr/bin/env python3
"""Create Plotly figures for the pooling benchmark."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "test" / "results" / "pooling_summary.csv"
METRICS = ROOT / "test" / "results" / "pooling_metrics.csv"
FIGURE_DIR = ROOT / "test" / "figures"

COLORS = {
    "Morgan": "#0072B5",
    "Nesso Mean": "#BC3C29",
    "Nesso Sum": "#E18727",
    "Nesso Max": "#20854E",
    "Nesso Statistical": "#7876B1",
    "Nesso Element-wise": "#6F99AD",
    "Nesso Autocorrelation": "#EE4C97",
}
PANELS = (
    ("rmse", "A. RMSE", "lower is better"),
    ("rmse_cliff", "B. RMSE_cliff", "lower is better"),
    ("pearson", "C. Pearson", "higher is better"),
    ("pearson_cliff", "D. Pearson_cliff", "higher is better"),
)


def add_bars(fig, frame: pd.DataFrame, row: int, col: int, metric: str) -> None:
    ordered = frame.iloc[::-1]
    xmax = float(ordered[metric].max())
    fig.add_trace(
        go.Bar(
            x=ordered[metric],
            y=ordered["representation"],
            orientation="h",
            marker_color=[COLORS[name] for name in ordered["representation"]],
            text=[f"{value:.3f}" for value in ordered[metric]],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    fig.update_xaxes(range=[0, xmax * 1.22], row=row, col=col)


def add_legend(fig) -> None:
    for name, color in COLORS.items():
        fig.add_trace(
            go.Bar(
                x=[None],
                y=[None],
                marker_color=color,
                name=name,
                showlegend=True,
            )
        )


def style(fig, title: str, height: int = 900) -> None:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", y=0.98),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=13, color="#222222"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            x=0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=170, r=80, t=140, b=50),
        height=height,
        width=1180,
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee", zeroline=False)
    fig.update_yaxes(showgrid=False, automargin=True)
    fig.update_annotations(font=dict(size=14))


def write_figure(fig, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    html = FIGURE_DIR / f"{stem}.html"
    png = FIGURE_DIR / f"{stem}.png"
    svg = FIGURE_DIR / f"{stem}.svg"
    fig.write_html(html, include_plotlyjs="cdn")
    fig.write_image(png, scale=2)
    fig.write_image(svg)
    print(f"wrote {html}")
    print(f"wrote {png}")
    print(f"wrote {svg}")


def main() -> None:
    summary = pd.read_csv(SUMMARY)
    metrics = pd.read_csv(METRICS)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[f"{title} ({direction})" for _m, title, direction in PANELS],
        horizontal_spacing=0.18,
        vertical_spacing=0.14,
    )
    for index, (metric, _title, _direction) in enumerate(PANELS):
        add_bars(fig, summary, index // 2 + 1, index % 2 + 1, metric)
    add_legend(fig)
    style(fig, "Macro-averaged MoleculeACE pooling comparison")
    write_figure(fig, "pooling_comparison")

    per_target = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "DRD4 RMSE (lower is better)",
            "DRD4 Pearson (higher is better)",
            "JAK2 RMSE (lower is better)",
            "JAK2 Pearson (higher is better)",
        ],
        horizontal_spacing=0.18,
        vertical_spacing=0.14,
    )
    panels = (
        ("CHEMBL219_Ki", "rmse", 1, 1),
        ("CHEMBL219_Ki", "pearson", 1, 2),
        ("CHEMBL2971_Ki", "rmse", 2, 1),
        ("CHEMBL2971_Ki", "pearson", 2, 2),
    )
    for dataset, metric, row, col in panels:
        frame = metrics[metrics["dataset"] == dataset]
        add_bars(per_target, frame, row, col, metric)
    add_legend(per_target)
    style(per_target, "Per-target MoleculeACE pooling comparison")
    write_figure(per_target, "pooling_by_target")


if __name__ == "__main__":
    main()
