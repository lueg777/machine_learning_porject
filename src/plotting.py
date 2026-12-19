"""Matplotlib styling and figure helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .config import FIGURES

# Pick a CJK-capable font available on Windows; fall back gracefully.
_CANDIDATES = ["Microsoft YaHei", "SimHei", "DengXian", "SimSun", "Arial Unicode MS"]
_AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
_FONT = next((f for f in _CANDIDATES if f in _AVAILABLE), "DejaVu Sans")

plt.rcParams.update(
    {
        "font.sans-serif": [_FONT, "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
    }
)

COHORT_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def new_fig(nrows: int = 1, ncols: int = 1, figsize=(8, 5), **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axes


def savefig(fig, name: str, subdir: str | None = None) -> Path:
    folder = FIGURES if subdir is None else FIGURES / subdir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path)
    plt.close(fig)
    return path
