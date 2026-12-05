"""
Figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

BLUE, RED, ORANGE, GRAY = "#257de0", "#ec4647", "#f47230", "#efefef"
INK, MUTED = "#191919", "#666666"

# Beyond this many standard errors, a gap is unlikely to be luck
LUCK = 1.96

plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)

COLORS = LinearSegmentedColormap.from_list("diverging", [RED, GRAY, BLUE])


def _lower(z: pd.DataFrame) -> pd.DataFrame:
    """
    Entries below diagonal, other half of table repeats them
    """
    block = z.iloc[1:, :-1]
    return block.where(np.tril(np.ones(block.shape, dtype=bool)))


def _grid(axes: Axes, z: pd.DataFrame, title: str) -> None:
    """
    Lower triangle of table, colored by z
    """
    lower = _lower(z)
    axes.imshow(lower.fillna(0), cmap=COLORS, vmin=-3, vmax=3)
    axes.imshow(np.where(lower.isna(), 1.0, np.nan), cmap="gray", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(lower.to_numpy()):
        if j > i:
            continue
        text = "same" if np.isnan(value) else f"{value:.1f}"
        color = "white" if abs(value) > 2.5 else INK
        axes.text(j, i, text, ha="center", va="center", color=color)
    axes.set_xticks(range(lower.shape[1]), lower.columns, rotation=45, ha="right")
    axes.set_yticks(range(len(lower)), lower.index)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.set_title(title, loc="left")


def _all_z(margins: pd.DataFrame, agreement: pd.DataFrame) -> pd.Series:
    """
    z of every entry of both tables, labeled "row, column"
    """
    names, values = [], []
    for table in (margins, agreement):
        lower = _lower(table)
        for (i, j), value in np.ndenumerate(lower.to_numpy()):
            if not np.isnan(value):
                names.append(f"{lower.index[i]}, {lower.columns[j]}")
                values.append(value)
    # Same pair can appear in both tables, so names may repeat
    return pd.Series(values, index=names)


def closeness_tables(
    margins: pd.DataFrame, agreement: pd.DataFrame, path: Path
) -> None:
    """
    Both tables colored by how far each entry is from paper's, in standard errors
    """
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [6, 7]}
    )
    _grid(left, margins, "Figure 4: total margins")
    _grid(right, agreement, "Figure 5: agreement")
    figure.savefig(path)
    plt.close(figure)


def closeness_histogram(
    margins: pd.DataFrame, agreement: pd.DataFrame, path: Path
) -> None:
    """
    All z values against the normal curve expected from luck alone
    """
    z = _all_z(margins, agreement)
    figure, axes = plt.subplots(figsize=(7, 4))
    axes.axvspan(-LUCK, LUCK, color=GRAY, zorder=0)
    counts, edges = np.histogram(z, bins=np.arange(-9, 4.5, 0.5))
    centers = edges[:-1] + 0.25
    colors = [RED if abs(center) > LUCK else BLUE for center in centers]
    axes.bar(centers, counts, width=0.5, color=colors, edgecolor="white")
    for name, value in z.items():
        if abs(value) > LUCK:
            axes.text(value, 1.3, f"{name}\n{value:.1f}", ha="center", va="bottom")
    x = np.linspace(-9, 4, 300)
    curve = len(z) * 0.5 * np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
    axes.plot(x, curve, color=INK, linewidth=2, label="Luck alone")
    axes.set_xlim(-9, 4)
    axes.set_xlabel("Ours minus paper (standard errors)")
    axes.set_ylabel("Table entries")
    axes.legend(frameon=False, loc="upper left")
    figure.savefig(path)
    plt.close(figure)


def gt_random_vs_exact(table: pd.DataFrame, path: Path) -> None:
    """
    GT's total margin over each system, one panel per system with own scale
    """
    figure, panels = plt.subplots(2, 3, figsize=(11, 4.5), sharey=True)
    for axes, (system, row) in zip(panels.flat, table.iterrows()):
        axes.axvline(0, color=MUTED, linewidth=1)
        for y, kind, color in ((1, "random", BLUE), (0, "exact", ORANGE)):
            axes.errorbar(
                row[kind], y, xerr=row[f"{kind} error"], fmt="o", color=color, capsize=3
            )
        axes.set_yticks([1, 0], ["Random draw", "Exact"])
        axes.set_ylim(-0.6, 1.6)
        axes.tick_params(axis="y", length=0)
        axes.set_title(f"GT vs {system}", loc="left")
    for axes in panels[1]:
        axes.set_xlabel("Total margin (votes)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
