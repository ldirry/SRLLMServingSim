"""Shared look of the paper's matplotlib figures (in the style of SOLA's plots).

Boxed axes, a light grid on both axes, ticks inside, every line with markers, the legend in
one row above the panels. Colors: the validated categorical palette of the policies
(SymRoute blue, LMETRIC orange, PolyServe aqua, vLLM-LOAD neutral gray); the two SLO
tiers use neutral inks so they never read as a policy.

  from paper_style import apply, PALETTE, ...
"""
from __future__ import annotations

import matplotlib.pyplot as plt

C_SR, C_LMETRIC, C_POLY, C_LOAD = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID, FRAME = "#191919", "#5c5c5c", "#dcdcdc", "#404040"
CHAT_INK, AGENT_INK = "#191919", "#8c8c8c"          # tiers: chat (strict) / agent (loose)
SLO_FILL = "#e3f0e3"                                # region that meets the SLO

# policy -> (legend name, color, marker)
POLICY = {
    "load": ("vLLM-LOAD", C_LOAD, "s"),
    "lmetric": ("LMETRIC", C_LMETRIC, "^"),
    "polyserve": ("PolyServe", C_POLY, "D"),
    "symroute": ("SymRoute", C_SR, "o"),
}

LINE = dict(lw=1.3, ms=3.6, markeredgewidth=0.6)


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": FRAME, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": True, "axes.grid.which": "major", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False, "legend.handlelength": 2.0, "legend.columnspacing": 1.2,
        "lines.linewidth": 1.3, "lines.markersize": 3.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200,
    })


def plot_policy(ax, xs, ys, policy: str, label: str | None = None, **kw):
    name, col, mk = POLICY[policy]
    return ax.plot(xs, ys, color=col, marker=mk, markerfacecolor=col,
                   markeredgecolor="white", label=name if label is None else label,
                   **{**LINE, **kw})


def top_legend(fig, handles, labels, ncol=None, y=1.0):
    fig.legend(handles, labels, loc="upper center", ncol=ncol or len(labels),
               bbox_to_anchor=(0.5, y), borderaxespad=0.2)


def save(fig, prefix):
    from pathlib import Path
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print("wrote", f"{prefix}.pdf/.png")
