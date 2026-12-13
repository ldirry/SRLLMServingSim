#!/usr/bin/env python3
"""SLO attainment vs SLO scale (DistServe Fig. 8, second row), real 4x A40 runs.

Input: the lines printed by deploy/real/slo_scale_data.py (one per model, share, load,
policy), collected in results/slo_scale.csv. Rows = models, columns = strict (chat)
shares, at one load (default x1 of the model's LMETRIC knee). Every request's TTFT and
TPOT SLO is multiplied by the scale; lower = stricter.

  python scripts/plot_slo_scale.py --data results/slo_scale.csv \\
      --out icml2027/figures/fig_slo_scale --load 1
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# same palette / markers as scripts/plot_paper_mockups.py (validated there)
C_SR, C_LMETRIC, C_POLY = "#257de0", "#f47230", "#00b894"
C_LOAD = "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = [  # (label in the data, legend name, color, marker)
    ("load", "vLLM-LOAD", C_LOAD, "s"),
    ("lmetric", "LMETRIC", C_LMETRIC, "^"),
    ("polyserve", "PolyServe", C_POLY, "D"),
    ("symroute", "SymRoute", C_SR, "o"),
]
MODEL_NAMES = {"llama3.1-8b": "Llama-3.1-8B", "qwen3-8b": "Qwen3-8B",
               "qwen3-14b": "Qwen3-14B", "llama3.2-3b": "Llama-3.2-3B"}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="results/slo_scale.csv")
    p.add_argument("--out", default="icml2027/figures/fig_slo_scale")
    p.add_argument("--load", type=float, default=1.0)
    p.add_argument("--models", nargs="*", default=None, help="row order (default: file order)")
    a = p.parse_args()

    rows = [r for r in csv.DictReader(Path(a.data).open(encoding="utf-8"))
            if r["model"] != "model" and float(r["load"]) == a.load
            and r.get("tier", "all") == "all"]
    scales = [float(k[1:]) for k in rows[0] if k.startswith("s") and k[1:2].isdigit()]
    models = a.models or list(dict.fromkeys(r["model"] for r in rows))
    shares = sorted({int(r["share"]) for r in rows})
    data = {(r["model"], int(r["share"]), r["policy"]): r for r in rows}

    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(len(models), len(shares), figsize=(6.75, 1.75 * len(models) + 0.35),
                             sharex=True, sharey=True, squeeze=False)
    for i, model in enumerate(models):
        for j, share in enumerate(shares):
            ax = axes[i][j]
            ax.axhline(90, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
            ax.axvline(1.0, color=GRID, lw=1.0, zorder=0)
            for key, name, col, mk in METHODS:
                r = data.get((model, share, key))
                if r is None:
                    continue
                ys = [float(r[f"s{s:g}"]) for s in scales]
                ax.plot(scales, ys, color=col, lw=1.4, marker=mk, ms=3.6,
                        markeredgecolor="white", markeredgewidth=0.6, label=name, zorder=3)
            ax.set_xscale("log")
            ax.set_xticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3])
            ax.set_xticklabels(["0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
            ax.minorticks_off()
            ax.set_ylim(0, 102)
            ax.set_yticks([0, 25, 50, 75, 90, 100])
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            if i == 0:
                ax.set_title(f"{share} % strict (chat) share")
            if j == 0:
                ax.set_ylabel(f"{MODEL_NAMES.get(model, model)}\nSLO attainment (%)")
            if i == len(models) - 1:
                ax.set_xlabel("SLO scale (lower = stricter)")
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = [m[1] for m in METHODS if m[1] in labels]
    fig.legend([handles[labels.index(l)] for l in order], order, loc="upper center",
               ncol=len(order), bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {a.out}.pdf/.png ({len(models)} models x {len(shares)} shares, load x{a.load:g})")


if __name__ == "__main__":
    main()
