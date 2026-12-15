#!/usr/bin/env python3
"""Paper figure: search progress of the SR search (fig:convergence).

  python scripts/plot_paper_convergence.py results/paper_stage2_convergence.csv \
      --lmetric 80.2 --load 57.8 --out icml2027/figures/fig_convergence

Reads the per-simulation CSV that scripts/plot_sr_convergence.py writes (sim, cand,
workload, slo_pct, ...; reference policies are not in it, so their full-training fitness
is passed in: the search's leaderboard.txt). A header glued to other text (a pasted
terminal log) is tolerated.

Light dots: a candidate's rung-0 fitness (mean over the rung-0 workloads, x1.25 of seed 0
at both strict shares). Dark dots: full training set (all rungs, 12 workloads). Line: best
full-training fitness so far. Dashed: LMETRIC and vLLM-LOAD on the full training set.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# same palette as scripts/plot_paper_mockups.py
C_SR, C_LMETRIC, C_LOAD = "#257de0", "#f47230", "#8c8c8c"
INK2, GRID, LIGHT, DARK = "#666666", "#e6e6e6", "#c9c9c9", "#4d4d4d"
HEADER = "sim,cand,workload,slo_pct,best_first_rung,best_full_training"


def read(path: Path):
    lines = [HEADER] + [l for l in path.read_text().splitlines() if l[:1].isdigit() and "," in l]
    return [dict(r, sim=int(r["sim"]), slo=float(r["slo_pct"])) for r in csv.DictReader(lines)]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--lmetric", type=float, help="reference fitness (on the plotted workloads)")
    p.add_argument("--load", type=float, help="reference fitness (on the plotted workloads)")
    p.add_argument("--logx", action="store_true", help="log x-axis (simulations)")
    p.add_argument("--rung0", action="store_true",
                   help="plot rung-0 fitness (every candidate has it) instead of the full training set")
    p.add_argument("--out", type=Path, default=Path("icml2027/figures/fig_convergence"))
    a = p.parse_args()

    rows = sorted(read(a.csv), key=lambda r: r["sim"])
    wls = sorted({r["workload"] for r in rows})
    rung0 = [w for w in wls if w.endswith("L1.25-s0")]
    res, r0_pts, full_pts, best = defaultdict(dict), [], [], []
    for r in rows:
        c = res[r["cand"]]
        c[r["workload"]] = r["slo"]
        if r["workload"] in rung0 and all(w in c for w in rung0):
            r0_pts.append((r["sim"], sum(c[w] for w in rung0) / len(rung0)))
        if len(c) == len(wls) and r["workload"] not in rung0:
            f = sum(c.values()) / len(wls)
            full_pts.append((r["sim"], f))
            if not best or f > best[-1][1]:
                best.append((r["sim"], f))
    n = rows[-1]["sim"]

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_style
    paper_style.apply()
    fig, ax = plt.subplots(figsize=(3.25, 2.25))
    if a.rung0:
        full_ids = {c for c, v in res.items() if len(v) == len(wls)}
        pts, best0, b = [], [], None
        for r in rows:   # rung-0 fitness of each candidate, at the simulation completing it
            c = res[r["cand"]]
            if r["workload"] in rung0 and all(w in c for w in rung0) and \
                    not any(p[2] == r["cand"] for p in pts):
                f = sum(c[w] for w in rung0) / len(rung0)
                pts.append((r["sim"], f, r["cand"]))
                if b is None or f > b:
                    b = f
                    best0.append((r["sim"], f))
        lo = [(x, y) for x, y, c in pts if c not in full_ids]
        hi = [(x, y) for x, y, c in pts if c in full_ids]
        ax.scatter(*zip(*lo), s=7, color=LIGHT, lw=0, zorder=2,
                   label=f"candidate ({len(pts)})")
        ax.scatter(*zip(*hi), s=12, color=DARK, lw=0, zorder=3,
                   label=f"later passed every rung ({len(hi)})")
        best = best0
    else:
        ax.scatter(*zip(*r0_pts), s=6, color=LIGHT, lw=0, zorder=2,
                   label=f"candidate, rung 0 ({len(r0_pts)})")
        ax.scatter(*zip(*full_pts), s=11, color=DARK, lw=0, zorder=3,
                   label=f"candidate, full training set ({len(full_pts)})")
    bx = [x for x, _ in best] + [n]
    by = [y for _, y in best] + [best[-1][1]]
    if a.logx:   # improvements joined directly, a marker at each
        ax.plot(bx, by, color=C_SR, lw=1.8, zorder=4, label="best so far",
                marker="o", ms=3.2, markevery=list(range(len(best))),
                markeredgecolor="white", markeredgewidth=0.5)
    else:
        ax.step(bx, by, where="post", color=C_SR, lw=1.8, zorder=4, label="best so far")
    for y, name, col in ((a.lmetric, "LMETRIC", C_LMETRIC), (a.load, "vLLM-LOAD", C_LOAD)):
        if y is None:
            continue
        ax.axhline(y, color=col, lw=1.3, ls=(0, (5, 3)), zorder=2.5)
        ax.annotate(f"{name} {y:.1f}", (0.99, y), xycoords=("axes fraction", "data"),
                    xytext=(0, -8), textcoords="offset points", ha="right", color=INK2,
                    fontsize=6.5, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.annotate(f"{best[-1][1]:.1f}", (n, best[-1][1]), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom", color=C_SR, fontsize=6.5)
    if a.logx:
        ax.set_xscale("log")
        ax.set_xlim(10, n * 1.15)
        t = [10, 20, 50, 100, 200, 500, 1000]
        ax.set_xticks(t, [str(x) for x in t])
        ax.set_xticks([], minor=True)
    else:
        ax.set_xlim(0, n * 1.01)
    ax.set_ylim(0, 100)
    ax.set_xlabel("simulations finished (log scale)" if a.logx else "simulations finished")
    ax.set_ylabel("SLO attainment, rung 0 (%)" if a.rung0 else "SLO attainment (%)")
    ax.legend(loc="lower right", fontsize=6, handlelength=1.6, frameon=True, framealpha=0.9,
              edgecolor=GRID, fancybox=False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {a.out}.pdf/.png: {len(res)} candidates, {n} simulations, "
          f"{len(full_pts)} on the full training set, best {best[-1][1]:.2f} "
          f"(LMETRIC {a.lmetric}, LOAD {a.load}{', rung 0' if a.rung0 else ''})")


if __name__ == "__main__":
    main()
