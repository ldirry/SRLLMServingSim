#!/usr/bin/env python3
"""Figure 1(b): every request of one real run as a point (TTFT / its TTFT SLO,
TPOT / its TPOT SLO), LMETRIC next to SymRoute, chat and agent calls apart. A request
meets its SLO iff its point lies in the shaded square (both ratios <= 1); the text gives
the attainment per tier over ALL requests of the run (SOLA, Fig. 1).

Two steps, so the per-request data can come from the cluster:

  # on the cluster: per-request ratios of one workload, both policies -> small CSV
  python scripts/plot_teaser.py export --workload ~/sr_real/workloads/w600c50-L1-s3.jsonl \\
      --csv load=<run dir>/w600c50-L1-s3/load.csv \\
      --csv lmetric=<run dir>/w600c50-L1-s3/lmetric.csv \\
      --csv symroute=<run dir>/w600c50-L1-s3/symroute.csv \\
      --out results/teaser_requests.csv
  # locally: the figure
  python scripts/plot_teaser.py plot results/teaser_requests.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def export(a):
    from eval_goodput import load_slos
    slos = load_slos(Path(a.workload), 0)
    n = 0
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "tier", "ttft_ratio", "tpot_ratio"])
        for spec in a.csv:
            pol, path = spec.split("=", 1)
            for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
                s = slos[int(r["request id"])]
                t, d = float(r["TTFT"]) / 1e6, float(r["TPOT"]) / 1e6
                if t < 0 or d < 0:
                    continue
                w.writerow([pol, "chat" if s["slo_tier"] == 1 else "agent",
                            f"{t / s['ttft_slo_ms']:.4g}", f"{d / s['tpot_slo_ms']:.4g}"])
                n += 1
    print(f"wrote {a.out}: {n} requests ({Path(a.workload).name})")


def pct(v):
    """Whole percent, but never round a miss up to 100."""
    return f"{v:.1f}" if 99.5 <= v < 100 else f"{v:.0f}"


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    import paper_style as ps

    rows = list(csv.DictReader(open(a.data, newline="", encoding="utf-8")))
    pols = [p for p in ("load", "lmetric", "polyserve", "symroute")
            if any(r["policy"] == p for r in rows) and (not a.policies or p in a.policies)]
    (xlo, xhi), (ylo, yhi) = a.xlim, a.ylim
    clip = lambda v, lo, hi: min(max(float(v), lo * 1.08), hi / 1.08)   # off-scale: on the edge
    ps.apply()
    fig, axes = plt.subplots(1, len(pols), figsize=(3.25, 1.62 if len(pols) < 3 else 1.45),
                             sharey=True)
    for ax, pol in zip(axes, pols):
        name, col, _ = ps.POLICY[pol]
        ax.add_patch(Rectangle((xlo, ylo), 1 - xlo, 1 - ylo, facecolor=ps.SLO_FILL,
                               edgecolor="#6aa86a", lw=0.7, zorder=1))
        att = {}
        for tier, mk, face, edge, z in (("agent", "^", "none", ps.AGENT_INK, 2),
                                        ("chat", "o", ps.CHAT_INK, ps.CHAT_INK, 3)):
            pts = [(float(r["ttft_ratio"]), float(r["tpot_ratio"]))
                   for r in rows if r["policy"] == pol and r["tier"] == tier]
            att[tier] = 100 * sum(x <= 1 and y <= 1 for x, y in pts) / len(pts)
            ax.scatter([clip(x, xlo, xhi) for x, _ in pts], [clip(y, ylo, yhi) for _, y in pts], s=3.5,
                       marker=mk, facecolors=face, edgecolors=edge, linewidths=0.35,
                       alpha=0.55 if tier == "chat" else 0.45, zorder=z, rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        for lim, setter in (((xlo, xhi), ax.set_xticks), ((ylo, yhi), ax.set_yticks)):
            ticks = [t for t in (0.1, 0.3, 1, 3, 10) if lim[0] <= t <= lim[1]]
            setter(ticks, [f"{t:g}" for t in ticks])
            setter([], minor=True)
        ax.axvline(1, color="#6aa86a", lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.axhline(1, color="#6aa86a", lw=0.5, ls=(0, (2, 2)), zorder=1)
        mine = [r for r in rows if r["policy"] == pol]
        tot = 100 * sum(float(r["ttft_ratio"]) <= 1 and float(r["tpot_ratio"]) <= 1
                        for r in mine) / len(mine)
        ax.set_title(f"{name}: {pct(tot)} %", color=col, fontweight="bold", pad=3,
                     fontsize=6.8 if len(pols) > 2 else 7)
        ax.text(0.05, 0.95, f"chat {pct(att['chat'])} %\nagent {pct(att['agent'])} %",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=6.3 if len(pols) < 3 else 5.6, color=ps.INK,
                linespacing=1.15, bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                            ec=ps.GRID, lw=0.5), zorder=5)
        ax.set_xlabel("TTFT / SLO" if len(pols) > 2 else "TTFT / TTFT SLO")
    axes[0].set_ylabel("TPOT / SLO" if len(pols) > 2 else "TPOT / TPOT SLO")
    handles = [Line2D([], [], ls="", marker="o", ms=3.2, color=ps.CHAT_INK),
               Line2D([], [], ls="", marker="^", ms=3.4, markerfacecolor="none",
                      markeredgecolor=ps.AGENT_INK),
               Rectangle((0, 0), 1, 1, facecolor=ps.SLO_FILL, edgecolor="#6aa86a", lw=0.7)]
    ps.top_legend(fig, handles, ["chat request", "agent call", "meets its SLO"], y=1.05)
    if a.note:
        fig.text(0.01, -0.02, a.note, fontsize=4.8, color=ps.INK2, va="top")
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--workload", required=True)
    e.add_argument("--csv", action="append", required=True, metavar="POLICY=PATH")
    e.add_argument("--out", default="results/teaser_requests.csv")
    q = sub.add_parser("plot")
    q.add_argument("data")
    q.add_argument("--out", default="icml2027/figures/fig_teaser_slo")
    q.add_argument("--xlim", nargs=2, type=float, default=(0.05, 12))
    q.add_argument("--ylim", nargs=2, type=float, default=(0.1, 4))
    q.add_argument("--note", default="")
    q.add_argument("--policies", nargs="+", help="panels to draw (default: all in the data)")
    a = p.parse_args()
    export(a) if a.cmd == "export" else plot(a)


if __name__ == "__main__":
    main()
