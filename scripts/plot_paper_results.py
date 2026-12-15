#!/usr/bin/env python3
"""Result figures of the paper, from the real-cluster runs in results/paper_loads.csv.

  python scripts/plot_paper_results.py [--data results/paper_loads.csv] [--out icml2027/figures]

fig_main_curves: SLO attainment per tier (rows) against request rate per GPU, one column per
  model, at 50 % strict share (--share).
fig_goodput: highest request rate per GPU with >= 90 % of all requests within their SLO,
  interpolated between the tested loads (x0.75-x1.5 of each model's LMETRIC knee).

Only models with runs get a column, and only policies with all four loads are drawn, so a
model's column fills up as its jobs finish. Data file: one row per model, strict share, policy
and load (x1 / x1.25: mean of seeds 3-4; x0.75 / x1.5: seed 3). "other tier derived": the
report gave all-request attainment and the lower tier; the other tier follows from the
workload's request counts (checked against reported runs: within 0.4 pp).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import INK2, POLICY, apply, plot_policy, save, top_legend  # noqa: E402

MODELS = ["Qwen3-8B", "Qwen3-14B", "Llama-3.2-3B", "Llama-3.1-8B"]  # as Table 3
LOADS = [0.75, 1.0, 1.25, 1.5]
TARGET = 90


def load(path) -> dict:
    """{(model, share, policy): [(req/s per GPU, all %, chat %, agent %) per load]}"""
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        out.setdefault((r["model"], int(r["strict_share"]), r["policy"]), {})[float(r["load"])] = (
            float(r["rps_per_gpu"]), float(r["slo_pct"]), float(r["chat_pct"]), float(r["agent_pct"]))
    skipped = sorted(k for k, v in out.items() if set(v) != set(LOADS))
    for k in skipped:
        print("incomplete, not drawn:", *k, sorted(out[k]))
    return {k: [v[x] for x in LOADS] for k, v in out.items() if k not in skipped}


def fig_main(data: dict, out: Path, share: int, name: str):
    models = [m for m in MODELS if any(k[:2] == (m, share) for k in data)]
    rows = [(2, "Strict tier (chat)"), (3, "Loose tier (agents)")]
    fig, axes = plt.subplots(2, len(models), figsize=(6.75, 2.75), sharey=True, sharex="col",
                             squeeze=False)
    for c, m in enumerate(models):
        for r, (col, label) in enumerate(rows):
            ax = axes[r][c]
            ax.axhline(TARGET, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1.5)
            for pol in POLICY:
                pts = data.get((m, share, pol))
                if pts:
                    plot_policy(ax, [p[0] for p in pts], [p[col] for p in pts], pol, zorder=3)
            ax.set_ylim(0, 104)
            ax.set_yticks([0, 30, 60, 90])
            ax.margins(x=0.08)
            ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            if c == 0:
                ax.set_ylabel(f"{label}\nSLO attainment (%)")
        axes[0][c].set_title(m, fontweight="bold")
        axes[1][c].set_xlabel("request rate (req/s per GPU)")
    h = {}
    for ax in axes.flat:
        h.update({l: x for x, l in zip(*ax.get_legend_handles_labels())})
    names = [p[0] for p in POLICY.values() if p[0] in h]
    top_legend(fig, [h[n] for n in names], names)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.5, h_pad=0.5)
    save(fig, out / name)


def goodput(pts):
    """(rate, True) at the 90 % crossing; (lowest tested rate, False) if already below 90 % there."""
    if pts[0][1] < TARGET:
        return pts[0][0], False
    for (xa, a, *_), (xb, b, *_) in zip(pts, pts[1:]):
        if b < TARGET:
            return xa + (a - TARGET) / (a - b) * (xb - xa), True
    return pts[-1][0], True


def fig_goodput(data: dict, out: Path):
    shares = [25, 50, 75]
    models = [m for m in MODELS if any(k[0] == m for k in data)]
    fig, axes = plt.subplots(len(shares), 1, figsize=(3.25, 3.4), sharex=True, sharey=True)
    w = 0.8 / len(POLICY)
    top = 0.0
    for ax, s in zip(axes, shares):
        ax.grid(axis="x", visible=False)
        for k, (pol, (_, col, _)) in enumerate(POLICY.items()):
            for g, m in enumerate(models):
                pts = data.get((m, s, pol))
                if not pts:
                    continue
                v, reached = goodput(pts)
                top = max(top, v)
                print(f"goodput {m} {s} % {pol}: {'' if reached else '< '}{v:.2f}")
                x = g + (k - (len(POLICY) - 1) / 2) * w
                kw = dict(color=col) if reached else dict(facecolor="white", edgecolor=col,
                                                          hatch="/////", lw=0.6)
                ax.bar(x, v, width=w * 0.88, zorder=3, **kw)
        ax.set_ylabel(f"{s} % strict\nreq/s per GPU")
    axes[0].set_ylim(0, top * 1.1)
    axes[0].set_xlim(-0.55, len(models) - 0.45)
    axes[-1].set_xticks(range(len(models)), models)
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    handles = [Patch(color=c) for _, c, _ in POLICY.values()]
    handles.append(Patch(facecolor="white", edgecolor=INK2, hatch="/////", lw=0.6))
    fig.legend(handles, [p[0] for p in POLICY.values()] + ["below lowest load"],
               loc="upper center", ncol=5, fontsize=5.6, handlelength=1.0, columnspacing=0.7,
               handletextpad=0.35, bbox_to_anchor=(0.53, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.3)
    save(fig, out / "fig_goodput")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/paper_loads.csv")
    ap.add_argument("--out", default="icml2027/figures")
    ap.add_argument("--share", type=int, default=50, help="strict share (%%) of the attainment curves")
    a = ap.parse_args()
    apply()
    data = load(a.data)
    out = Path(a.out)
    fig_main(data, out, a.share, "fig_main_curves" + ("" if a.share == 50 else f"_c{a.share}"))
    if a.share == 50:
        fig_goodput(data, out)


if __name__ == "__main__":
    main()
