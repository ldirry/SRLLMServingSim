#!/usr/bin/env python3
"""Draft versions of two paper figures, from data we already have.

  python scripts/plot_paper_mockups.py --grid current/current_slurm_output.txt \
      --runs outputs/slo/sr --out icml2027/figures

fig3_attainment: SLO attainment vs relative load, per tier (rows) x strict share
  (columns). Source: the regime-grid reports (jobs 10665 / 10666, simulator, w600
  regimes, seeds 3-4). The reports give the overall attainment at x0.5-x1.5 and the
  chat-tier attainment at x1-x1.5 only; the agent row stays empty until the per-tier
  numbers are exported. SymRoute is a stand-in: sr#351, an earlier SR expression.
fig_convergence: best training fitness so far vs simulations for three searches on
  the old 3-tier mix (runs 4-6, 50 / 40 min budgets), and every candidate of the
  random-init run. Reconstructed from candidates.json + simulation CSV times.

Every figure says in its own footer what is a stand-in or missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette, categorical slots 1-3 (validated all-pairs, light mode);
# orange / aqua are below 3:1 on white, so every series also has its own marker
# and the legend names it.
C_SR, C_LMETRIC, C_LOAD = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL_D, NEUTRAL_L = "#4d4d4d", "#9c9c9c"
LOADS = [0.5, 0.75, 1.0, 1.25, 1.5]

METHODS = [  # (report label, legend name, color, marker)
    ("load", "vLLM-LOAD", C_LOAD, "s"),
    ("lmetric", "LMETRIC", C_LMETRIC, "^"),
    ("sr351", "SymRoute (stand-in: sr#351)", C_SR, "o"),
]


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def parse_grid(text: str) -> dict:
    """{regime: {"share": "25 %", "overall": {pol: [5]}, "chat": {pol: [3]}}}"""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"=== (w\d+c\d+): .*chat share (\d+) %", line)
        if m:
            cur = out.setdefault(m.group(1), {"share": m.group(2), "overall": {}, "chat": {}})
            continue
        if cur is None:
            continue
        f = line.split()
        if len(f) >= 9 and f[0] in {k for k, *_ in METHODS} | {"pbs", "avoid", "srtier"}:
            try:
                cur["overall"][f[0]] = [float(v) for v in f[1:6]]
            except ValueError:
                continue
            m = re.search(r"(\d+) /\s+(\d+) /\s+(\d+)\s*$", line)
            if m:
                cur["chat"][f[0]] = [float(v) for v in m.groups()]
    return out


def fig3(grid: dict, out: Path):
    regimes = [("w600c25", "25 %"), ("w600c50", "50 %"), ("w600c60", "60 %")]
    rows = [("overall", "All requests"), ("chat", "Chat tier (strict)"),
            ("agent", "Agent tier (loose)")]
    fig, axes = plt.subplots(3, 3, figsize=(6.75, 5.4), sharex=True, sharey=True)
    for c, (rg, share) in enumerate(regimes):
        d = grid[rg]
        for r, (key, rname) in enumerate(rows):
            ax = axes[r][c]
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.axhline(90, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
            if r == 0:
                ax.set_title(f"strict share {share}")
            if c == 0:
                ax.set_ylabel(f"{rname}\nSLO attainment (%)")
            if key == "agent":
                ax.text(0.5, 0.5, "per-tier numbers\nnot exported yet", ha="center",
                        va="center", transform=ax.transAxes, color=INK2)
            for lab, name, col, mk in METHODS:
                ys = d[key].get(lab) if key != "agent" else None
                if not ys:
                    continue
                xs = LOADS if key == "overall" else LOADS[2:]
                ax.plot(xs, ys, color=col, lw=1.6, marker=mk, ms=4.5,
                        markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
            ax.set_ylim(0, 103)
            ax.set_xticks(LOADS, ["0.5", "0.75", "1", "1.25", "1.5"])
            if r == 2:
                ax.set_xlabel("load (x LMETRIC knee)")
    axes[1][0].annotate("90 % target", (0.5, 90), xytext=(0.47, 93), color=INK2, fontsize=7)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "DRAFT, simulator data (regime grid, jobs 10665/10666, 600 s window, "
             "held-out seeds 3-4). SymRoute = sr#351 stand-in; PolyServe not run yet; "
             "chat tier only at x1-x1.5.", fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out / "fig3_attainment")


def load_events(run: Path):
    cands = {c["id"]: c for c in json.loads((run / "candidates.json").read_text())}
    ev = []
    for c in cands.values():
        sid = hashlib.sha1(c["expr"].encode()).hexdigest()[:10]
        for wl, r in c["results"].items():
            f = run / "sims" / f"{wl}__{sid}.csv"
            if f.exists():
                ev.append((f.stat().st_mtime, c["id"], wl, r["slo_pct"]))
    ev.sort()
    return cands, [(i, wl, s) for _, i, wl, s in ev]


def is_ref(c) -> bool:
    return bool(c.get("ref")) or c["origin"].startswith(("import", "ref"))


def rungs_of(run: Path):
    for line in (run / "progress.log").read_text().splitlines():
        m = re.search(r"rungs (\[\[.*\]\]), eta", line)
        if m:
            return json.loads(m.group(1).replace("'", '"'))
    raise SystemExit(f"no rungs in {run}/progress.log")


def trace(run: Path):
    rungs = rungs_of(run)
    first, every = rungs[0][0], [w for r in rungs for w in r]
    cands, events = load_events(run)
    res, pts, best, bT = {}, [], [], None
    for x, (cid, wl, slo) in enumerate(events, 1):
        res.setdefault(cid, {})[wl] = slo
        c = cands[cid]
        if is_ref(c):
            continue
        if wl == first:
            pts.append((x, slo))
        if all(w in res[cid] for w in every):
            f = sum(res[cid][w] for w in every) / len(every)
            if bT is None or f > bT:
                bT = f
                best.append((x, bT))
    lm = next(sum(c["results"][w]["slo_pct"] for w in every) / len(every)
              for c in cands.values() if c["origin"] == "import:lmetric")
    lm0 = next(c["results"][first]["slo_pct"] for c in cands.values()
               if c["origin"] == "import:lmetric")
    return best, pts, lm, lm0, len(events)


def fig_conv(runs: Path, out: Path):
    variants = [  # run dir, legend, color, line style
        ("run6_mix3_unseeded", "random init, all features", C_SR, "-"),
        ("run4_mix3_seeded", "hand-written seeds", NEUTRAL_D, "-"),
        ("run5_mix3_tierfree", "random init, P and BS only", NEUTRAL_L, (0, (4, 2))),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.5))
    lm = None
    for d, name, col, ls in variants:
        best, pts, lm, lm0, n = trace(runs / d)
        xs = [x for x, _ in best] + [n]
        ys = [y for _, y in best] + [best[-1][1]]
        a.step(xs, ys, where="post", color=col, ls=ls, lw=1.6, label=name)
        if d == variants[0][0]:
            b.scatter([x for x, _ in pts], [y for _, y in pts], s=9, color=NEUTRAL_L,
                      lw=0, label="candidate", zorder=2)
            run_best, bx, by = None, [], []
            for x, y in pts:
                run_best = y if run_best is None else max(run_best, y)
                bx.append(x)
                by.append(run_best)
            b.step(bx + [n], by + [by[-1]], where="post", color=C_SR, lw=1.6,
                   label="best so far", zorder=3)
            b.axhline(lm0, color=C_LMETRIC, lw=1.2, ls=(0, (5, 3)), zorder=1)
            b.annotate(f"LMETRIC {lm0:.1f}", (0.6, lm0), xycoords=("axes fraction", "data"),
                       xytext=(0, -9), textcoords="offset points", color=INK2, fontsize=7)
    a.axhline(lm, color=C_LMETRIC, lw=1.2, ls=(0, (5, 3)), zorder=1)
    a.annotate(f"LMETRIC {lm:.1f}", (0.02, lm), xycoords=("axes fraction", "data"),
               xytext=(0, -9), textcoords="offset points", color=INK2, fontsize=7)
    a.set_title("(a) best training fitness so far")
    a.set_ylabel("mean SLO attainment (%)")
    lo = min(lm, 80)
    a.set_ylim(lo - 4, 96)
    b.set_title("(b) every candidate, random init (first rung)")
    b.set_ylim(0, 100)
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("simulations finished")
    a.legend(loc="lower right", fontsize=7)
    b.legend(loc="lower right", fontsize=7)
    fig.text(0.01, 0.005, "DRAFT, old 3-tier mix (runs 4-6, 40-50 min searches, simulator). "
             "Paper version: w600 regimes, 4 h search, plus a random-search baseline.",
             fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out / "fig_convergence")


def save(fig, prefix: Path):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", f"{prefix}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default="current/current_slurm_output.txt")
    ap.add_argument("--runs", default="outputs/slo/sr")
    ap.add_argument("--out", default="icml2027/figures")
    a = ap.parse_args()
    style()
    fig3(parse_grid(Path(a.grid).read_text()), Path(a.out))
    fig_conv(Path(a.runs), Path(a.out))


if __name__ == "__main__":
    main()
