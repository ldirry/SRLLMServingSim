#!/usr/bin/env python3
"""Draft versions of two paper figures, from data we already have.

  python scripts/plot_paper_mockups.py --grid current/current_slurm_output.txt \
      --runs outputs/slo/sr --out icml2027/figures

fig_attainment: SLO attainment vs relative load, per tier (rows) x strict share
  (columns). Source: the regime-grid reports (jobs 10665 / 10666, simulator, w600
  regimes, seeds 3-4). The reports give the overall attainment at x0.5-x1.5 and the
  chat-tier attainment at x1-x1.5 only; the agent row stays empty until the per-tier
  numbers are exported. SymRoute is a stand-in: sr#351, an earlier SR expression.
fig_convergence: one search (random init): every candidate (first workload and, if it
  passed every rung, full training set) and the best on the full training set so far.
  Old 3-tier mix run 6; reconstructed from candidates.json + simulation CSV times.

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

# reference palette, categorical slots 1-3 (validated all-pairs, light mode; no
# four hues pass, so the weakest baseline, vLLM-LOAD, is a neutral gray).
# Orange / aqua are below 3:1 on white, so every series also has its own marker
# and the legend names it.
C_SR, C_LMETRIC, C_POLY = "#257de0", "#f47230", "#00b894"
C_LOAD = "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL_D, NEUTRAL_L = "#4d4d4d", "#9c9c9c"
LOADS = [0.5, 0.75, 1.0, 1.25, 1.5]

METHODS = [  # (report label, legend name, color, marker)
    ("load", "vLLM-LOAD", C_LOAD, "s"),
    ("lmetric", "LMETRIC", C_LMETRIC, "^"),
    ("polyserve", "PolyServe (not run yet)", C_POLY, "D"),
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
                    if (r, c) == (0, 0):  # keep it in the legend
                        ax.plot([], [], color=col, lw=1.6, marker=mk, ms=4.5,
                                markeredgecolor="white", label=name)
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
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.text(0.01, 0.005, "DRAFT, simulator data (regime grid, jobs 10665/10666, 600 s window, "
             "held-out seeds 3-4). SymRoute = sr#351 stand-in; PolyServe not run yet; "
             "chat tier only at x1-x1.5.", fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out / "fig_attainment")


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
    """Events of one search: first-rung points, full-training-set points, best so far."""
    rungs = rungs_of(run)
    first, every = rungs[0][0], [w for r in rungs for w in r]
    cands, events = load_events(run)
    res, first_pts, full_pts, best, bT = {}, [], [], [], None
    for x, (cid, wl, slo) in enumerate(events, 1):
        res.setdefault(cid, {})[wl] = slo
        if is_ref(cands[cid]):
            continue
        if wl == first:
            first_pts.append((x, slo))
        if wl in every and all(w in res[cid] for w in every):
            f = sum(res[cid][w] for w in every) / len(every)
            full_pts.append((x, f))
            if bT is None or f > bT:
                bT = f
                best.append((x, bT))

    def ref(origin):
        for c in cands.values():
            if c["origin"] == origin and all(w in c["results"] for w in every):
                return sum(c["results"][w]["slo_pct"] for w in every) / len(every)
        return None

    return dict(first=first_pts, full=full_pts, best=best, n=len(events),
                lmetric=ref("import:lmetric"), load=ref("import:load"),
                n_cand=sum(1 for c in cands.values() if not is_ref(c)))


def fig_conv(runs: Path, out: Path, run_name: str = "run6_mix3_unseeded"):
    t = trace(runs / run_name)
    fig, ax = plt.subplots(figsize=(3.25, 2.4))
    ax.scatter(*zip(*t["first"]), s=8, color="#c4c4c4", lw=0, zorder=2,
               label="candidate, first workload")
    ax.scatter(*zip(*t["full"]), s=12, color=NEUTRAL_D, lw=0, zorder=3,
               label="candidate, full training set")
    bx = [x for x, _ in t["best"]] + [t["n"]]
    by = [y for _, y in t["best"]] + [t["best"][-1][1]]
    ax.step(bx, by, where="post", color=C_SR, lw=1.8, zorder=4,
            label="SymRoute, best so far")
    for key, name, col in (("lmetric", "LMETRIC", C_LMETRIC), ("load", "vLLM-LOAD", C_LOAD)):
        y = t[key]
        if y is None:
            continue
        ax.axhline(y, color=col, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.annotate(f"{name} {y:.1f}", (0.98, y), xycoords=("axes fraction", "data"),
                    xytext=(0, -8), textcoords="offset points", ha="right",
                    color=INK2, fontsize=6.5)
    ax.set_xlim(0, t["n"] * 1.02)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel("simulations finished")
    ax.set_ylabel("SLO attainment (%)")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.6)
    fig.text(0.01, 0.005, f"DRAFT: random-init search on the old 3-tier mix (run 6, 50 min, "
             f"{t['n_cand']} candidates). Paper: 4 h search, w600 regimes.",
             fontsize=5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out / "fig_convergence")


def save(fig, prefix: Path):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", f"{prefix}.pdf/.png")


# Real 4xA40, old 120 s two-tier mix, x1.25 of the knee, mean of seeds 3-4
# (job 10632, results/slo_routing_results.md): (all, chat T1, agent T2) SLO %.
TEASER = [
    ("vLLM-LOAD", C_LOAD, (62.1, 17, 78)),
    ("LMETRIC", C_LMETRIC, (80.0, 28, 99)),
    ("PolyServe", C_POLY, (77.0, 32, 93)),
    ("SymRoute", C_SR, (90.9, 73, 98)),
]


def fig_teaser(out: Path):
    groups = ["chat tier\n(strict)", "agent tier\n(loose)", "all\nrequests"]
    order = (1, 2, 0)
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    n = len(TEASER)
    w = 0.8 / n
    for k, (name, col, vals) in enumerate(TEASER):
        xs = [g + (k - (n - 1) / 2) * w for g in range(len(groups))]
        ys = [vals[i] for i in order]
        ax.bar(xs, ys, width=w * 0.88, color=col, label=name, zorder=3)
        if name in ("LMETRIC", "SymRoute"):  # label only the two the text compares
            for x, y in zip(xs, ys):
                ax.text(x, y + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=5.5,
                        color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("SLO attainment (%)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=6.5,
               handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(0.55, 1.0))
    fig.text(0.01, 0.0, "DRAFT: real 4xA40, old 120 s mix (job 10632), x1.25 knee.\n"
             "SymRoute stand-in = srtier.", fontsize=5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    save(fig, out / "fig_teaser_tiers")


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
    fig_teaser(Path(a.out))


if __name__ == "__main__":
    main()
