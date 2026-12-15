#!/usr/bin/env python3
"""Early drafts of two figures (the result figures come from scripts/plot_paper_results.py).

  python scripts/plot_paper_mockups.py --runs outputs/slo/sr --out icml2027/figures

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

METHODS = [  # (report label, legend name, color, marker)
    ("load", "vLLM-LOAD", C_LOAD, "s"),
    ("lmetric", "LMETRIC", C_LMETRIC, "^"),
    ("polyserve", "PolyServe (not run yet)", C_POLY, "D"),
    ("sr351", "SymRoute (stand-in: sr#351)", C_SR, "o"),
]


def style():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_style
    paper_style.apply()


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


# Held-out simulated vs real SLO attainment (%), calibrated simulator (real_10619),
# loads x0.5 / x0.75 / x1 / x1.25, old 120 s mix (results/slo_routing_results.md,
# "The simulator now predicts the real router", jobs 10622 / 10632).
FIDELITY = {
    "lmetric": ([99.2, 97.1, 82.1, 78.7], [99.7, 96.0, 84.4, 80.0]),
    "sr351": ([99.8, 99.3, 97.5, 85.9], [99.7, 97.9, 93.4, 79.4]),
}


def fig_fidelity(out: Path):
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.plot([70, 100], [70, 100], color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.fill_between([70, 100], [67, 97], [73, 103], color=GRID, zorder=0, lw=0)
    for lab, name, col, mk in METHODS:
        if lab not in FIDELITY:
            continue
        sim, real = FIDELITY[lab]
        ax.scatter(sim, real, s=26, color=col, marker=mk, edgecolors="white",
                   linewidths=0.6, label=name, zorder=3)
    ax.set_xlim(70, 101)
    ax.set_ylim(70, 101)
    ax.set_xlabel("simulated SLO attainment (%)", fontsize=7)
    ax.set_ylabel("real SLO attainment (%)", fontsize=7)
    ax.text(71, 98.5, "shaded: within 3 pp", fontsize=6, color=INK2)
    ax.tick_params(labelsize=6.5)
    ax.legend(loc="lower right", fontsize=6.3)
    fig.text(0.01, 0.0, "DRAFT: calibrated simulator, old 120 s mix (jobs 10622/10632);\n"
             "uncalibrated points and the paper workloads not yet.", fontsize=4.8, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out / "fig_fidelity")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="outputs/slo/sr")
    ap.add_argument("--out", default="icml2027/figures")
    a = ap.parse_args()
    style()
    fig_fidelity(Path(a.out))
    fig_conv(Path(a.runs), Path(a.out))


if __name__ == "__main__":
    main()
