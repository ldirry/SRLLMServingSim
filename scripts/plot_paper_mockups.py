#!/usr/bin/env python3
"""Draft versions of the paper figures, from data we already have.

  python scripts/plot_paper_mockups.py --grid current/current_slurm_output.txt \
      --runs outputs/slo/sr --out icml2027/figures

fig_main_curves: SLO attainment vs request rate per GPU, tier (rows) x model
  (columns), SOLA-style. Only the Llama-3.1-8B column has data so far: the regime-grid
  reports (jobs 10665 / 10666, simulator, w600 regimes, seeds 3-4). SymRoute is a
  stand-in: sr#351, an earlier SR expression.
  Rows: tight tier (chat) and loose tier (agents) at 50 % strict share (the share the
  search never trains on; it trains on 25 % and 75 %).
  The reports give the chat tier at x1-x1.5 only; the agent panel stays empty until the
  per-tier numbers are exported.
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


# Cluster request rate (req/s, 4 GPUs) at each regime's LMETRIC knee (jobs 10665/10666).
KNEE_RPS = {"w600c25": 3.87, "w600c50": 3.47, "w600c60": 3.29, "w600c75": 3.05}
N_GPU = 4
MODELS = ["Qwen3-8B", "Qwen3-14B", "Qwen3-30B-A3B", "Llama-3.2-3B", "Llama-3.1-8B"]
DATA_MODEL = "Llama-3.1-8B"   # the only model with runs so far (simulator)


def per_gpu(rg):
    return [x * KNEE_RPS[rg] / N_GPU for x in LOADS]


def plot_methods(ax, xs, series: dict, legend: bool):
    """One line per method; a method without data still gets a legend entry."""
    for lab, name, col, mk in METHODS:
        ys = series.get(lab)
        if not ys:
            if legend:
                ax.plot([], [], color=col, lw=1.4, marker=mk, ms=3.8,
                        markeredgecolor="white", label=name)
            continue
        ax.plot(xs[-len(ys):], ys, color=col, lw=1.4, marker=mk, ms=3.8,
                markeredgecolor="white", markeredgewidth=0.7, label=name, zorder=3)


def target_line(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axhline(90, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 50, 90])


def fig_main(grid: dict, out: Path, rg: str = "w600c50"):
    """SOLA-style main figure: tight / loose tier (rows) x model (columns), absolute load."""
    from matplotlib.ticker import MaxNLocator
    rows = [("chat", "Tight tier (chat)"), ("agent", "Loose tier (agents)")]
    xs = per_gpu(rg)
    fig, axes = plt.subplots(len(rows), len(MODELS), figsize=(6.75, 2.75), sharey=True)
    for c, model in enumerate(MODELS):
        for r, (key, rname) in enumerate(rows):
            ax = axes[r][c]
            target_line(ax)
            if r == 0:
                ax.set_title(model, fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{rname}\nSLO attainment (%)", fontsize=7)
            if model != DATA_MODEL:
                ax.text(0.5, 0.45, "not run yet", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=7)
                ax.set_xticks([])
                continue
            ax.set_xlim(xs[0] - 0.06, xs[-1] + 0.06)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=6.5)
            if r == len(rows) - 1:
                ax.set_xlabel("req/s per GPU", fontsize=7)
            if key == "agent":
                ax.text(0.5, 0.45, "not exported yet", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=7)
                continue
            plot_methods(ax, xs, grid[rg][key], legend=(r == 0))
    h, l = axes[0][MODELS.index(DATA_MODEL)].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.text(0.01, 0.005, "DRAFT: Llama-3.1-8B = simulator regime grid (w600c50, jobs 10665/10666, "
             "held-out seeds 3-4; chat tier only from the knee up), SymRoute = sr#351 stand-in; "
             "agent tier, PolyServe and the other models not yet.", fontsize=5.3, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92), w_pad=0.4, h_pad=0.6)
    save(fig, out / "fig_main_curves")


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


# Goodput = highest request rate per GPU with >= 90 % SLO attainment (DistServe / SOLA),
# real 4x A40 runs, interpolated over x0.75-x1.5 of each model's LMETRIC knee
# (results/slo_routing_results.md). ("<", v): below the lowest tested load, v = that load.
# Llama-3.1-8B: job 10707 + stage 1/2 baselines; LOAD at 75 % from the SLO-scale data
#   (x0.75 94.7 %, x1 67.7 %). Qwen3-8B: jobs 10715 + 10717.
# Llama-3.2-3B: job 10720 (LOAD / PolyServe pending, job B). Qwen3-14B: jobs 10718/10719
#   (parked; LOAD / PolyServe missing). Qwen3-30B-A3B: not run.
GOODPUT_RPS = {
    "25 %": {"Llama-3.1-8B": {"load": ("<", 0.73), "lmetric": 0.97, "polyserve": 0.82, "symroute": 1.15},
             "Qwen3-8B": {"load": ("<", 0.87), "lmetric": 1.01, "polyserve": 0.92, "symroute": 1.14},
             "Llama-3.2-3B": {"lmetric": 1.55, "symroute": 1.77},
             "Qwen3-14B": {"lmetric": 0.68, "symroute": 0.65}},
    "50 %": {"Llama-3.1-8B": {"load": ("<", 0.65), "lmetric": 0.81, "polyserve": 0.92, "symroute": 1.02},
             "Qwen3-8B": {"load": 0.70, "lmetric": 0.78, "polyserve": 0.97, "symroute": 0.99},
             "Llama-3.2-3B": {"lmetric": 1.23, "symroute": 1.43},
             "Qwen3-14B": {"lmetric": 0.71, "symroute": 0.61}},
    "75 %": {"Llama-3.1-8B": {"load": 0.60, "lmetric": 0.70, "polyserve": 0.77, "symroute": 0.85},
             "Qwen3-8B": {"load": 0.63, "lmetric": 0.70, "polyserve": 0.78, "symroute": 0.84},
             "Llama-3.2-3B": {"lmetric": 1.24, "symroute": 1.34},
             "Qwen3-14B": {"lmetric": 0.66, "symroute": 0.66}},
}
METHODS_REAL = [("load", "vLLM-LOAD", C_LOAD), ("lmetric", "LMETRIC", C_LMETRIC),
                ("polyserve", "PolyServe", C_POLY), ("symroute", "SymRoute", C_SR)]


def fig_goodput(out: Path):
    """Goodput in req/s per GPU at >= 90 % attainment, per model (groups) and strict share (rows)."""
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(len(GOODPUT_RPS), 1, figsize=(3.25, 3.7), sharex=True)
    n = len(METHODS_REAL)
    w = 0.8 / n
    ymax = max(v if not isinstance(v, tuple) else v[1]
               for d in GOODPUT_RPS.values() for m in d.values() for v in m.values())
    for a, (share, data) in zip(axes, GOODPUT_RPS.items()):
        a.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for k, (lab, name, col) in enumerate(METHODS_REAL):
            for g, model in enumerate(MODELS):
                v = data.get(model, {}).get(lab)
                if v is None:
                    continue
                x = g + (k - (n - 1) / 2) * w
                if isinstance(v, tuple):   # below the lowest tested load: hatched, no fill
                    a.bar(x, v[1], width=w * 0.88, facecolor="white", edgecolor=col,
                          hatch="////", lw=0.6, zorder=3)
                else:
                    a.bar(x, v, width=w * 0.88, color=col, zorder=3)
        for g, model in enumerate(MODELS):
            if model not in data:
                a.text(g, 0.3, "not run", ha="center", va="center", color=INK2, fontsize=5.5)
        a.set_xlim(-0.6, len(MODELS) - 0.4)
        a.set_ylim(0, ymax * 1.12)
        a.set_ylabel(f"{share} strict\nreq/s per GPU", fontsize=6.8)
        a.tick_params(labelsize=6.3)
    axes[-1].set_xticks(range(len(MODELS)), [m.replace("-", "-\n", 1) for m in MODELS],
                        fontsize=6.3)
    axes[-1].tick_params(axis="x", length=0)
    handles = [Patch(color=col) for _, _, col in METHODS_REAL]
    handles.append(Patch(facecolor="white", edgecolor=INK2, hatch="////", lw=0.6))
    fig.legend(handles, [m[1] for m in METHODS_REAL] + ["below lowest load"],
               loc="upper center", ncol=3, fontsize=6.0, handlelength=1.1, columnspacing=0.8,
               bbox_to_anchor=(0.55, 1.0))
    fig.text(0.01, 0.0, "DRAFT: Llama-3.2-3B / Qwen3-14B without LOAD and PolyServe yet; "
             "Qwen3-30B-A3B not run.", fontsize=4.8, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.88), h_pad=0.3)
    save(fig, out / "fig_goodput")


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


def load_tiers(path: Path):
    """Per request of a mixed workload: (app, prompt toks, output toks, TTFT SLO, TPOT SLO)."""
    rows = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        app = d.get("app") or ("agent" if "session_id" in d else "chat")
        for s in d.get("sub_requests", [d]):
            if s.get("ttft_slo_ms") is None:
                continue
            rows.append((app, s["input_toks"], s["output_toks"], s["ttft_slo_ms"],
                         s["tpot_slo_ms"]))
    return rows


def fig_teaser(wl: Path, out: Path):
    """Figure 1(b): what the two tiers ask for (no results): per-request TTFT and TPOT SLO."""
    import statistics as st
    rows = load_tiers(wl)
    tiers = [  # app, name, rule, face, edge, label position (TTFT s, TPOT ms)
        ("chat", "chat (strict)", "TTFT 3x, TPOT 1.75x isolated", "white", INK, (0.215, 80)),
        ("agent", "agent calls (loose)", "TTFT 6x, TPOT 4x isolated", "#9c9c9c", "#9c9c9c",
         (0.215, 152)),
    ]
    fig, ax = plt.subplots(figsize=(2.6, 2.1))
    for app, name, rule, face, edge, (lx, ly) in tiers:
        r = [x for x in rows if x[0] == app]
        ax.scatter([x[3] / 1000 for x in r], [x[4] for x in r], s=9, marker="s",
                   facecolors=face, edgecolors=edge, linewidths=0.5, alpha=0.85,
                   zorder=3 if app == "chat" else 2)
        pin = st.median(x[1] for x in r)
        pout = st.median(x[2] for x in r)
        ax.text(lx, ly, f"{name}\n{rule}\nmedian {pin / 1000:.1f}k prompt / {pout:.0f} output tokens",
                fontsize=5.5, color=INK, va="center", ha="left")
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.2, 4.5)
    ax.set_ylim(0, 175)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlabel("TTFT SLO (s)")
    ax.set_ylabel("TPOT SLO (ms)")
    ax.grid(color=GRID, lw=0.5, zorder=0)
    fig.text(0.01, 0.0, f"DRAFT: {wl.name}, old 120 s mix (same tier rules as the paper);\n"
             "one square per request.", fontsize=4.8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out / "fig_teaser_slo")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default="current/current_slurm_output.txt")
    ap.add_argument("--runs", default="outputs/slo/sr")
    ap.add_argument("--out", default="icml2027/figures")
    ap.add_argument("--tier-workload", default="workloads/slo/mix-L1-s3.jsonl")
    a = ap.parse_args()
    style()
    grid = parse_grid(Path(a.grid).read_text())
    fig_main(grid, Path(a.out))
    fig_goodput(Path(a.out))
    fig_fidelity(Path(a.out))
    fig_conv(Path(a.runs), Path(a.out))
    fig_teaser(Path(a.tier_workload), Path(a.out))


if __name__ == "__main__":
    main()
