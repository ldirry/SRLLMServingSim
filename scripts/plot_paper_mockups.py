#!/usr/bin/env python3
"""Draft versions of the paper figures, from data we already have.

  python scripts/plot_paper_mockups.py --grid current/current_slurm_output.txt \
      --runs outputs/slo/sr --out icml2027/figures

fig_main_curves: SLO attainment vs request rate per GPU, strict share (rows) x model
  (columns), SOLA-style. Only the Llama-3.1-8B column has data so far: the regime-grid
  reports (jobs 10665 / 10666, simulator, w600 regimes, seeds 3-4). SymRoute is a
  stand-in: sr#351, an earlier SR expression.
fig_tiers: all requests / chat tier / agent tier for one model and share (analysis).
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
KNEE_RPS = {"w600c25": 3.87, "w600c50": 3.47, "w600c60": 3.29}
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


def fig_main(grid: dict, out: Path):
    """SOLA-style main figure: strict share (rows) x model (columns), absolute load."""
    from matplotlib.ticker import MaxNLocator
    rows = [("w600c25", "25 %"), ("w600c60", "60 %")]
    fig, axes = plt.subplots(len(rows), len(MODELS), figsize=(6.75, 2.75), sharey=True)
    for c, model in enumerate(MODELS):
        for r, (rg, share) in enumerate(rows):
            ax = axes[r][c]
            target_line(ax)
            if r == 0:
                ax.set_title(model, fontsize=7)
            if c == 0:
                ax.set_ylabel(f"strict share {share}\nSLO attainment (%)", fontsize=7)
            if model != DATA_MODEL:
                ax.text(0.5, 0.45, "not run yet", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=7)
                ax.set_xticks([])
                continue
            plot_methods(ax, per_gpu(rg), grid[rg]["overall"], legend=(r == 0))
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=6.5)
            if r == len(rows) - 1:
                ax.set_xlabel("req/s per GPU", fontsize=7)
    h, l = axes[0][MODELS.index(DATA_MODEL)].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.text(0.01, 0.005, "DRAFT: Llama-3.1-8B column = simulator regime grid (jobs 10665/10666, "
             "600 s, held-out seeds 3-4), SymRoute = sr#351 stand-in; PolyServe and the other "
             "models not run yet.", fontsize=5.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92), w_pad=0.4, h_pad=0.6)
    save(fig, out / "fig_main_curves")


def fig_tiers(grid: dict, out: Path, rg: str = "w600c60"):
    """Analysis figure: all requests / chat tier / agent tier, one model and share."""
    panels = [("overall", "All requests"), ("chat", "Chat tier (strict)"),
              ("agent", "Agent tier (loose)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.0), sharey=True, sharex=True)
    xs = per_gpu(rg)
    axes[0].set_xlim(xs[0] - 0.06, xs[-1] + 0.06)
    for k, (key, title) in enumerate(panels):
        ax = axes[k]
        target_line(ax)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("req/s per GPU", fontsize=7)
        ax.set_xticks(xs, [f"{x:.2f}" for x in xs], fontsize=6.5)
        if key == "agent":
            ax.text(0.5, 0.45, "per-tier numbers\nnot exported yet", ha="center",
                    va="center", transform=ax.transAxes, color=INK2, fontsize=7)
            continue
        plot_methods(ax, xs, grid[rg][key], legend=(k == 0))
    axes[0].set_ylabel("SLO attainment (%)", fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.text(0.01, 0.005, f"DRAFT: simulator, {rg} (60 % strict share), Llama-3.1-8B, jobs "
             "10665/10666; SymRoute = sr#351 stand-in; chat tier only from the knee upward.",
             fontsize=5.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88), w_pad=0.6)
    save(fig, out / "fig_tiers")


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
    fig_tiers(grid, Path(a.out))
    fig_conv(Path(a.runs), Path(a.out))
    fig_teaser(Path(a.tier_workload), Path(a.out))


if __name__ == "__main__":
    main()
