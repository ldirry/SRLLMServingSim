#!/usr/bin/env python3
"""Decode step time vs. batch size per model, from the A40 kernel profiles (no runs).

Why does batch size dominate on Llama-3.2-3B? A decode step reads the weights once plus the KV
of every running request. A small model has a low fixed cost per step, so each request adds a
larger share of it. This script takes the simulator's own kernel lookup
(serving/core/trace_generator.py, the profiles in profiler/perf/A40/<model>/bf16) for a
decode-only batch of b requests with context c each, and plots the step time relative to b = 1.
Kernel time only: no calibration knobs, no prefill chunks, no scheduler overhead.

  python scripts/plot_step_time.py compute   # -> results/paper_step_time.csv (models with a profile)
  python scripts/plot_step_time.py plot      # -> icml2027/figures/fig_step_time.pdf/.png
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CSV = REPO / "results" / "paper_step_time.csv"
FIG = REPO / "icml2027" / "figures" / "fig_step_time"
# name in the paper -> model id (configs/model/<id>.json, profiler/perf/A40/<id>/bf16)
MODELS = {"Llama-3.2-3B": "unsloth/Llama-3.2-3B", "Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
          "Qwen3-8B": "Qwen/Qwen3-8B", "Qwen3-14B": "Qwen/Qwen3-14B"}
BATCHES = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32]
CONTEXTS = [2048, 16384]          # about a chat request's / an agent call's context
# mean running requests per engine under LMETRIC at x1 (engine logs, Table "bottleneck")
TYPICAL_BATCH = {"Llama-3.2-3B": 13.3, "Llama-3.1-8B": 13.9, "Qwen3-8B": 16.8, "Qwen3-14B": 18.7}
PLACEMENT = {"default": {"weights": "LOCAL", "kv_loc": "LOCAL", "kv_evict_loc": "LOCAL"},
             "layer": {}}


def compute(_args) -> None:
    sys.path.insert(0, str(REPO))
    logging.disable(logging.CRITICAL)
    from serving.core import trace_generator as tg
    rows = []
    for name, mid in MODELS.items():
        if not (REPO / "profiler" / "perf" / "A40" / mid / "bf16" / "meta.yaml").exists():
            print(f"skip {name}: no profile in profiler/perf/A40/{mid}/bf16")
            continue
        cfg = json.loads((REPO / "configs" / "model" / f"{mid}.json").read_text())
        cwd = os.getcwd()
        os.chdir(REPO / "serving")            # the simulator resolves ../profiler/perf from here
        try:
            for c in CONTEXTS:
                for b in BATCHES:
                    batch = types.SimpleNamespace(
                        batch_id=0, requests=[types.SimpleNamespace(id=i) for i in range(b)],
                        total_len=b, num_prefill=0, num_decode=b, prefill_q_list=[],
                        prefill_k_list=[], decode_k_list=[c] * b)
                    out, _ = tg._synthesize_trace("A40", mid, cfg, 1, 1, 1, 1, None, 0, 0, batch,
                                                  65536, PLACEMENT, False, None, False, None,
                                                  None, 2, "bf16")
                    rows.append((name, c, b, round(sum(float(r[1]) for r in out) / 1e6, 3)))
        finally:
            os.chdir(cwd)
        base = {c: next(r[3] for r in rows if r[0] == name and r[1] == c and r[2] == 1)
                for c in CONTEXTS}
        print(name, "step ms at b=1:", base, "b=16 / b=1:",
              {c: round(next(r[3] for r in rows if r[0] == name and r[1] == c and r[2] == 16)
                        / base[c], 2) for c in CONTEXTS})
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "context", "batch", "step_ms"])
        w.writerows(rows)
    print("wrote", CSV)


def plot(_args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(REPO / "scripts"))
    from paper_style import apply, save, top_legend
    apply()
    data: dict = {}
    with CSV.open() as f:
        for r in csv.DictReader(f):
            data.setdefault((r["model"], int(r["context"])), []).append(
                (int(r["batch"]), float(r["step_ms"])))
    models = [m for m in MODELS if any(k[0] == m for k in data)]
    # one hue, light to dark with model size: the models are ordered, and the policy colors
    # of the other figures stay reserved for policies
    ramp = ["#b9a3ec", "#8a68dc", "#5b37c0", "#2f1680"]
    marks = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, len(CONTEXTS), figsize=(3.25, 1.55), sharey=True)
    handles = []
    for ax, c in zip(np.atleast_1d(axes), CONTEXTS):
        for i, m in enumerate(models):
            pts = sorted(data.get((m, c), []))
            if not pts:
                continue
            b = np.array([p[0] for p in pts]); t = np.array([p[1] for p in pts])
            rel = t / t[b == 1][0]
            h, = ax.plot(b, rel, color=ramp[i], marker=marks[i], markerfacecolor=ramp[i],
                         markeredgecolor="white", lw=1.3, ms=3.2, markeredgewidth=0.5,
                         label=f"{m} ({t[b == 1][0]:.0f} ms)" if c == CONTEXTS[0] else None)
            if c == CONTEXTS[0]:
                handles.append(h)
            tb = TYPICAL_BATCH.get(m)
            if tb:   # the batch this model typically runs at (open ring)
                ax.plot([tb], [np.interp(tb, b, rel)], marker="o", ms=6, mfc="none",
                        mec=ramp[i], mew=0.9, ls="none", zorder=5)
        ax.set_title(f"{c // 1024}k-token context per request", pad=3)
        ax.set_xlabel("running requests (batch)")
        ax.set_xlim(0, 33); ax.set_xticks([1, 8, 16, 24, 32])
    np.atleast_1d(axes)[0].set_ylabel("step time / step time at batch 1")
    top_legend(fig, handles, [h.get_label() for h in handles], ncol=2, y=1.25)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, FIG)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["compute", "plot"])
    a = p.parse_args()
    {"compute": compute, "plot": plot}[a.mode](a)


if __name__ == "__main__":
    main()
