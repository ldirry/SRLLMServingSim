#!/usr/bin/env python3
"""Appendix figure + table: token-length distributions of the paper workloads.

In the style of DistServe's Fig. 7: per application, the distribution of input and output
tokens per request, plus the uncached (new) input tokens per request, which is what the
routing feature P counts. Prints the LaTeX rows of the workload table (pool sizes after the
train / test split, token statistics, and how often a pool item repeats in a 600 s window).

  python scripts/plot_workload_dists.py \\
      --chat ~/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl \\
      --agent workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl \\
      --out icml2027/figures/fig_workload_dists

The chat-side "uncached" count uses the same rule as make_mixed_workload.py (longest
prefix shared with one of the previous 50 pool requests), the agent side the previous
call of the session (the first call: the prefix all sessions share).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_mixed_workload import _lcp, in_test  # noqa: E402
from make_paper_workloads import BASE_RATE, CALLS_PER_SESSION, REGIMES  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Neutral inks only: blue / orange / aqua stay reserved for the routing policies.
C_IN, C_NEW, C_OUT = "#4d4d4d", "#9c9c9c", "#191919"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def chat_stats(pool, window=50):
    ins, outs, new = [], [], []
    for idx, src in enumerate(pool):
        cached = 0
        for j in range(max(0, idx - window), idx):
            prev = pool[j]
            cached = max(cached, _lcp(src["input_tok_ids"],
                                      prev["input_tok_ids"] + prev.get("output_tok_ids", [])))
        ins.append(src["input_toks"])
        outs.append(src["output_toks"])
        new.append(max(1, src["input_toks"] - cached))
    return ins, outs, new


def agent_stats(pool):
    firsts = [s["sub_requests"][0]["input_tok_ids"] for s in pool]
    common = min(_lcp(firsts[0], f) for f in firsts[1:]) if len(firsts) > 1 else 0
    ins, outs, new, tools, calls = [], [], [], [], []
    for s in pool:
        prev = None
        calls.append(len(s["sub_requests"]))
        for sub in s["sub_requests"]:
            cached = _lcp(sub["input_tok_ids"], prev) if prev is not None else common
            ins.append(sub["input_toks"])
            outs.append(sub["output_toks"])
            new.append(max(1, sub["input_toks"] - cached))
            tools.append(sub.get("tool_duration_ns", 0) / 1e9)
            prev = sub["input_tok_ids"] + sub.get("output_tok_ids", [])
    return ins, outs, new, tools, calls, common


def pct(xs, q):
    return float(np.percentile(xs, q))


def panel(ax, series, title, bins):
    for vals, label, color, lw, ls in series:
        w = np.full(len(vals), 1.0 / len(vals))
        ax.hist(vals, bins=bins, weights=w, histtype="step", color=color, lw=lw, ls=ls,
                label=f"{label} (avg={statistics.mean(vals):.0f})")
    ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("# tokens")
    ax.set_title(title)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7, handlelength=1.6)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--out", default="icml2027/figures/fig_workload_dists")
    p.add_argument("--test-frac", type=float, default=0.3)
    a = p.parse_args()

    chat = [json.loads(l) for l in a.chat.open(encoding="utf-8") if l.strip()]
    agent = [json.loads(l) for l in a.agent.open(encoding="utf-8") if l.strip()]
    c_in, c_out, c_new = chat_stats(chat)
    a_in, a_out, a_new, a_tool, a_calls, common = agent_stats(agent)

    style()
    bins = np.logspace(1, np.log10(max(max(c_in), max(a_in)) * 1.05), 40)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.9), sharey=True)
    panel(axes[0], [(c_in, "Input", C_IN, 1.2, "-"), (c_new, "Uncached input", C_NEW, 1.2, "--"),
                    (c_out, "Output", C_OUT, 1.6, ":")],
          f"(a) Chat: ShareGPT, {len(c_in):,} requests", bins)
    panel(axes[1], [(a_in, "Input", C_IN, 1.2, "-"), (a_new, "Uncached input", C_NEW, 1.2, "--"),
                    (a_out, "Output", C_OUT, 1.6, ":")],
          f"(b) Agents: SWE-bench, {len(agent)} sessions / {len(a_in)} calls", bins)
    axes[0].set_ylabel("Fraction of requests")
    top = max(ax.get_ylim()[1] for ax in axes)
    axes[0].set_ylim(0, top * 1.6)       # headroom: the legends sit above the histograms
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {a.out}.pdf/.png")

    # ---- table rows -------------------------------------------------------------------
    def row(name, ins, new, outs):
        return (f"{name} & {statistics.mean(ins):.0f} / {pct(ins, 50):.0f} / {pct(ins, 99):.0f} & "
                f"{statistics.mean(new):.0f} & "
                f"{statistics.mean(outs):.0f} / {pct(outs, 50):.0f} / {pct(outs, 99):.0f} \\\\")
    print("\n% app & input mean/p50/p99 & uncached mean & output mean/p50/p99")
    print(row("Chat (ShareGPT)", c_in, c_new, c_out))
    print(row("Agent call (SWE-bench)", a_in, a_new, a_out))
    print(f"% agents: {statistics.mean(a_calls):.1f} calls/session (min {min(a_calls)}, max {max(a_calls)}), "
          f"tool time mean {statistics.mean(a_tool):.1f} s / p50 {pct(a_tool, 50):.1f} s, "
          f"shared system prompt {common} tok")

    has_conv = all("conv_id" in r for r in chat)
    c_split = {s: sum(1 for r in chat if in_test("chat", r["conv_id"], a.test_frac) == (s == "test"))
               for s in ("train", "test")} if has_conv else {"train": None, "test": None}
    a_split = {s: sum(1 for r in agent if in_test("agent", r["session_id"], a.test_frac) == (s == "test"))
               for s in ("train", "test")}
    print(f"\n% pool after the split: chat train {c_split['train']} / test {c_split['test']} requests"
          + ("" if has_conv else " (no conv_id: not the paper pool)")
          + f"; agents train {a_split['train']} / test {a_split['test']} sessions")
    print("% share & load & chat requests (x pool, test) & agent sessions (x pool, test)")
    for name in ("w600c25", "w600c50", "w600c75"):
        rg = REGIMES[name]
        for rel in (0.75, 1.0, 1.25, 1.5):
            n_chat = rg["share"] * BASE_RATE * rg["knee"] * rel * rg["window"]
            n_sess = (1 - rg["share"]) * BASE_RATE / CALLS_PER_SESSION * rg["knee"] * rel * rg["window"]
            fc = f"{n_chat / c_split['test']:.1f}" if c_split["test"] else "?"
            print(f"{rg['share']:.0%} & x{rel:g} & {n_chat:.0f} ({fc}) & {n_sess:.0f} "
                  f"({n_sess / a_split['test']:.1f}) \\\\".replace("%", "\\%"))


if __name__ == "__main__":
    main()
