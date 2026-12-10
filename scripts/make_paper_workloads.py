#!/usr/bin/env python3
"""Workloads of the paper regimes: ShareGPT chat + SWE-bench agents over a 600 s window.

A regime = arrival window x chat share, at its own LMETRIC 90 % knee from the regime
grid (scripts/regime_grid.py, jobs 10665 / 10666: 4000-request chat pool, bisected
knees). Loads are relative to that knee (x1 = LMETRIC at ~90 % SLO), so

  <regime>-L<rel>-s<seed>.jsonl  = make_mixed_workload.py with --load knee*rel and
                                    the regime grid's rates (chat share * 8 req/s chat,
                                    (1 - share) * 8 / 15 agent sessions/s at load 1)

Content split: seeds < --first-test-seed (default 3) use the train conversations and
sessions only, the other seeds the held-out test ones (make_mixed_workload.py --split).
The search trains on seeds 0-2; seeds 3-4 (test content and test arrival times) are
held out, in the simulator and on the GPUs. --val-seeds (seed 5 in submit_paper.sh) are
the GPU validation set that picks SymRoute among the search's top 3: new arrival times,
but train content, so the test conversations stay unseen until the final evaluation.

Used by deploy/sim/run_sim_sr.sh (WL_SET=paper) and deploy/real/run_real_eval.sh
(WL_SET=paper): same script, pools and SLO model -> byte-identical files.

  python scripts/make_paper_workloads.py --chat ~/sr_sim/src/sharegpt-llama-3.1-8b-4000.jsonl \\
      --agent ~/sr_sim/src/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl \\
      --iso-model configs/slo/A40_llama3.1-8b_iso.json --out-dir workloads/slo \\
      --regimes w600c25 w600c75 --rel 1 1.25 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_RATE = 8.0            # total req/s at load 1 (regime_grid.py --base-rate, family mix)
CALLS_PER_SESSION = 15.0   # regime_grid.py --calls-per-session
CHAT_TIER = "1:3:1.75:250:0"
# LMETRIC 90 % knee (x BASE_RATE) on seed 3, from outputs/cluster/10666/regime/knees.json
REGIMES = {
    "w600c25": {"window": 600, "share": 0.25, "knee": 0.484},   # 3.87 req/s
    "w600c50": {"window": 600, "share": 0.50, "knee": 0.434},   # 3.47 req/s
    "w600c60": {"window": 600, "share": 0.60, "knee": 0.411},   # 3.29 req/s
    # paper: trains on 25 % + 75 %, 50 % is the held-out share. 75 % knee: job 10669
    # (10666 resumed with share 0.75, bisected); actual chat share of the requests 77 %.
    "w600c75": {"window": 600, "share": 0.75, "knee": 0.381},   # 3.05 req/s
}


def fmt(x: float) -> str:
    return f"{float(f'{x:.4g}'):g}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chat", type=Path, required=True, help="ShareGPT pool with conv_id (make_sharegpt_pool.py)")
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--iso-model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--regimes", nargs="+", default=["w600c25", "w600c75"], choices=sorted(REGIMES))
    p.add_argument("--rel", nargs="+", type=float, default=[1.0, 1.25], help="loads relative to the knee")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--first-test-seed", type=int, default=3)
    p.add_argument("--val-seeds", nargs="*", type=int, default=[],
                   help="validation seeds: train content even if >= --first-test-seed")
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--force", action="store_true", help="rewrite existing files")
    p.add_argument("--knees-json", type=Path, default=None,
                   help="JSON {regime: knee x BASE_RATE} overriding REGIMES (another model's knees, "
                        "deploy/real/run_model.sh)")
    a = p.parse_args()
    if a.knees_json:
        import json
        for name, knee in json.loads(a.knees_json.read_text()).items():
            if name in REGIMES:
                REGIMES[name] = {**REGIMES[name], "knee": float(knee)}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    unknown = [n for n in a.regimes if REGIMES[n]["knee"] is None]
    if unknown:
        sys.exit(f"no LMETRIC knee for {unknown} yet: measure it first (see REGIMES)")
    for name in a.regimes:
        rg = REGIMES[name]
        for rel in a.rel:
            for seed in a.seeds:
                out = a.out_dir / f"{name}-L{rel:g}-s{seed}.jsonl"
                if out.exists() and out.stat().st_size > 0 and not a.force:
                    continue      # deterministic; never rewrite under a running job
                split = "train" if seed < a.first_test_seed or seed in a.val_seeds else "test"
                cmd = [sys.executable, str(HERE / "make_mixed_workload.py"),
                       "--chat", str(a.chat), "--agent", str(a.agent), "--iso-model", str(a.iso_model),
                       "--duration", str(rg["window"]),
                       "--chat-rps", f"{rg['share'] * BASE_RATE:.6g}",
                       "--agent-sps", f"{(1 - rg['share']) * BASE_RATE / CALLS_PER_SESSION:.6g}",
                       "--load", fmt(rg["knee"] * rel), "--seed", str(seed),
                       "--chat-tier", CHAT_TIER, "--split", split, "--test-frac", str(a.test_frac),
                       "--output", str(out)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    out.unlink(missing_ok=True)
                    sys.exit(f"{out.name}: {r.stderr.strip() or r.stdout.strip()}")
                print(f"{out.name} ({split}): {r.stdout.splitlines()[0].split(': ', 1)[-1]}", flush=True)


if __name__ == "__main__":
    main()
