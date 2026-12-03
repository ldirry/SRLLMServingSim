# Real-deployment check (SLURM, 4x A40)

Replays the simulator's 2-tier workload (ShareGPT chat = tier 1, SWE-bench
agents = tier 2; SLOs as in `results/slo_routing_results.md`, setting v2) on real
GPUs: one yaullm (patched vLLM) engine per A40, blitz-router in front. The
policies run one after another, each on a freshly started cluster:

| label | blitz-router feature | score (lower wins) |
|---|---|---|
| `load` | `join-shortest-weight-q` | 4·waiting + bs (the simulator's LOAD) |
| `lmetric` | `lmetric-q` | P · BS |
| `polyserve` | `polyserve-q` (added by our patch) | PolyServe, as re-implemented by LMETRIC (see below) |
| `srtier` | `sr-tier-q` (added by our patch) | P · (BS + 8·N_looser + N_stricter) |
| `srnew` | `sr-expr-q` (added by our patch) | any SR expression, from `SR_EXPR` / `SR_EXPR_FILE` |
| `srnocal` | `sr-expr-q` (same binary) | a second SR expression, from `SRNOCAL_EXPR` / `SRNOCAL_EXPR_FILE` (calibration ablation) |

`srnew` runs only when listed in `POLICIES`. The router parses the expression
at start-up, using the grammar of the simulator's CUSTOM policy, so the winner
of a simulator SR run (`deploy/sim/run_sim_sr.sh`, file `sr/winner.txt`) is
deployed without rebuilding.

P = queued and incoming uncached prefill tokens; BS = in-flight requests + 1.
N_looser and N_stricter count in-flight requests with a looser or stricter SLO
tier than the incoming request.

## Files

- `blitz-router-sr-tier.patch`: applies to blitz-router `99dab24` (branch
  `osdi26-ae-workflow`). Requests accept an optional `slo_tier` JSON field.
  Each replica keeps per-tier in-flight counts, updated wherever the router
  changes `bs`. The patch adds the `sr-tier-q` policy; its coefficients can be
  overridden with the env vars `SR_TIER_C_LOOSER`, `SR_TIER_C_STRICTER` and
  `SR_TIER_C_SAME`. Compile-checked (rust 1.88) for all three features.
- `replay_client.py`: async replay of the simulator's workload JSONL. Agent
  sessions run closed-loop, and `slo_tier` is sent with every request. The CSV
  uses the simulator's columns, so `scripts/eval_goodput.py` scores it unchanged.
- `make_report.py`: Markdown report with SLO attainment (overall and per tier),
  TTFT/TPOT (mean/p50/p99), goodput and throughput.
- `run_real_eval.sh`: SLURM job script with `setup`, `run` and `report` modes.

## Usage

```bash
# login node (internet, python3 3.9-3.12, git, curl); takes a while (vLLM wheel, Rust build, 16 GB model)
cd ~/SRLLMServingSim && git fetch origin && git checkout claude && git pull
export HF_TOKEN=...            # read access to meta-llama/Llama-3.1-8B (gated)
# or, without Meta's approval, an ungated mirror of the same weights:
#   export MODEL_ID=unsloth/Meta-Llama-3.1-8B   (keep it exported for sbatch too)
bash deploy/real/run_real_eval.sh setup

# GPU job (default: loads x0.5 x0.75 x1 x1.25, held-out seeds 3 and 4; ~3.5 h)
sbatch deploy/real/run_real_eval.sh
# other loads, seeds or policies (must match a setup run with the same LOADS/SEEDS):
LOADS="1 1.25" SEEDS="3" bash deploy/real/run_real_eval.sh setup
LOADS="1 1.25" SEEDS="3" sbatch deploy/real/run_real_eval.sh

# report only
bash deploy/real/run_real_eval.sh report ~/sr_real/runs/<run>

# a new SR expression next to an earlier run's LOAD/LMETRIC/srtier
# (only srnew uses GPU time, ~1 h; the other CSVs and the real-SLO fit are copied)
POLICIES=srnew SR_EXPR_FILE=~/SRLLMServingSim/outputs/cluster/<simjob>/sr/winner.txt \
BASE_RUN=~/sr_real/runs/<run> sbatch deploy/real/run_real_eval.sh
```

`BASE_RUN` may list several run directories; for each policy the first one
that has its CSVs is used. To put runs of several jobs into one report:

```bash
bash deploy/real/run_real_eval.sh merge ~/sr_real/runs/<new-dir> <run1> <run2> ...
```

`setup` builds the five router binaries (all SR labels share `router-srnew`).

## PolyServe baseline

PolyServe (Zhu et al., arXiv 2507.17769) is not open source. LMETRIC (OSDI '26,
§6.2 and App. A.2) re-implemented it in blitz-router: predict each replica's
TTFT and TPOT for the request; among replicas that meet the request's SLOs, pick
the most loaded one (highest predicted TPOT); if none does, pick the lowest
predicted TPOT. `polyserve-q` does the same, with the request's own SLOs (the
client sends `ttft_slo_ms` / `tpot_slo_ms`, as in the workload) and a linear
latency model of the router's per-replica state instead of the Vidur-grid
predictor, which would need per-operator profiles of the model:

    TTFT = a + b·(queued + new prefill tokens) + c·in-flight requests
    TPOT = d + e·(in-flight requests + 1) + f·in-flight tokens / 1000

When `POLICIES` contains `polyserve`, the job first profiles the model on GPU 0
(`profile_polyserve.py`, ~10 min: TPOT over batch size × context, TTFT over
prompt size × queued prompts × background decoders; fit and R² in
`<run>/polyserve/`). It then tunes the SLO scale used in the feasibility test,
as LMETRIC tuned PolyServe's SLO bound: `POLYSERVE_SLO_SCALES` (default
0.6 0.8 1.0) on the training workloads `POLYSERVE_TUNE_WLS` (seed 0), about
40 min. Then it runs the test grid. To reuse a fit or a scale, set
`POLYSERVE_MODEL_ENV=<run>/polyserve/polyserve_model.env` and/or
`POLYSERVE_SLO_SCALE`. Re-run it after pulling a patch
update; this is safe while a job is running.

Everything goes to `$WORK` (default `~/sr_real`): source clones, venv, router
binaries, model, workloads and `runs/<timestamp>-<jobid>/`. Each run directory
holds one CSV per policy and workload, all logs, and `report.md`. The report is
also printed to `sr_real_<jobid>.out`.

With `CALIBRATE=1` (the default), the job first runs the isolated-latency probe
on the real GPUs (`scripts/isolated_latency.py`). It then adds a second report
table scored against SLOs derived from that fit, so the comparison does not
depend on how well the simulator's latency model matches the hardware.

Rough time (job 10615): per policy and workload, about 1 min for engine start-up
(4.5 min the first time) plus 5–6 min of replay, about 7 min in total. The default
grid (calibration plus 8 workloads × 3 policies) needs about 3.5 h of job time.

The report has one row per workload and policy, a mean over workloads, and a
by-load table with the DistServe-style goodput: the highest load with ≥ 90%
(and ≥ 95%) attainment, linearly interpolated between tested loads. If a run
fails part-way, the report still covers the runs that finished.

## Router fix included in the patch

Without the patch, blitz-router 99dab24 inserts only the blocks an engine newly
committed into its root-anchored radix tree. Blocks after a prefix-cache hit, and
later chunks of a chunked prefill, then become detached paths that lookups never
reach, so prefix-aware policies (LMETRIC, srtier) see almost no cache hits for
multi-turn agents. The patch inserts the full chain instead
(`BlockHashState::get_chain_onto`). Check a run with
`python3 deploy/real/analyze_router_log.py <run-dir>`: `pred% tok` should be
close to `hit% tok`.

## Known differences from the simulator

- Prompts are synthetic: each token id maps to a word that the tokenizer encodes
  as one token, so lengths and shared prefixes are preserved.
- An agent turn re-uses its predecessor's input KV, but not its output KV: the
  model's real output differs from the recorded output ids.
- TTFT and TPOT are measured at the client, so they include HTTP and router
  overhead. TPOT = (end − first token) / (output tokens − 1); the router forces
  the exact output length.
