# SLO-aware symbolic routing — experiment log

Running record of routing expressions tried, and what they did to TTFT, TPOT,
goodput and SLO attainment versus LMETRIC (`P*BS`).

## Setup (fixed before any policy comparison)

- Cluster: `configs/cluster/A40_4_instances.json` (4x A40, Llama-3.1-8B, TP1), prefix caching on.
- Workload: `scripts/make_mixed_workload.py` — two applications on one cluster,
  SLO tier follows from the application:

  | App | Source | Tier | TTFT SLO | TPOT SLO |
  |---|---|---|---|---|
  | chat (human reads stream) | ShareGPT (`sharegpt-llama-3.1-8b-300-sps10`) | 1 (strict) | max(250 ms, 3x iso) | 1.5x iso (~42 ms) |
  | agent (program consumes turn) | SWE-bench sessions (`swe-bench-qwen3-30b-a3b-50-sps0.2`) | 2 (loose) | max(500 ms, 6x iso) | 4x iso (~117 ms) |

  iso = isolated latency (request alone on an idle A40, ideal prefix reuse), fitted from
  a simulated probe trace: `configs/slo/A40_llama3.1-8b_iso.json`
  (TTFT mean rel. err 5%, max 18%; TPOT max 0.7%).
- Load: `--load L` scales chat 2 req/s and agents 0.4 sessions/s together; 120 s arrival window.
  Cloned pool items get remapped token ids (no fake prefix hits); only the real 35-token
  agent system prompt stays shared.
- Metric: request meets SLO iff TTFT <= ttft_slo AND TPOT <= tpot_slo
  (`scripts/eval_goodput.py`). Goodput = SLO-meeting requests / makespan.

## Why the original SWE-bench trace alone was not enough

50 closed-loop sessions => at most 50 requests in flight. From 0.25x to 4x arrival
rate LMETRIC latency rose only ~35% (TPOT 31.7 -> 44.1 ms): the cluster never
saturates, so routing cannot matter. (outputs/slo/calib)

## Load sweep, LMETRIC only (seed 0)

| Load | SLO% | chat T1% | agent T2% | TTFT mean/p99 ms | TPOT mean/p99 ms |
|---|---|---|---|---|---|
| x1 | 78.6 | 25.7 | 99.8 | 169 / 598 | 46.5 / 60.2 |
| x2 | 71.0 | 1.7 | 98.8 | 243 / 762 | 69.3 / 106.3 |
| x4 | 17.9 | 0.0 | 23.7 | 8637 / 43715 | 196 / 388 |
| x6 | 5.1 | 0.0 | 6.8 | 35742 / 103645 | 244 / 427 |
| x8 | 1.7 | 0.0 | 2.2 | 64720 / 173512 | 252 / 429 |

Saturation between x2 and x4. LMETRIC fails chat on **TPOT** even at x1: agent prefill
chunks share iterations with chat decodes on every instance.

## Expressions tried (seed 0, single run each — not yet significant)

| Label | ROUTING_EXPR (lower score wins) |
|---|---|
| mixsym | `mul(P, add(BS, mul(4, add(N_stricter, N_looser))))` |
| protect | `mul(P, add(BS, mul(4, N_stricter)))` |
| avoid | `mul(P, add(BS, mul(4, N_looser)))` |

| Load | Policy | SLO% | Δ vs LMETRIC | chat T1% | agent T2% | Goodput /s | TTFT mean/p99 ms | TPOT mean/p99 ms |
|---|---|---|---|---|---|---|---|---|
| x1 | LMETRIC | 78.55 | — | 25.7 | 99.8 | 2.433 | 169 / 598 | 46.5 / 60.2 |
| x1 | mixsym | **98.36** | **+19.8** | 99.2 | 98.0 | 2.513 | 214 / 1137 | 55.3 / 106.0 |
| x1 | protect | 97.42 | +18.9 | 97.1 | 97.5 | 2.498 | 215 / 1008 | 56.0 / 105.3 |
| x1 | avoid | 96.83 | +18.3 | 89.8 | 99.7 | 2.773 | 184 / 688 | 49.1 / 75.6 |
| x2 | LMETRIC | **70.97** | — | 1.7 | 98.8 | 3.153 | 243 / 762 | 69.3 / 106.3 |
| x2 | LOAD | 45.27 | -25.7 | 2.5 | 62.5 | 1.796 | 498 / 2730 | 88.1 / 155.3 |
| x2 | mixsym | 60.14 | -10.8 | 5.6 | 82.1 | 2.364 | 315 / 2911 | 74.1 / 301.3 |
| x2 | protect | 60.32 | -10.7 | 4.8 | 82.7 | 2.414 | 304 / 2734 | 74.8 / 268.8 |
| x2 | avoid | 65.91 | -5.1 | 3.7 | 90.9 | 2.852 | 258 / 1038 | 71.1 / 134.1 |

(x1 LOAD run lost to a Docker engine hiccup; to be rerun.)

**Reading.** Tier segregation recovers the chat tier at x1 (+~19 pp overall), at the
cost of higher TTFT/TPOT for agents, which have slack. At x2 the fixed penalty (4)
over-concentrates agents and loses to LMETRIC. The best penalty depends on load —
motivation for a symbolic search over load-adaptive expressions.

## Multi-seed sweep (3 seeds x 5 loads x 5 policies, 75 runs, 0 failed)

Mean ± std over seeds 0-2; Δ = paired per-seed difference vs LMETRIC.
Raw tables: `outputs/slo/knee/summary.txt` / `summary.json`.

| Load | Policy | SLO% | Δ pp | chat T1% | agent T2% | Goodput /s | TTFT mean ms | TPOT mean ms |
|---|---|---|---|---|---|---|---|---|
| x1 | LMETRIC | 81.0 ± 2.5 | — | 25.3 | 99.6 | 2.559 | 173 | 47.4 |
| x1 | LOAD | 67.4 ± 2.2 | -13.6 ± 1.0 | 16.1 | 84.5 | 1.978 | 325 | 53.4 |
| x1 | **mixsym** | **95.0 ± 3.2** | **+13.9 ± 5.6** | 99.7 | 93.5 | 2.554 | 221 | 57.5 |
| x1 | protect | 94.5 ± 3.6 | +13.4 ± 6.0 | 98.0 | 93.4 | 2.516 | 220 | 58.4 |
| x1 | avoid | 94.2 ± 4.2 | +13.2 ± 6.5 | 76.4 ± 20.1 | 99.7 | 2.764 | 186 | 49.4 |
| x1.25 | LMETRIC | 77.5 ± 3.6 | — | 13.6 | 99.2 | 2.834 | 194 | 53.1 |
| x1.25 | LOAD | 61.9 ± 1.1 | -15.6 ± 2.5 | 7.4 | 80.3 | 2.060 | 368 | 61.9 |
| x1.25 | **mixsym** | **87.1 ± 5.4** | **+9.6 ± 8.9** | 93.1 | 85.2 | 2.763 | 242 | 65.0 |
| x1.25 | protect | 83.9 ± 4.6 | +6.4 ± 8.1 | 74.0 | 87.5 | 2.712 | 234 | 64.0 |
| x1.25 | avoid | 84.5 ± 2.3 | +7.0 ± 4.7 | 42.3 | 98.6 | 2.983 | 208 | 55.2 |
| x1.5 | LMETRIC | 76.1 ± 2.7 | — | 8.6 | 99.2 | 3.223 | 215 | 59.5 |
| x1.5 | LOAD | 54.8 ± 2.7 | -21.3 ± 5.2 | 3.4 | 72.5 | 1.996 | 440 | 72.9 |
| x1.5 | mixsym | 72.5 ± 5.0 | -3.5 ± 6.2 | 49.0 | 80.5 | 2.533 | 273 | 70.4 |
| x1.5 | protect | 69.4 ± 0.4 | -6.6 ± 3.1 | 35.8 | 80.9 | 2.476 | 271 | 69.9 |
| x1.5 | avoid | 77.4 ± 3.4 | +1.3 ± 2.0 | 17.5 | 97.9 | 3.033 | 228 | 62.4 |
| x1.75 | LMETRIC | 73.4 ± 2.0 | — | 3.4 | 98.4 | 3.276 | 235 | 66.2 |
| x1.75 | LOAD | 48.5 ± 5.9 | -24.9 ± 7.9 | 1.9 | 65.4 | 1.886 | 483 | 83.4 |
| x1.75 | mixsym | 63.7 ± 1.8 | -9.7 ± 0.5 | 18.0 | 80.0 | 2.449 | 303 | 73.8 |
| x1.75 | protect | 63.6 ± 0.4 | -9.8 ± 1.6 | 15.4 | 80.9 | 2.415 | 307 | 73.4 |
| x1.75 | avoid | 70.8 ± 2.5 | -2.6 ± 3.4 | 5.8 | 94.2 | 2.938 | 245 | 67.7 |
| x2 | LMETRIC | 70.7 ± 0.2 | — | 1.9 | 95.6 | 3.247 | 257 | 74.0 |
| x2 | LOAD | 39.1 ± 5.8 | -31.6 ± 5.6 | 1.5 | 52.8 | 1.570 | 552 | 97.3 |
| x2 | mixsym | 60.5 ± 0.4 | -10.2 ± 0.6 | 6.9 | 79.9 | 2.579 | 342 | 79.4 |
| x2 | protect | 61.5 ± 1.1 | -9.2 ± 1.3 | 6.6 | 81.3 | 2.551 | 343 | 79.5 |
| x2 | avoid | 65.1 ± 2.0 | -5.6 ± 2.0 | 3.2 | 87.5 | 2.946 | 273 | 75.5 |

**Findings.**
- Tier segregation beats LMETRIC robustly at moderate load (+13.9 ± 5.6 pp at x1,
  +9.6 ± 8.9 at x1.25); the chat tier goes from ~25% to ~100% at x1.
- Crossover near x1.5; at x1.75-x2 every fixed-penalty expression loses (best: avoid,
  -2.6 / -5.6 pp). The right penalty is load-dependent -> target for SR.
- Goodput as SLO-met/makespan does not reflect the attainment gain (2.554 vs 2.559/s at
  x1): segregation stretches closed-loop agent sessions, which extends the makespan.
  Use the DistServe definition instead (max load with >= 90% attainment): LMETRIC
  never reaches 90% on the tested grid (81% at x1); mixsym does at x1 (95%).
  Loads < 1 are needed to locate LMETRIC's 90% point.

## SR search, run 1 (`scripts/sr_search.py`, outputs/slo/sr/run1)

Genetic programming over P, BS, N_stricter, N_same, N_looser; 40 min search, 6 parallel sims.
- Seeds: LMETRIC/mixsym/protect/avoid (imported, no re-sim) + 13 hand-written variants.
- Semantic dedup on 600 synthetic routing situations (same argmin everywhere = same policy).
- ASHA, eta=3: rung 0 = x1.5 s0; rung 1 += x1, x2 s0; rung 2 += x1, x1.5, x2 s1.
  Fitness = mean SLO% over the rung's workloads.
- Result: 56 sims, 26 candidates, 10 reached rung 2, 0 failed.

Training leaderboard (rung 2, 6 workloads; LMETRIC = 75.7%):

| Expression | Origin | fit % | Δ pp |
|---|---|---|---|
| `mul(P, add(BS, mul(8, N_looser)))` | human seed | 78.3 | +2.6 |
| `mul(mul(P, BS), add(1, N_looser))` | human seed | 78.0 | +2.3 |
| `mul(P, add(BS, mul(add(BS, mul(4, N_looser)), N_looser)))` | GP crossover | 78.0 | +2.3 |
| `mul(P, add(BS, mul(4, N_looser)))` (avoid) | imported | 77.7 | +2.0 |
| `add(mul(P, BS), mul(2000, N_looser))` | human seed | 77.0 | +1.2 |

### Held-out (seeds 3, 4; never seen by the search), SLO% by load, mean of 2 seeds

| Policy | x1 | Δ | x1.5 | Δ | x2 | Δ | mean | chat T1% | agent T2% | TTFT ms | TPOT ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LMETRIC | 80.7 | — | 76.8 | — | 70.4 | — | 75.9 | 13.3 | 96.9 | 217 | 61.5 |
| mixsym | **96.0** | **+15.3** | 73.2 | -3.6 | 59.4 | -11.1 | 76.2 | 49.1 | 84.8 | 276 | 69.8 |
| avoid | 93.1 | +12.4 | 78.3 | +1.6 | 60.1 | -10.4 | 77.1 | 32.1 | 91.9 | 233 | 63.6 |
| sr#5 `P*(BS+8*N_looser)` | 92.2 | +11.5 | 78.6 | +1.9 | 61.5 | -8.9 | 77.4 | 30.8 | 92.8 | 231 | 63.4 |
| sr#8 `P*BS*(1+N_looser)` | 89.2 | +8.5 | 78.7 | +1.9 | 61.4 | -9.1 | 76.4 | 28.1 | 92.4 | 234 | 63.2 |
| sr#20 (GP) | 92.3 | +11.6 | 78.4 | +1.6 | 60.7 | -9.7 | 77.1 | 31.3 | 92.2 | 240 | 63.4 |

(Full per-seed table: outputs/slo/sr/run1/final.txt, holdout.json.)

**Findings.**
- The gain at x1 holds on unseen seeds: +11.5 to +15.3 pp over LMETRIC, with chat T1 at
  66-100% vs 27-30%.
- Averaged over x1-x2, no expression beats LMETRIC by more than +1.5 pp. Every tier penalty
  loses 9-11 pp at x2.
- At x2 the chat tier is infeasible for every policy, including full segregation (mixsym):
  chat T1 is 1-5%. A penalty there only costs agents (T2 92% -> 80%) and buys nothing. The
  optimal policy at x2 is plain LMETRIC.
- The search did not beat the hand-written family. The budget was small (26 candidates).
  Rung 0 (x1.5) also barely separates candidates (69.9-75.4%), so early selection was
  close to random.
- Same caveat as before on goodput as SLO-met/makespan: LMETRIC is highest because
  segregation stretches the agent sessions.

## Setting v2: chat TPOT SLO 1.75x iso (~50 ms), operating window x0.5-x1.5

At 1.5x iso the chat tier becomes infeasible for any routing above about x1.5. A k sweep,
done offline by rescoring existing runs (tier-1 TPOT SLO = k * iso_tpot), moves the
contention window with k:
- k = 1.75: avoid +11.8 / +12.6 pp at x1 / x1.25.
- k = 2.0: LMETRIC already reaches 97% at x1.
- k = 2.5: the gap moves to x1.5-x2.

Chosen: k = 1.75. That puts chat TPOT at ~50 ms, a common interactive target (~20 tok/s).
The full k sweep should go in the paper as a sensitivity ablation.

Workloads regenerated in place: same seeds, arrivals and tokens; only the SLO fields
changed (verified). The router does not read tpot_slo_ms for these policies, so earlier
CSVs stay valid. The old files are in workloads/slo/k1.5/.

LMETRIC baseline, v2 SLOs: x0.5 ~100%, x0.75 ~97-100%, x1 ~88%, x1.25 ~83%, x1.5 ~79%.
At x0.5 every policy is at ~100%; the policies separate at x1 and above.

## SR search, run 2 (outputs/slo/sr/run2)

Fitness = mean SLO% over x1, x1.25, x1.5 (the knee that decides goodput).
ASHA rungs: x1.25 s0 | + x1, x1.5 s0 | + seed 1. 45 min, 6 parallel.
Result: 68 sims, 33 candidates, 0 failed. Training LMETRIC = 82.5%.
Best: `P*(BS + 4*N_looser + N_stricter)` at 93.5% (+11.0).

Held-out (seeds 3, 4), SLO% by load, mean of 2 seeds [chat T1%]:

| Policy | x0.75 | x1 | x1.25 | x1.5 | Δ x1-x1.5 | max load @90% | TTFT ms | TPOT ms | p99 TPOT |
|---|---|---|---|---|---|---|---|---|---|
| LMETRIC `P*BS` | 99.7 [99] | 89.2 [60] | 82.9 [37] | 80.6 [26] | — | x0.98 | 181 | 49.3 | 66.6 |
| mixsym | 98.7 | 96.0 | 88.8 | 86.5 | +6.2 | x1.21 | 224 | 58.4 | 146.6 |
| avoid `P*(BS+4*N_looser)` | 99.4 | 99.4 [99] | 97.9 [97] | 88.7 [61] | +11.1 | x1.46 | 194 | 51.6 | 81.4 |
| sr#4 `P*(BS+2*N_looser)` | 99.5 | 99.6 | 97.9 | 88.7 | +11.2 | x1.47 | 194 | 51.7 | 83.6 |
| sr#7 `P*(BS+4*N_looser+N_stricter)` | 99.1 | 99.3 | 98.5 | 86.2 | +10.4 | x1.42 | 207 | 54.8 | 104.9 |
| **sr#20 (GP) `P*(BS+8*N_looser+N_stricter)`** | 99.1 | 98.9 [99] | **98.9** [99] | **89.5** [72] | **+11.5** | **x1.49** | 205 | 54.5 | 100.1 |

"max load @90%" = DistServe-style goodput (linear interpolation between tested loads);
x1 = 2 chat req/s + 0.4 agent sessions/s. sr#20 is GP-bred (crossover of #7 with itself),
written here in simplified form.

**Findings.**
- On unseen seeds, tier-aware expressions beat LMETRIC by about +10 pp at x1, +15-16 pp at
  x1.25 and +8-9 pp at x1.5. That is +11.5 pp averaged over the window.
- Goodput (max load at >= 90% attainment): x0.98 for LMETRIC vs x1.49 for sr#20, i.e. +52%
  sustainable load at the same SLO. SLO-met/makespan is also higher now (3.01-3.13 vs 2.93/s).
- Cost: mean TTFT +13-24 ms, mean TPOT +2-5 ms. The agents absorb it and stay inside their
  looser SLO (T2 96-99%).
- The best SR expression is within noise of the best hand-written seed (+0.4 pp vs avoid).
  The search confirms and fine-tunes the "chat avoids agents" structure. It did not find a
  qualitatively new rule. The GP also keeps a small N_stricter term, which helps at x1.25.

## SR search, run 3: ablation without tier knowledge (outputs/slo/sr/run3_ablation)

Same fitness, rungs and held-out set as run 2, but only P*BS plus 10 random trees as
seeds. No augment/template operators; log-normal constant steps.
Result: 75 sims, 32 candidates, 0 failed.
Training: `P + N_looser + N_same` (a random-init tree) at 91.7% (+9.2). This is an
overestimate: on held-out data it gives +7.1 (see below).

## Controls: plain P and P + BS (outputs/slo/controls)

Held-out (seeds 3, 4), SLO% by load [chat T1%]:

| Policy | tier-aware? | x0.75 | x1 | x1.25 | x1.5 | mean x1-x1.5 | Δ vs LMETRIC | max load @90% |
|---|---|---|---|---|---|---|---|---|
| LMETRIC `P*BS` | no | 99.7 | 89.2 [60] | 82.9 [37] | 80.6 [26] | 84.2 | — | x0.98 |
| `P` | no | 94.0 | 91.1 [70] | 89.1 [64] | 78.3 [51] | 86.2 | +2.0 | x1.23 |
| `P + BS` | no | 99.3 | 96.6 [89] | 92.6 [74] | 86.5 [49] | 91.9 | +7.7 | x1.36 |
| run 3 `P + N_looser + N_same` | yes | 99.3 | 96.1 [87] | 91.9 [72] | 85.8 [48] | 91.3 | +7.1 | x1.33 |
| avoid `P*(BS + 4*N_looser)` | yes | 99.4 | 99.4 [99] | 97.9 [97] | 88.7 [61] | 95.3 | +11.1 | x1.46 |
| run 2 sr#20 `P*(BS + 8*N_looser + N_stricter)` | yes | 99.1 | 98.9 [99] | 98.9 [99] | 89.5 [72] | 95.8 | +11.6 | x1.49 |

**Findings (important for the paper's claims).**
- A large part of the gain over LMETRIC needs no tier information. Making the prefill
  backlog additive instead of multiplicative (`P + BS`) already gives +7.7 pp. LMETRIC's
  P*BS is a weak baseline for SLO attainment in this mix.
- The unseeded search (run 3) found an expression equivalent to `P + BS`: same results
  within noise. Its tier term adds nothing measurable.
- What tier awareness adds on top of the strongest tier-unaware rule: avoid / sr#20 beat
  `P + BS` by +3.4 / +3.9 pp on average. The gain is largest at x1.25 (+5.3 / +6.3 pp; chat
  T1 97-99% vs 74%), and goodput goes from x1.36 to x1.46-x1.49 (+7-10%).
- So the paper needs `P` and `P + BS` (or SR restricted to {P, BS}) as tier-unaware baselines.
  Reporting the gain only against LMETRIC would overstate the value of Ntight/Nsame/Nloose.

## Setting v3: three applications / three tiers (mix3)

- Added Azure LLM inference trace 2023, code part (`workloads/raw/azure/`), as tier 0.
  Its arrival pattern is kept: a random window of consecutive requests per seed, time-rescaled
  to the target rate. The trace is very bursty (inter-arrival CV 13).
- The trace has no token ids, so code requests get fresh ids (no prefix reuse).

| Tier | App | Rate at x1 | TTFT SLO | TPOT SLO |
|---|---|---|---|---|
| 0 | code completion (Azure code) | 1.0 req/s | max(250 ms, 2x iso) | 4x iso |
| 1 | chat (ShareGPT) | 2 req/s | max(250 ms, 3x iso) | 1.75x iso (~50 ms) |
| 2 | coding agent (SWE-bench) | 0.4 sessions/s | max(500 ms, 6x iso) | 4x iso |

- Code SLO follows DistServe's code-completion profile: strict TTFT, loose TPOT.
- A first attempt with 2.5 req/s of code and TPOT 1.75x iso was infeasible for every
  policy (code tier ~30% even at x0.75). Runs kept in outputs/slo/mix3_r2.5.

### SR runs on mix3 (queue: run4 seeded / run5 tier-free / run6 unseeded)

- Fitness: mean SLO% over x0.75, x1, x1.25.
- Rungs: x1 s0 | + x0.75, x1.25 s0 | + seeds 1 and 2 (9 workloads in total).
- Held-out set: seeds 3, 4 at x0.5-x1.25.

Held-out SLO% by load, mean of seeds 3 and 4, [code T0 / chat T1 / agent T2 %]:

| Policy | x0.75 | x1 | x1.25 | mean x0.75-1.25 | Δ LMETRIC | Δ P+BS | max load @90% |
|---|---|---|---|---|---|---|---|
| LMETRIC `P*BS` | 96.2 | 82.8 [87/36/99] | 74.2 [60/12/99] | 84.4 | — | -7.3 | x0.87 |
| `P + BS` (= best tier-free SR, run 5) | 96.5 | 92.3 [90/74/99] | 86.3 [61/64/99] | 91.7 | +7.3 | — | x1.10 |
| avoid `P*(BS+4*N_looser)` | 95.2 | 94.1 [68/94/99] | 83.1 [46/58/99] | 90.8 | +6.4 | -0.9 | x1.09 |
| run 6 (unseeded) `P + BS + N_looser` | 96.7 | 94.2 [78/89/99] | 88.2 [53/77/98] | 93.0 | +8.6 | +1.3 | x1.18 |
| **run 4 (seeded) `P*(BS + 4*N_looser + N_stricter)`** | 96.1 | 93.7 [68/91/99] | **89.8** [47/88/98] | **93.2** | **+8.8** | **+1.5** | **x1.24** |

**Findings.**
- vs LMETRIC: +8.8 pp mean, +15.6 pp at x1.25. Max load at >= 90% goes from x0.87 to x1.24
  (+43% goodput).
- Tier-free SR (run 5, only P and BS) converged to expressions equivalent to `P + BS`;
  all of them gave identical simulations. So the value of the tier features over the best
  tier-unaware expression is +1.3 to +1.5 pp mean and +2 to +3.5 pp at x1.25.
  Goodput: x1.10 -> x1.18-x1.24 (+7-13%).
- Unseeded SR (run 6) found `P + BS + N_looser` by itself: same mean as the seeded winner,
  with a better balance between code and chat at x1 (78/89 vs 68/91).
- Structural limit: the expressions see only counts relative to the incoming request's own
  tier, never the tier itself. One expression must therefore treat a code request and a chat
  request alike. Tier-aware penalties protect chat but make code requests crowd onto the
  same instances (code T0 drops from ~90% to 68-78% at x1). A request-level feature
  (own tier or own TTFT SLO) would let SR separate the two. That needs a decision on features.

## Real deployment, 2 tiers (SLURM job 10615, 4x A40, results/data/real/)

- Setup: yaullm (vLLM fork), one Llama-3.1-8B engine per A40, and blitz-router 99dab24
  with `deploy/real/blitz-router-sr-tier.patch`.
- Workload: setting v2 (ShareGPT chat = tier 1, SWE-bench agents = tier 2), held-out
  seed 3, loads x1 and x1.25. Each policy runs on a freshly started cluster.
- srtier = run 2 sr#20 `P*(BS + 8*N_looser + N_stricter)`, transferred unchanged from the
  simulator.
- 0 failed requests in all 6 runs.

SLO% [chat T1 / agent T2 %]. Simulator SLOs; in brackets, the SLOs re-fitted on the real GPUs:

| Policy | x1 | x1.25 | mean | Δ LMETRIC | goodput (SLO-met/s, mean) |
|---|---|---|---|---|---|
| LOAD `4*waiting + bs` | 67.7 [26/83] | 63.5 [17/80] | 65.6 (69.5) | -0.8 | 2.01 |
| LMETRIC `P*BS` | 69.7 [31/84] | 63.1 [20/79] | 66.4 (69.8) | — | 2.07 |
| **srtier** | **86.7** [92/85] | **82.9** [93/79] | **84.8 (88.0)** | **+18.4 (+18.2)** | **2.59 (+25%)** |

- The real-GPU latency fit is close to the simulator's model. Base TPOT is 29.5 ms, so the
  chat TPOT SLO stays at about 52 ms. The gain therefore does not depend on which SLO
  calibration is used.
- Mechanism, the same as in simulation: chat goes from 20-31% to 92-93%. srtier keeps chat
  off instances that are decoding long-context agent turns. Agents are unchanged (79-85%
  for every policy). TPOT p99 rises (82 -> 104 ms at x1); this is the agents' TPOT, and it
  stays inside their loose SLO.
- Absolute attainment is lower than in the simulator (LMETRIC 70% vs 89% at x1). One
  likely cause: agent turns re-prefill their predecessor's output, because the real model's
  output differs from the recorded output ids.
- Missing for the paper:
  - the `P + BS` control on real GPUs (the strongest tier-unaware rule in simulation);
    the user decided not to run it;
  - a second seed, and x0.5/x0.75 for a DistServe-style goodput point. Both are covered
    by job 10616 below.

### Full grid (SLURM job 10616): x0.5-x1.25, seeds 3 and 4, 24 runs, 0 failed

SLO% by load, mean of seeds 3 and 4. Simulator SLOs; the last column uses SLOs fitted on
the real GPUs:

| Policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | max load @90% | max load @90% (real-fit SLOs) |
|---|---|---|---|---|---|---|---|---|
| LOAD | 89.8 | 77.6 | 68.4 | 61.6 | 74.4 | -1.3 | < x0.5 | x0.61 |
| LMETRIC | 91.7 | 78.9 | 68.5 | 63.5 | 75.7 | — | x0.53 | x0.63 |
| **srtier** | 91.7 | **92.0** | **86.5** | **79.2** | **87.3** | **+11.7** | **x0.84 (+58%)** | **x0.97 (+54%)** |

- The real gain matches the simulator's (+11.6 pp held-out, x1-x1.5): +12.6 pp at x0.75,
  +18.0 at x1, +15.7 at x1.25. There is no gain at x0.5, where LMETRIC still meets the
  chat SLO.
- Chat T1: LMETRIC 60/28/20% at x0.75/x1/x1.25; srtier 98/93/87%.
- Agent T2 stays at 75-92% under every policy, even at x0.5. In the simulator it is 99-100%.
- Mean TTFT and TPOT are about the same for all three policies; srtier's TPOT p99 is higher
  (agents).

### Simulator vs real: where the gap is (LMETRIC, seeds 3 and 4)

| | sim x0.75 | real x0.75 | sim x1 | real x1 |
|---|---|---|---|---|
| SLO % (chat T1 / agent T2) | 99.7 (99 / 100) | 78.9 (60 / 86) | 89.2 (60 / 100) | 68.5 (28 / 84) |
| TTFT mean / p99 ms | 152 / 567 | ~313 / ~1790 | 169 / 627 | ~350 / ~1700 |
| TPOT mean ms | 40.3 | 46.0 | 46.4 | 54.6 |

Isolated-latency fits (same probe trace, both via `scripts/isolated_latency.py fit`):

| | TTFT a (ms) | per new tok | per 1k cached ctx | TPOT d (ms) | per 1k ctx |
|---|---|---|---|---|---|
| simulator | 22.5 | 0.112 | 1.2 | 28.2 | 0.230 |
| real (jobs 10615/10616) | 35-42 | 0.113-0.140 | 5.6-5.8 | 29.4 | 0.226 |

- Decode in isolation matches within 4%. Under load, real TPOT is ~15% higher (batched
  steps: scheduler/CPU overhead per step that the simulator does not model). So real x0.75
  looks like sim x1 for chat.
- TTFT has a fixed offset of about +15-20 ms (HTTP, router), and the cost per cached context
  token is ~5x higher in real. For a 50k-token agent context, that is ~280 ms vs ~60 ms.
  This explains the agent-tier misses. A smaller part is that agent turns re-prefill their
  predecessor's output (its real output differs from the recorded ids).
- The scheduler settings already match (max-num-seqs 128, max-num-batched-tokens 2048,
  chunked prefill, prefix caching, block 16). Real KV capacity is 202,752 tokens/GPU vs
  231,360 in the simulator. That difference is irrelevant here: the simulator gives
  identical results at 160k, and the real logs show 0 preemptions.

### Root cause of the agent gap: the real router's prefix tree was detached (fixed)

- Per-request router logs (`deploy/real/analyze_router_log.py`, all 24 runs): for agent
  prompts the router predicted only ~2-5% of tokens as cached, while the engines actually
  hit 65-80%. 12-29% of agent prompts were fully re-prefilled, at every load and under
  every policy. Real agent misses were 100% TTFT misses on follow-up turns.
- Cause: blitz-router (99dab24) inserts only the blocks an engine newly committed in a
  step into a root-anchored radix trie. Blocks after a prefix hit, and the second chunk of
  a chunked prefill, therefore become detached root paths that lookups never reach.
  Every agent prompt starts with a 2-block shared prefix that is always a hit, so the
  router's LMETRIC P (and srtier's) saw only those 2 blocks. Cache-aware routing was off
  for agents; follow-ups landed on an instance without their prefix by chance.
  Reproduced in a radix-tree unit test: prefix + continuation -> lookup finds 2/4 blocks.
- Fix (in `deploy/real/blitz-router-sr-tier.patch`): insert the request's full chain up to
  the new blocks (`BlockHashState::get_chain_onto`). The tree aliases the known prefix,
  so lookups find 4/4 blocks, and eviction semantics are unchanged (tested).
- Consequence: jobs 10615/10616 compare LOAD / LMETRIC / srtier with a prefix-blind P.
  All three policies were equally affected, so the comparison is fair, but it did not test
  cache-aware routing, and the simulator vs real gap is mostly this bug. The simulator
  calibration (fit1) was stopped, because it was fitting to the buggy router; it must be
  redone on a re-run with the fixed router.

## Next

0. Tier-unaware SR baseline: the same search with only {P, BS}. Then compare it with SR
   using {P, BS, N_*}, to quantify the value of the tier features.
1. Longer search (3-4 h), 3 training seeds, unseeded, to check whether SR alone reaches
   the multiplicative N_looser penalty.
1b. (old) Ablation that isolates SR: start the GP from LMETRIC only (no tier-aware seeds) and check
   whether it discovers the N_looser penalty on its own.
2. k sensitivity table (chat k_TPOT 1.5 / 1.75 / 2.0 / 2.5), by rescoring.
3. More seeds for the final table (5+), plus 3-4 tiers.

## Next (older, superseded by v2)

1. Fitness/workload design: rung 0 on x1 (the most discriminative load). Add loads x0.5 and
   x0.75, and report DistServe goodput (max load with >= 90% attainment).
2. Load awareness: the per-instance features cannot tell "light" from "overloaded" cluster-wide.
   A cluster-level load feature (like the router's existing RPN) would let SR learn
   "segregate when feasible, LMETRIC when not". This needs a decision on the allowed features.
3. Chat TPOT SLO = 1.5x iso is infeasible above about x1.5; consider k_TPOT 2-2.5, or
   SLO-scale sweep (k x {0.75, 1, 1.5}).
4. Longer search budget once 1-3 are fixed.
