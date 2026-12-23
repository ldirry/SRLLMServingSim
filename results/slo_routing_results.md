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

## Sim-to-real pipeline with the fixed router (jobs 10619 → 10620/10622 → 10623)

Pipeline: real run with the router fix (GPU job 10619) → simulator calibrated on that run
→ SR on the calibrated simulator (CPU job 10622, 60 parallel sims) → winner deployed on the
real GPUs (job 10623). Raw output: `results/data/sim_sr_10622.txt`.

### Real run with the fixed router (job 10619, seeds 3 and 4, simulator SLOs)

Router check: the predicted cached tokens now equal the engines' actual hits (`pred% tok` =
`hit% tok`, pred ok 100%). LMETRIC hits 91% of prompt tokens on long prompts (LOAD 74%).

| Policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|
| LOAD | 89.9 | 77.3 | 67.8 | 62.1 | 74.3 | -14.8 | < x0.5 | < x0.5 |
| LMETRIC `P*BS` | 99.5 | 96.4 | 81.9 | 78.7 | 89.1 | — | x0.86 | x0.77 |
| **srtier** | 99.2 | 98.7 | **97.2** | **90.7** | **96.4** | **+7.3** | **≥ x1.25 (≥ +45%)** | **x1.08 (+40%)** |

- With cache-aware routing working, LMETRIC is much stronger than in jobs 10615/10616
  (mean 75.7 → 89.1), mostly at x0.75. The gap to srtier shrinks from +11.7 to +7.3 pp
  over the full x0.5-x1.25 grid. In the operating window x1-x1.25 it is still +13.7 pp
  (+15.3 at x1), and the DistServe goodput (max load at ≥ 90%) is ≥ 45% higher.
- At x0.5-x0.75 every cache-aware policy is at 96-99%, so these loads mostly dilute the mean.

### Calibration and validation (simulator vs the real run 10619)

Calibration `configs/calibration/real_10619.json`, fitted on seed 3 with LOAD and LMETRIC
(frontend 10 ms + 4.4 ms/1k prompt tokens, +1.2 ms per batched step, +0.1 ms per running
sequence, outputs not cached). Mean |SLO% sim − real|:

| | fit set (seed 3, LOAD+LMETRIC, 8 runs) | held-out seed 4 (all 3 policies, 12) | held-out policy srtier (seed 3, 4) |
|---|---|---|---|
| uncalibrated | 4.3 pp | 3.5 pp | 2.7 pp |
| **calibrated** | **1.1 pp** | **1.4 pp** | **1.5 pp** |

- Calibration also fixes the latencies. Uncalibrated, chat TTFT p50 is 20-40 ms too low and TPOT
  3-8 ms too low. Calibrated, both are within ~10 ms and ~1 ms.
- Policy ranking is the same in sim and real at every load. The largest single error is srtier at
  x1.25-s4 (sim 85.7 vs real 91.9: the simulator is pessimistic about chat there).
- So the calibrated simulator transfers to a policy and a seed it was not fitted on, which
  is what the SR search relies on.

### SR on the calibrated simulator (job 10622)

180 min, 1908 sims, ASHA rungs on training seeds 0-2 (x0.5-x1.25), human seed set,
cluster config `A40_4_instances_realkv.json` (real KV capacity). Top of the leaderboard
(training fitness, mean SLO% over 11 workloads; LMETRIC 88.0):

| id | fit% | size | expression | origin |
|---|---|---|---|---|
| **13** | 96.2 | 7 | `add(mul(P, BS), mul(2000, N_looser))` | human seed |
| 504 | 96.3 | 11 | `P*BS + (1980 + 16*N_same)*N_looser` | GP (const) |
| 422 | 96.1 | 11 | `P*BS + 0.25*N_same + 2490*N_looser` | GP (augment) |
| 271 / 298 | 95.9 | 7 | `P*BS + 2120*N_looser` / `P*BS + 2490*N_looser` | GP (const) |
| srtier | rank 19 | 11 | `P*(BS + 8*N_looser + N_stricter)` | previous winner |

Held-out (seeds 3 and 4, simulated), SLO% by load:

| Policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | T1 / T2 | TTFT / TPOT ms | goodput/s | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 89.1 | 79.4 | 67.0 | 61.2 | 74.2 | -15.1 | 51 / 83 | 352 / 52.4 | 1.85 | < 0.5 | < 0.5 |
| LMETRIC | 99.2 | 97.1 | 82.1 | 78.7 | 89.2 | — | 61 / 100 | 205 / 47.6 | 2.35 | 0.87 | 0.78 |
| srtier | 99.5 | 98.9 | 97.7 | 89.4 | 96.4 | +7.1 | 95 / 97 | 226 / 51.5 | 2.40 | 1.23 | 1.08 |
| avoid `P*(BS+4*N_looser)` | 99.1 | 99.4 | 98.4 | 85.1 | 95.5 | +6.3 | 87 / 99 | 217 / 49.2 | 2.49 | 1.16 | 1.06 |
| `P + BS` | 99.5 | 97.8 | 95.5 | 91.1 | 96.0 | +6.7 | 89 / 99 | 230 / 55.7 | 2.24 | ≥ 1.25 | 1.03 |
| **srnew = sr#13** | 99.6 | 99.0 | 98.1 | 90.1 | **96.7** | **+7.5** | 91 / 99 | 217 / 49.5 | 2.51 | **≥ 1.25** | **1.10** |
| sr#504 | 99.6 | 99.4 | 98.0 | 90.2 | 96.8 | +7.5 | 91 / 99 | 217 / 49.4 | 2.58 | ≥ 1.25 | 1.09 |

- The new form: srnew adds a fixed cost of about 2000 prompt-token equivalents per looser-tier
  request in flight; srtier instead multiplies P by the count. For an agent request (the loosest
  tier), N_looser = 0, so agents are routed by plain LMETRIC and keep their prefix affinity.
  For a chat request, each agent decoding on an instance costs as much as ~2000 queued
  prefill tokens. The penalty no longer vanishes when P is small (a full prefix hit), which
  srtier's product does.
- Trade-off: srnew gives up a little chat attainment (T1 91 vs 95%) for agents
  (T2 99 vs 97%). It has lower TTFT/TPOT and 5% more goodput than srtier.
- Honest caveats for the paper:
  - The held-out gap between srnew and srtier (+0.3 pp) is inside the seed-to-seed noise
    (±7 pp spread of Δ across workloads).
  - The winner is one of the human seeds. GP's own candidates (#504, #422, #298) reach the
    same fitness with the same structure, but they win only on constants and lose on
    parsimony.
  - To show that SR finds this form itself, the ablations (`SR_SEED_SET=lmetric` /
    `tierfree`) must run on the calibrated simulator.

### srnew on the real GPUs (job 10623, seeds 3 and 4, 0 failed)

Only srnew ran on the GPUs. LOAD, LMETRIC and srtier are copied from job 10619 (same
router build, workloads and SLOs). Report: `~/sr_real/runs/20261202-005733-10623/report.md`.

SLO% by load (simulator SLOs) [chat T1 / agent T2 % at x1.25]:

| Policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | TTFT / TPOT ms | goodput req/s | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 89.9 | 77.3 | 67.8 | 62.1 [17/78] | 74.3 | -14.9 | 337 / 53.1 | 1.86 | < x0.5 | < x0.5 |
| LMETRIC | 99.5 | 96.4 | 81.9 | 78.7 [24/98] | 89.1 | — | 206 / 47.1 | 2.40 | x0.86 | x0.77 |
| srtier | 99.2 | 98.6 | 97.2 | 90.6 [98/88] | 96.4 | +7.3 | 230 / 52.6 | 2.38 | ≥ x1.25 | x1.08 |
| **srnew** | 99.3 | **99.4** | **97.4** | **94.5** [85/98] | **97.6** | **+8.5** | 214 / 48.7 | **2.54 (+6%)** | **≥ x1.25** | **x1.21 (+57%)** |

With the SLOs fitted on the real GPUs: LMETRIC 91.5, srtier 98.1, srnew 99.2 (+7.7);
L@95% x0.83 / x1.21 / ≥ x1.25.

- The simulator predicted the real outcome: held-out sim 96.7 vs real 97.6 for srnew,
  96.4 vs 96.4 for srtier, and 89.2 vs 89.1 for LMETRIC. The ranking srnew > srtier >
  LMETRIC > LOAD is the same.
- In the operating window x1-x1.25, srnew is +15.6 pp over LMETRIC (+15.8 pp at x1.25:
  94.5 vs 78.7). It keeps agents at LMETRIC's level (T2 97-99%) and lifts chat from
  20-38% to 77-96%.
- srtier protects chat harder (T1 98-100%) but loses agents at x1.25 (T2 86-90%) and has
  a high TPOT p99 (102-135 ms at x1-x1.25). srnew has p99 TPOT 80-103 ms, and mean TTFT/TPOT only
  +8 ms / +1.6 ms over LMETRIC, so its goodput (SLO-met/s) is the highest of all four.
- Caveat: srnew was a human seed (see above). srtier and srnew are both SR results that
  start from hand-written tier-aware expressions, so they are not evidence that SR
  finds the rule by itself.

## SR from scratch on the calibrated simulator (job 10627) and on the real GPUs (job 10629)

Search: seed set `none` (random trees only, LMETRIC/LOAD only as references), 120 min,
375 candidates, 1543 sims. Convergence plot: `outputs/cluster/10627/sr/convergence.png`.
It beats LMETRIC on the first rung after ~15 sims and on the full training set after
~210 sims. Final training fitness 95.8% vs LMETRIC 88.0%.

Winner sr#351: `sub(add(P, mul(add(add(N_looser, BS), P), P)), N_looser)`
= P^2 + P*(BS + N_looser + 1) - N_looser. P = queued + uncached prefill tokens,
usually 10^2-10^4, so P^2 dominates: in effect "fewest pending prefill tokens", with BS
and N_looser as tie-breakers only. The runner-ups have the same shape (P + P*(...) or 2P + BS + ...).

| SLO % (simulator SLOs, seeds 3+4) | x0.5 | x0.75 | x1 | x1.25 | mean |
|---|---|---|---|---|---|
| LMETRIC, real | 99.5 | 96.4 | 81.9 | 78.7 | 89.1 |
| sr#351, simulated (held-out) | 99.8 | 99.3 | 97.5 | 85.9 | 95.6 |
| sr#351, real (job 10629) | 99.2 | 98.1 | **63.3** | 94.3 | 88.7 |

The real run collapses at x1 in both seeds (p99 TTFT 8.8 s / 13.1 s, TPOT mean 103 / 139 ms).
Root cause from the logs (mix-L1-s4):
- Routing hot spot: 697 of 945 requests went to engine 2 (83 / 85 / 80 to the others).
  LMETRIC spreads them 242 / 206 / 290 / 207.
- Engine 2 ran out of KV memory: KV cache usage reached 99.6% with 90 preemptions. The
  other engines stayed at 12-13%; LMETRIC's engines peaked at 32-41% with none.
- The router's cache view went stale. It predicted a cached prefix that the engine had
  already evicted for 45% of the long prompts, and 46% were full re-prefills (LMETRIC 2%).

At x1.25 the skew is weaker (560 / 406 / 120 / 117, max KV 91.5%, no preemption), so
the collapse is a threshold effect, not a smooth degradation.

**Why:** with a P^2 term, a request moves away from a replica holding its prefix only
when that replica's BS exceeds roughly n^2/p, versus n/p for LMETRIC's P*BS. Here n is
the uncached prompt length elsewhere and p is the remaining prefill on the cached replica.
So sessions that share a cached prefix pile onto one replica, and nothing in the score
reacts to its KV memory.

The calibrated simulator did not reproduce this (97-98% at x1). It models preemption, but
the calibration was fitted only on balanced policies (LOAD, LMETRIC, srtier), never on a
replica near full KV. This is a sim-to-real gap in the hot-spot regime, and the search
exploited it.

**Root cause found (diagnostic job 10630, same workload, the router logs every
candidate's features at every decision; `deploy/real/analyze_sr_features.py`): the real
router's queued-prefill counter is broken.**

| minute | engine-2 queued counter | engine 2 won | hit% e2 / others | mean P e2 / others |
|---|---|---|---|---|
| 0 | -62k | 86 of 206 | 35 / 0 | 957 / ~1850 |
| 2 | -732k | 117 of 117 | 86 / 0 | 525 / ~4140 |
| 12 | -2.2M | 9 of 9 | 95 / 0 | 846 / 14524 |

- **How the engine reports prefill.** For a request scheduled out of its waiting queue,
  yaullm reports `num_new_tokens + num_computed_tokens`, so its prefix-cache hits are
  included (`v1/core/sched/scheduler.py`). The router's increment at dispatch excludes
  the predicted hits, and the router assumes the report does too (comment in
  `colocation.rs`).
- **The leak.** Every request removes its hit tokens from the counter one extra time,
  and preempted requests are reported again when they resume. The counter is negative on
  every replica; `queued_tokens()` clamps it at 0, so **the real router's P has been
  "new tokens only" in every real run**, for every P-based policy.
- **Who is affected.** LMETRIC (P·(BS+1)), srtier, srnew and PolyServe (TTFT prediction).
  LOAD is unaffected.
- **Why the simulator differs.** It computes queued prefill from the real waiting queue.
  That queued term is what stops sr#351 from overloading one replica: with P² it grows
  fast on a busy replica. On the real router the term is missing, so once agent sessions
  share a prefix cached on engine 2, P there is ~500 vs ~5000 elsewhere and every
  request goes to it.
- **Fix (router patch).** At a request's PREFILL output, remove the hit tokens the report
  included. On preemption, add the request's tokens back.
- **Re-runs needed.** All P-based policies must be re-run on the fixed router; the old
  real LMETRIC/srtier/srnew numbers used the leaking counter.
- **Fix verified** (sr#351, mix-L1-s4, fixed router). The queued counter stays at 0-220
  and returns to 0 on idle replicas. Requests per engine were 297 / 159 / 390 / 99, close
  to the simulator's 312 / 116 / 420 / 97 (before the fix: 83 / 85 / 697 / 80).
  Cache-view errors (pred>act) went from 45% to 0% and full re-prefills from 46% to 2.9%.
  The decisions now span the 5-6 min arrival window instead of 12 min of backlog.

PolyServe job 10628 failed in profiling (aiohttp ServerDisconnectedError when reusing an
idle keep-alive connection). Fixed: no connection reuse, retry before the first token.

## Final real comparison on the fixed router (job 10632, seeds 3 and 4, 40 runs, 0 failed)

LMETRIC, PolyServe, srtier and sr#351 (label srnew) were re-run on the router with the
counter fix. LOAD does not use P, so it is copied from job 10623. Report:
`~/sr_real/runs/20261203-174931-10632/report.md`.

- PolyServe latency model, profiled on GPU 0:
  - TTFT = 0.20 ms/token × (queued + new tokens) + 9.8 ms × in-flight requests
    (R² 0.85, MAE 521 ms);
  - TPOT = 30.3 + 0.064 × (in-flight + 1) + 0.23 × in-flight ktok
    (R² 0.994, MAE 0.8 ms);
  - SLO scale 0.8, tuned on training seed 0 at x1 and x1.25. Over the grid
    0.6 / 0.8 / 1.0 it gave 82/93/91 % at x1 and 69/79/74 % at x1.25, so 0.8 is an
    interior optimum.

SLO% with the simulator SLOs, mean of the two seeds. Brackets: chat T1 / agent T2 at x1.25.

| Policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | x1-x1.25 | TTFT / TPOT ms | goodput req/s | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 89.9 | 77.3 | 67.8 | 62.1 [17/78] | 74.3 | -15.7 | 65.0 | 337 / 53.1 | 1.86 | < x0.5 | < x0.5 |
| LMETRIC | 99.7 | 96.0 | 84.4 | 80.0 [28/99] | 90.0 | — | 82.2 | 200 / 47.1 | 2.46 | x0.88 | x0.77 |
| PolyServe | 97.8 | 96.8 | 90.6 | 77.0 [32/93] | 90.6 | +0.6 | 83.8 | 261 / 59.7 | 1.88 | x1.01 | x0.82 |
| srtier (seeded SR) | 99.7 | 99.2 | **98.3** | **90.9** [73/98] | **97.0** | **+7.0** | **94.6 (+12.4)** | 218 / 50.4 | 2.41 | **≥ x1.25 (≥ +42%)** | **x1.11 (+44%)** |
| sr#351 (SR from scratch) | 99.7 | 97.9 | 93.4 | 79.4 [26/99] | 92.6 | +2.6 | 86.4 (+4.2) | 209 / 50.3 | 2.22 | x1.06 (+20%) | x0.91 (+18%) |

With the SLOs fitted on the real GPUs, the means are:

| Policy | SLO% | Δ LMETRIC | L@90% | L@95% |
|---|---|---|---|---|
| LOAD | 79.2 | -13.0 | x0.61 | < x0.5 |
| LMETRIC | 92.2 | — | x0.94 | x0.83 |
| PolyServe | 93.4 | +1.2 | x1.10 | x0.99 |
| srtier | 98.8 | +6.5 | ≥ x1.25 | ≥ x1.25 |
| sr#351 | 94.6 | +2.4 | x1.12 | x1.03 |

- **Effect of the counter fix on the earlier real numbers** (simulator SLOs, mean):
  - LMETRIC 89.1 → 90.0 and srtier 96.4 → 97.0, so their earlier results stand.
  - sr#351 88.7 → 92.6: no collapse at x1 anymore (63.3 → 93.4).
- **The simulator now predicts the real router.** Held-out sim vs real, per load:
  - LMETRIC: 99.2/97.1/82.1/78.7 vs 99.7/96.0/84.4/80.0 (max error 2.3 pp);
  - srtier: 99.5/98.9/97.7/89.4 vs 99.7/99.2/98.3/90.9 (max 1.5 pp);
  - sr#351: 99.8/99.3/97.5/85.9 vs 99.7/97.9/93.4/79.4. The simulator overestimates
    sr#351 by 4-6.5 pp at x1-x1.25, but the ranking is the same in sim and real.
- **From-scratch SR vs the target.** sr#351 beats LMETRIC at x1 (+9.0 pp; +12.3 / +5.7
  for the two seeds), but at x1.25 it is level with LMETRIC.
  - Chat T1 at x1.25 falls to 22-29 %, as for LMETRIC. Its N_looser term is only a
    tie-breaker next to P², so it does not keep chat away from replicas busy with agents.
  - The tier-aware penalty that makes srtier work (P × 8·N_looser) was not found in the
    2 h search. The fitness hardly rewards it: training fitness was 95.8 for sr#351 vs
    96.2 for sr#13. The mean over x0.5-x1.25 is dominated by the easy loads, where every
    policy is near 99 %.
  - In simulation the difference is visible only at x1.25 (85.9 vs 89.4-90.1).
- **Goodput (SLO-met / makespan) is not a good headline metric here.** At x0.5 every
  policy except LOAD meets 97-100 % of SLOs, yet throughput differs by up to 21 %
  (LMETRIC 1.91-1.96, srtier 1.75-1.76, PolyServe 1.51-1.64 req/s). The request set is
  the same for all policies, so the makespan must differ; this metric mostly measures the
  drain after the last arrival (likely the last long agent decodes), not routing quality
  inside the SLO.
  - The DistServe-style goodput (L@90 / L@95: the maximum load at the target
    attainment) is the one to report: srtier +42-44 % over LMETRIC, sr#351 +18-20 %,
    PolyServe +6-15 %.
- **PolyServe** is level with LMETRIC on mean SLO%.
  - It is better at x1 (chat 81 vs 43 %) and worse at x1.25.
  - It has the highest TPOT (59.7 ms mean, p99 up to 120 ms) and the lowest prefix-hit
    rate of the cache-aware policies (86-90 % vs 91 %).
  - Its TTFT model is the weak part (MAE 521 ms). P-based TTFT is hard to fit linearly
    over a prefix-cached, mixed-length workload.

## Workload v4 (branch traces-bailian): Qwen-Bailian production traces

These are the traces LMETRIC is evaluated on:
github.com/alibaba-edu/qwen-bailian-usagetraces-anon, Apache 2.0, pinned commit 5f7439c.
Fetch them with `scripts/fetch_qwen_traces.sh` and convert them with
`scripts/make_trace_workload.py`.

Each request record has a real timestamp (s), input/output length, type, turn,
`parent_chat_id` and salted hashes of its 16-token prompt blocks. The block size is
the same as our router's. Each file covers 2 hours.

| trace | requests | req/s | input p50 / p99 | output p50 / p99 | multi-turn | prefix hit (infinite cache) |
|---|---|---|---|---|---|---|
| traceA (to-C chat) | 43,058 | 6.0 | 1,046 / 14,372 | 376 / 1,642 | 46 % of requests are follow-ups | 59 % |
| traceB (to-B API) | 172,800 | 24.0 | 574 / 6,295 | 39 / 1,008 | none | 61 % |
| coder | 43,011 | 6.0 | 4,540 / 14,407 | 469 / 5,843 | 39 % | 66 % |
| thinking | 10,812 | 1.5 | 3,680 / 24,974 | 1,666 / 34,706 | 11 % | 46 % |

- **Conversations are linear chains.** No parent has more than one child, and every follow-up
  starts with all of its parent's prompt blocks.
- **Turns are paced by people.** The gap between turns is 27 s / 111 s / 719 s
  (p10 / p50 / p90) for chat. So follow-up turns are replayed closed-loop, with think time
  = gap − parent output × 20 ms. Fewer than 1 % of chat/coder turns need clamping to 0.
- **Prefix sharing is real.** One system prompt opens 51 % of chat requests and 70 % of coder
  requests.

### The converter (`make_trace_workload.py`)

- **Apps and tiers:** one tier per app, strictest first.

  | tier | app (trace) | SLO spec (k_TTFT / k_TPOT, TTFT floor) | median TTFT / TPOT SLO (s3, x1) |
  |---|---|---|---|
  | 0 | chat (traceA) | 3x / 1.75x, 250 ms | 250 ms / 50 ms |
  | 1 | api (traceB) | 4x / 3x, 400 ms | 400 ms / 85 ms |
  | 2 | code (coder) | 6x / 4x, 500 ms | 1,117 ms / 116 ms |
- **Windows:** 10-minute windows. Seeds 0-2 start at 5 / 20 / 35 min (training); seeds 3-4
  start at 75 / 100 min (test). The test workloads therefore contain other requests and
  conversations, not only other arrival times.
- **Load:** whole conversations are sampled down to the target rate. A higher load keeps a
  superset of a lower one.
- **Tokens:** hashes become token ids per app, so prefix sharing is exact and apps never share
  blocks. Output ids are always fresh.
- **Load 1 (provisional: 1.5 / 3.0 / 1.0 req/s for chat / api / code):** about 3,350
  requests per run (930 chat, 1,800 api, 600 code). That is about the token load of the old
  mix at x1, but over 10 minutes.
- **To do before use:**
  - load sweep in the simulator (find the knee);
  - ~~wire the generator into `run_sim_sr.sh` / `run_real_eval.sh`~~: done (`WL_SET=trace`).
- **Local simulator check** (LMETRIC, calibration real_10619, window 5-7 min of seed 0):

  | load (provisional rates) | SLO % | chat T0 / api T1 / code T2 |
  |---|---|---|
  | x0.3 | 98.6 | 98.5 / 98.1 / 100 |
  | x0.5 | 92.9 | 88.8 / 93.2 / 98.4 |
  | x1 | 59.2 | 8.2 / 73.0 / 89.4 |

  The provisional load 1 is far past the knee: the rates will shrink by roughly 2x. The
  `sweep` stage (x0.2-x1, seeds 0-1, 10 min windows) sets the final factor.

### Load sweep (job 10650: calibrated simulator, seeds 0-1, 10 min windows)

Loads are in units of the provisional rates (1.5 / 3.0 / 1.0 req/s for chat / api / code).
Cells are SLO % (mean of the two seeds).

| policy | x0.2 | x0.3 | x0.4 | x0.5 | x0.6 | x0.7 | x0.8 | x1 | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 94.6 | 91.5 | 87.4 | 79.1 | 68.9 | 57.2 | 40.7 | 21.1 | x0.34 | < x0.2 |
| LMETRIC | 98.4 | 96.6 | 92.7 | 85.6 | 75.2 | 64.8 | 48.3 | 24.0 | x0.44 | x0.34 |
| srtier | 98.0 | 95.4 | 91.5 | 81.9 | 71.0 | 64.9 | 52.8 | 29.3 | x0.42 | x0.31 |
| LMETRIC chat T0 | 98.1 | 94.3 | 84.0 | 64.9 | 39.9 | 22.7 | 10.7 | 3.4 | | |
| LMETRIC api T1 | 98.3 | 97.3 | 95.8 | 93.1 | 87.1 | 78.1 | 59.5 | 30.6 | | |
| LMETRIC code T2 | 99.5 | 97.8 | 96.4 | 94.9 | 91.7 | 87.2 | 71.7 | 35.1 | | |
| srtier chat T0 | 97.0 | 89.7 | 77.6 | 50.4 | 18.3 | 10.6 | 5.7 | 4.1 | | |

- **Final rates:** half the provisional ones, i.e. **0.75 / 1.5 / 0.5 req/s** for
  chat / api / code. LMETRIC's 90 % knee then sits at about x0.88, as in the old mix, and
  the grid x0.5-x1.25 corresponds to x0.25-x0.62 of this sweep.
- **Requests per 10 min run** (seed 3): 1,638 at x1 (459 chat, 902 api, 277 code) and
  2,054 at x1.25.
- **Chat (tier 0) is the binding tier**, as in the old mix. Its TPOT SLO (~50 ms) breaks
  first: LMETRIC's mean TPOT is 45.7 ms at x0.5 of the sweep. Api and code keep >= 93 % there.
- **srtier does not transfer to this workload.** The rule hand-tuned on the old 2-tier mix,
  `P*(BS + 8*N_looser + N_stricter)`, is worse than LMETRIC (chat T0 50 vs 65 % at x0.5).
  With api traffic (tier 1) on every replica, chat's N_looser penalty is high everywhere
  and no longer separates the replicas. A fixed tier-aware formula does not carry over
  between workloads, which is an argument for searching one per workload (SR).
- **Overload regime.** Past x0.8, TTFT explodes for every policy (mean 13-19 s at x1).

### First real run on the trace workloads (job 10651: LOAD + LMETRIC, seeds 3-4, final rates)

Run dir `~/sr_real/runs/20261204-204023-10651`; 10 min windows, 4 x A40, Llama-3.1-8B.
No failed requests. SLOs from the simulator's isolated-latency model (the GPU-fitted
SLOs give +2-4 pp for both policies, same ranking).

| policy | x0.5 | x0.75 | x1 | x1.25 | mean | L@90% | L@95% | TTFT mean | TPOT mean | goodput req/s |
|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 94.2 | 90.6 | 79.2 | 64.8 | 82.2 | x0.76 | < x0.5 | 402 | 47.9 | 1.435 |
| LMETRIC | 98.9 | 96.4 | 87.3 | 70.2 | 88.2 | x0.93 | x0.79 | 338 | 46.2 | 1.564 |

Per tier, LMETRIC (mean of seeds 3-4): chat T0 98.0 / 90.6 / 62.0 / 16.2, api T1 99.3 / 98.9 /
96.9 / 88.6, code T2 99.0 / 97.6 / 96.3 / 94.2 at x0.5 / 0.75 / 1 / 1.25.
(The report of job 10651 labels the tiers code/chat/agent, the old mix's names;
make_report.py now names them per workload family.)

- **The knee is where it was meant to be:** real LMETRIC L@90 = x0.93 (target x0.88).
- **The simulator transfers to the new workloads without refitting.** Sweep 10650
  (calibration real_10619, training windows 0-1) at the same loads (sweep x0.25 / 0.375 /
  0.5 / 0.625, interpolated) vs real (held-out windows 3-4):
  LMETRIC sim 97.5 / 93.7 / 85.6 / 72.6 vs real 98.9 / 96.4 / 87.3 / 70.2;
  LOAD sim 93.1 / 88.4 / 79.1 / 66.0 vs real 94.2 / 90.6 / 79.2 / 64.8 (different windows,
  so only indicative). Chat at x1.25 is the largest miss: sim 31 % vs real 16 %.
- **Headroom for SR is in chat:** at x1 / x1.25 LMETRIC keeps api and code >= 89 % but meets
  chat for only 62 / 16 %. A policy that steers chat away from busy replicas can gain there.
- **Prefix cache:** router predictions match the engines (within one block for >= 99.4 %
  of prompts >= 2k tokens); LMETRIC gets 27-37 % token hits vs LOAD 15-21 %.

Next: `deploy/sim/submit_trace_sr.sh` - calibration on job 10651 (seed 3, from real_10619),
then SR from scratch with fitness on x1 / x1.25 and the GPU run of its winner.

### SR from scratch on the trace workloads (jobs 10653 calibration, 10654 SR, 10655 GPU)

Calibration fitted to job 10651 (seed 3, LOAD + LMETRIC, from real_10619; 2 h 26 min).
SR from scratch on it: fitness = mean SLO% over x1 and x1.25 of windows 0-2,
3 h budget (~155 candidates; 3 h 28 min incl. held-out sims).

**Winner sr#136** (13 nodes; pdiv(a, 0) = 1):

    srnew = add(sub(P, N_same), mul(BS, add(pdiv(P, N_same), mul(BS, BS))))
          = P - N_same + BS * P / N_same + BS^3          (N_same > 0)
          = P + BS + BS^3                                (N_same = 0)

- **BS^3**: a much stronger batch-size balance than LMETRIC's P*BS, i.e. lower TPOT,
  which is what chat (T0) fails on.
- **BS * P / N_same**: LMETRIC's term, discounted on instances that already serve
  requests of the same tier (tier affinity).
- **N_same = 0** removes the P*BS term: an instance without the request's tier looks
  cheap. Is this real behaviour or a pdiv artifact? Answer it with an ablation.
- Its family appeared early: #58 `add(pdiv(P, N_same), mul(BS, BS))` (7 nodes) is
  at +4.2 pp on training vs +4.9 for #136.

Held out (seeds 3-4), SLO % (simulator SLO model):

| policy | x0.5 | x0.75 | x1 | x1.25 | mean | Δ LMETRIC | L@90% | L@95% | chat T0 x1 / x1.25 | goodput req/s |
|---|---|---|---|---|---|---|---|---|---|---|
| sim LMETRIC | 97.5 | 93.6 | 83.4 | 68.2 | 85.7 | - | x0.84 | x0.66 | - | 1.510 |
| sim srnew (sr#136) | 96.3 | 91.8 | 84.9 | 75.1 | 87.0 | +1.3 | x0.81 | x0.57 | - | 1.515 |
| real LOAD | 94.2 | 90.6 | 79.2 | 64.8 | 82.2 | -6.0 | x0.76 | < x0.5 | 40.9 / 10.4 | 1.435 |
| real LMETRIC | 98.9 | 96.4 | 87.3 | 70.2 | 88.2 | - | x0.93 | x0.79 | 62.0 / 16.2 | 1.564 |
| real srnew (sr#136) | 97.3 | 95.1 | 89.5 | 75.9 | 89.4 | **+1.2** | x0.98 | x0.75 | 71.9 / 33.4 | 1.567 |

With the SLOs fitted on the GPUs: LMETRIC 90.2, srnew 91.6 (+1.4); x1.25 73.0 vs 79.4 (+6.4);
L@90 x1.01 vs x1.04.

- **Gains are at high load.** +2.2 pp at x1 and +5.7 pp at x1.25. At x1.25 chat SLO
  doubles (16 -> 33 %) and goodput rises 2.5-5.6 %.
- **It loses at low load.** -1.6 pp at x0.5, -1.3 at x0.75. The fitness only saw x1 / x1.25.
  L@95 drops slightly (x0.79 -> x0.75).
- **Trade-off:** lower TPOT (mean 45.2 vs 46.2 ms, p50 at x1.25 52 vs 59 ms), paid with
  higher TTFT (355 vs 338 ms) and slightly fewer prefix hits (27-35 vs 27-37 %).
- **The simulator predicted the gain correctly.** Held-out Δ vs LMETRIC: sim +1.3 pp,
  real +1.2 pp; at x1.25 sim +6.9, real +5.7. Absolute levels: the sim is ~2.5 pp below
  the real cluster for both policies.
- **Far from the +10 pp goal.** At x0.5 / x0.75 LMETRIC is at 96-99 %, so the mean over
  loads cannot move much. The headroom is chat at x >= 1.
- **DistServe-style goodput (job 10655, simulator SLOs, mean of seeds 3-4).** Highest
  load with >= 90 % / 95 % attainment, interpolated:

  | policy | overall @90% | overall @95% | every tier @90% | every tier @95% |
  |---|---|---|---|---|
  | LOAD | x0.76 | < x0.5 | < x0.5 | < x0.5 |
  | LMETRIC | x0.93 | x0.79 | x0.76 | x0.60 |
  | sr#136 | x0.98 (+5 %) | x0.75 (-5 %) | x0.66 (-13 %) | < x0.5 |

  "Every tier" requires each tier to reach the threshold; chat is always the binding tier.
  sr#136 helps chat at high load (x1.25: 33 vs 16 %) but hurts it at low load (x0.5: 94.7 vs
  98.0 %, x0.75: 87.6 vs 90.6 %). It gains only on the overall-90 % metric.
  The grid x0.5 / 0.75 / 1 / 1.25 is coarse near the knee.
  make_report.py now also prints the SLO-scale variant (tightest scale with >= 90 %) and
  the every-tier variant.

**Calibration 10653 vs real_10619 (job 10651, sim/real):**
- *Latency score:* the new fit is better on both seeds, 0.38 / 0.39 vs 0.74 / 0.82
  (seed 3 fit / seed 4 held out). The old fit underestimates TPOT at x1.25 by ~7 ms.
- *SLO%:* the old fit is closer, |dSLO| 1.8 / 1.8 pp vs 2.4 / 2.1 pp. The new fit is
  2-3 pp pessimistic for both policies, so differences between policies are unaffected.
- *Without calibration:* 2.9 / 3.3 pp off, TPOT 10 ms low at x1.25.

### Screening hand-picked expressions on the GPUs (deploy/trace_candidates.sh)

Each candidate tests one part of sr#136:

| label | expression | tests |
|---|---|---|
| c1 | `P*BS + BS^3` | is the cubic batch penalty alone the gain? |
| c2 | `P*BS/(1+N_same) + BS^3` | c1 + smooth tier affinity (no jump at N_same = 0) |
| c3 | `P + BS^3` | additive, no P*BS product |
| c4 | `P/N_same + BS^2` (SR #58) | the 7-node SR find |
| c5 | `P*BS + N_stricter*BS^2` | looser requests yield: api/code avoid chat-heavy instances; chat (N_stricter = 0) routes as LMETRIC |
| c6 | `P*BS + (BS + N_stricter)*BS^2` | c1 + c5 |

Why c5 / c6: since N_stricter + N_same + N_looser + 1 = BS, the tier-relative counts add
only the stricter/looser split. Their real use is asymmetry: a chat request always sees
N_stricter = 0 and a code request N_looser = 0, so one formula can route the tiers
differently. srtier / avoid push chat *away from* looser tenants, which piles chat onto few
instances (sim held out -2.6 / -2.3 pp). c5 instead makes the looser tiers give way.

- *GPUs:* training window 2 at x1 and x1.25, next to LMETRIC and sr#136 (16 runs, ~4 h).
  Screening on a training window keeps windows 3-4 clean for the final comparison.
- *Simulator, same candidates:* windows 2-4, all four loads. It covers the low loads and
  tells whether the simulator ranks the candidates like the GPUs do.

**Result (job 10656, run `~/sr_real/runs/20261205-103638-10656`, window 2, one run each):**

| policy | x1 | x1.25 | mean | Δ LMETRIC | chat T0 x1 / x1.25 | TTFT mean | goodput req/s | long-prompt cache hit % (x1 / x1.25) |
|---|---|---|---|---|---|---|---|---|
| LMETRIC | 82.4 | 67.6 | 75.0 | - | 52.8 / 18.4 | 373 | 1.737 | 34.7 / 30.6 |
| sr#136 | 83.9 | 64.4 | 74.2 | -0.8 | 58.9 / 18.2 | 409 | 1.627 | 32.0 / 26.9 |
| c1 `P*BS + BS^3` | 81.3 | 66.3 | 73.8 | -1.2 | 48.7 / 15.9 | 379 | 1.695 | 34.3 / 29.9 |
| c2 `P*BS/(1+N_same) + BS^3` | 80.0 | 67.7 | 73.8 | -1.2 | 47.5 / 27.6 | 448 | 1.557 | 31.7 / 29.1 |
| c3 `P + BS^3` | 80.6 | 66.2 | 73.4 | -1.6 | 46.2 / 17.3 | 379 | 1.695 | 33.9 / 29.9 |
| c4 `P/N_same + BS^2` | 81.4 | 55.2 | 68.3 | -6.7 | 59.9 / 19.3 | 691 | 1.415 | 26.2 / 22.0 |
| c5 `P*BS + N_stricter*BS^2` | 83.2 | 66.8 | 75.0 | 0.0 | 54.6 / 16.0 | 376 | 1.722 | 34.1 / 30.2 |
| c6 `P*BS + (BS+N_stricter)*BS^2` | 81.9 | 66.7 | 74.3 | -0.8 | 50.9 / 17.3 | 380 | 1.690 | 34.8 / 29.8 |

- **No candidate beats LMETRIC on window 2.** All are within about 1.5 pp except c4.
  c4 drops P on instances without the request's tier: cache hits fall to 22-26 %, and
  TTFT p99 at x1.25 reaches 19 s.
- **The srnew gain does not hold on window 2.** On windows 3-4 it gained +5.7 pp at x1.25;
  here it loses 3.2 pp at x1.25 (+1.5 at x1). Either its advantage depends on the window,
  or run-to-run noise is several pp. The run-to-run noise of a single GPU run has not been
  measured yet.
- **DistServe SLO scale (job 10655, windows 3-4):** tightest SLO scale with >= 90 %,
  LMETRIC vs srnew: x0.77 / 0.88 / 1.08 / 1.45 vs x0.78 / 0.88 / 1.02 / 1.37 at
  x0.5 / 0.75 / 1 / 1.25. srnew is slightly better at high load only.
- **Reading:** with P, BS and the tier counts on 4 equal instances, the room above LMETRIC
  on this workload looks small (a few pp at most). Chat fails on TPOT (~50 ms SLO, ~1.75x
  isolated), and at x >= 1 every instance's batch is too large for it. Routing can only
  redistribute that load.

## Workload v5: 2 tiers from the Qwen traces (WL_SET=trace2)

Chat (traceA, tier 0, 3x/1.75x, 250 ms) + code (coder, tier 1, 6x/4x, 500 ms); the API app
is dropped. This has the same structure as the ShareGPT + SWE-bench mix, where tier
routing worked on the GPUs (srtier +7.0 pp mean, +12.4 pp at x1-x1.25, job 10632).
With two tiers the tier-relative features become exact tier counts:
- a chat request sees N_stricter = 0 and N_looser = # code requests;
- a code request sees N_looser = 0 and N_stricter = # chat requests.

- *Rates (first guess):* 0.9 / 0.6 req/s, the 3-tier rates x1.2, since API carried
  ~15 % of the output and ~24 % of the prompt tokens. Seed 3 at x1: 539 chat + 349 code
  requests; median SLO chat 250 / 50 ms, code 1,303 / 116 ms.
- *Hand-picked candidate:* srtier `P*(BS + 8*N_looser + N_stricter)`. Chat requests avoid
  instances with code; code requests are routed almost as by LMETRIC. It is the 2-tier
  design that won on the GPUs before.
- *Plan:*
  1. Load sweep (lmetric / load / srtier), then rescale so LMETRIC's 90 % knee is at ~x0.9.
  2. GPU LOAD / LMETRIC / srtier on windows 3-4, plus SR from scratch on windows 0-2.
  3. GPU run of the SR winner.

### Load sweep trace2 (job 10657; rates 0.9 / 0.6, calibration 10653, windows 0-1)

| policy | x0.4 | x0.6 | x0.8 | x1 | x1.2 | x1.4 | x1.6 | x2 | L@90% | L@95% |
|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 87.9 | 85.9 | 76.3 | 58.1 | 46.0 | 34.4 | 26.6 | 11.9 | < x0.4 | < x0.4 |
| LMETRIC | 97.7 | 94.6 | 86.3 | 66.4 | 52.5 | 42.9 | 34.1 | 14.4 | x0.71 | x0.57 |
| srtier | 96.7 | 86.0 | 78.7 | 53.5 | 53.2 | 46.0 | 36.8 | 14.0 | x0.53 | x0.43 |
| LMETRIC chat T0 | 97.6 | 92.6 | 79.9 | 48.7 | 27.2 | 14.5 | 10.3 | 1.9 | | |
| srtier chat T0 | 95.2 | 78.5 | 67.0 | 26.4 | 27.7 | 19.3 | 17.6 | 2.7 | | |

- **Rates:** 0.75 / 0.5 req/s, the 3-tier chat and code rates. LMETRIC's simulated knee is
  then at ~x0.85 (sim ~10 % below the GPUs on the 3-tier traces). About 720 requests per
  10 min at x1.
- **srtier loses here, unlike on the old mix.** It pushes chat away from code. Chat is
  ~60 % of the requests here (it was the minority in ShareGPT + SWE-bench), so chat piles
  onto few instances and its TPOT breaks (chat T0 26 vs 49 % at x1). Moving the minority
  tier works; moving the majority does not. The references that make code move instead
  (mixsym, c5, c6) are in the SR held-out set.
- **Next:** `deploy/submit_trace2.sh` - GPU LOAD + LMETRIC on windows 3-4, and in parallel
  SR from scratch on the simulator.

### SR on trace2, intermediate leaderboard (training windows 0-2, all 9 workloads)

| expression | fit % | Δ LMETRIC |
|---|---|---|
| #38 `P + BS + N_looser` | 83.3 | +4.2 |
| #45 `P + BS` | 80.6 | +1.5 |
| LMETRIC `P*BS` | 79.1 | - |
| LOAD | 68.3 | -10.7 |

#38 is the same rule the unseeded search found on mix3 (run 6). Its gain is at x1.25 of
windows 0-1 (+12.5 / +15.9 pp), the workloads it was selected on. On the 6 workloads
not used for its selection it is +1.7 pp. The tier-free part (P + BS) gives +1.5 here vs
+7.7 on the old mix.

### Why the traces leave less room than the old mix (window 3, x1)

| | old mix (ShareGPT + SWE-bench) | trace2 (Qwen chat + code) |
|---|---|---|
| arrival window | 120 s | 600 s |
| requests strict / loose | 27 % chat / 73 % agent | 62 % chat / 38 % code |
| strict tier mean prompt / output | 838 / 654 | 2,630 / 415 |
| loose tier mean prompt / output | 5,323 / 158 | 5,696 / 848 |
| prompt/output ratio, loose over strict | 26x | 1.1x |
| strict tier's share of prompt tokens | 5 % | 43 % |
| prefix reuse in the strict tier | none (ids remapped) | multi-turn sessions + shared system prompt |
| arrivals, var/mean of 10 s counts | 0.85 / 0.85 | 0.93 / 0.65 |

- Arrivals are near-Poisson in both workloads, so burstiness does not explain the gap.
- The old agents were prefill-heavy (short outputs), so the interference was asymmetric:
  agent prefill chunks broke chat's TPOT, and keeping chat away removed it. Coder requests
  decode as long as chat, so moving chat only moves the same interference.
- Chat is the majority now, so pushing it away piles it up (srtier, sweep 10657).
- Chat now has prefix reuse, so moving it costs re-prefills: tier separation and cache
  affinity pull in opposite directions.
- The 62 % chat share was inherited from the first-guess 3-tier rates, not chosen. The
  trace itself has about 1 : 1 chat : code requests.

Hypothesis: the tier features pay off when (1) the loose tier is much more prefill-heavy
than the strict one, (2) the strict tier is a minority (fits on 1-2 of 4 instances),
(3) G/T >= 2, and (4) the strict tier is cache-light and the loose tier cache-sticky.

### Regime grid (`deploy/sim/submit_regime_grid.sh`, `scripts/regime_grid.py`)

Tests (1) and (2) in the calibrated simulator. Chat (tier 0) plus one loose app (tier 1,
always 6x / 4x, 500 ms): code (prompt/output ~1.3x chat's) or API traceB (~2x), times
chat share 25 / 50 / 62 %. Each regime is run at its own LMETRIC 90 % knee (window 0,
x2 bracketing). Then LMETRIC, P+BS, P+BS+N_looser and srtier on windows 0-1 at
x0.6-x1.7 of the knee. Report: gain of P+BS over LMETRIC (tier-free) and of the best
tier rule over P+BS, as L@90 and as mean SLO % at loads >= the knee.
Even chat + API reaches only ~2x asymmetry; the old mix (26x) stays the high-asymmetry
anchor point.

### SR on trace2, final (job 10659; 4 h, from scratch, calibration 10653)

Winner sr#180 (training 85.2 vs LMETRIC 79.0, +6.2):

    add(add(add(N_stricter, P), add(add(N_looser, BS), N_stricter)), P)
      = 2P + BS + N_looser + 2*N_stricter  ~  P + BS/2 + N_looser/2 + N_stricter

A chat request (N_stricter = 0) avoids code instances only weakly (N_looser/2). A code
request (N_looser = 0) avoids chat-heavy instances twice as strongly (N_stricter). The
looser tier gives way, which matches the lesson from sweep 10657. The search found this
asymmetry itself; none of the hand-written rules has it.

Held out (simulator, windows 3-4, loads x0.5-x1.25, mean of 2 windows):

| policy | SLO % | Δ LMETRIC | x1.25 w3 / w4 | chat T0 / code T1 | L@90 | L@95 | TTFT / TPOT ms |
|---|---|---|---|---|---|---|---|
| LMETRIC | 85.7 | - | 61.5 / 65.0 | 78.1 / 96.9 | x0.91 | x0.76 | 492 / 43.5 |
| LOAD | 75.2 | -10.5 | 49.5 / 51.6 | 65.5 / 89.9 | < x0.5 | < x0.5 | 583 / 45.0 |
| P + BS | 86.0 | +0.3 | 63.9 / 66.4 | 78.8 / 96.5 | x0.90 | x0.65 | 510 / 44.6 |
| srtier | 72.6 | -13.1 | 49.8 / 61.1 | 56.1 / 97.4 | x0.61 | < x0.5 | 544 / 47.7 |
| avoid | 72.9 | -12.7 | 45.3 / 51.6 | 56.6 / 97.4 | x0.68 | x0.53 | 537 / 47.3 |
| mixsym | 88.2 | +2.6 | 64.7 / 80.5 | 82.8 / 96.3 | x0.92 | x0.75 | 506 / 44.0 |
| c5 / c6 | 85.4 | -0.3 | 58.2 / 65.6 | 77.5 / 97.1 | x0.89 | x0.76 | 499 / 43.5 |
| sr136 (3-tier winner) | 87.7 | +2.1 | 72.2 / 79.5 | 82.3 / 95.7 | x0.86 | x0.59 | 531 / 44.7 |
| **sr#180 (winner)** | **89.1** | **+3.5** | **77.8 / 75.0** | **85.3** / 94.8 | x0.92 | x0.73 | 520 / 45.5 |
| sr#172 | 89.5 | +3.9 | 78.0 / 74.5 | 85.1 / 96.1 | x0.95 | x0.76 | 509 / 45.0 |
| sr#148 | 87.9 | +2.2 | 75.9 / 62.4 | 81.9 / 96.6 | x1.00 | x0.73 | 507 / 45.0 |

- **The gain comes from the tier features.** The tier-free P + BS is level with
  LMETRIC (+0.3); the SR rules are +3.5 to +3.9. On the old mix P + BS alone gave +7.7,
  so this ablation is cleaner here.
- **The gain is at high load.** x1.25: +16.3 / +10.0 pp (windows 3 / 4); x1: +2.1 / -0.4;
  x0.5-x0.75: within ±1. Chat gains 7 pp, code loses 2 pp (still 95 %).
- **DistServe L@90 barely moves** (x0.91 -> x0.92-0.95; L@95 unchanged). All policies are
  still close where the 90 % crossing lies (x0.9-1.0).
- GPU run of sr#180 (srnew) and mixsym (hand, the best hand-written rule on this table):
  job 10660, below.

### trace2 on the GPUs (jobs 10658 + 10660, 4x A40, windows 3-4, one run each)

LOAD and LMETRIC are from 10658; srnew = sr#180 and hand = mixsym
`mul(P, add(BS, mul(4, add(N_stricter, N_looser))))` are from 10660.

| policy | SLO % | Δ LMETRIC | x0.5 | x0.75 | x1 | x1.25 | mean x1-x1.25 | L@90 | L@95 | chat T0 / code T1 (x1.25) | TTFT / TPOT ms | goodput req/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LOAD | 74.6 | -11.0 | 90.4 | 83.9 | 73.4 | 50.5 | 62.0 | x0.52 | < x0.5 | 24.4 / 89.1 | 605 / 45.5 | 0.582 |
| LMETRIC | 85.5 | - | 98.1 | 95.4 | 85.9 | 62.7 | 74.3 | x0.89 | x0.76 | 40.1 / 96.1 | 504 / 44.0 | 0.686 |
| **sr#180** | **87.5** | **+2.0** | 98.5 | 97.3 | 86.7 | 67.4 | **77.1 (+2.8)** | x0.92 | x0.81 | 47.6 / 96.8 | 494 / 43.9 | **0.700 (+2.0 %)** |
| mixsym | 86.4 | +0.9 | 98.5 | 96.0 | 81.4 | 69.9 | 75.7 (+1.4) | x0.85 | x0.77 | 53.5 / 94.5 | 515 / 44.3 | 0.690 |

- **sr#180 beats LMETRIC on the GPUs, but only modestly.**
  - Mean +2.0 pp; above the knee +2.8 pp; x1.25 +4.7 pp.
  - L@90 x0.92 vs x0.89 (+3 %), L@95 x0.81 vs x0.76 (+7 %); goodput +2 %.
  - TTFT 2 % lower, TPOT equal.
  - It wins 6 of 8 workloads, ties 1 and loses 1 (x1 window 4: -3.2).
  - That is far from the +10 pp target.
- **The simulator ranks the policies correctly, but it overstates sr#180's high-load gain.**

  | policy | sim x1.25 (w3 / w4) | GPU x1.25 (w3 / w4) | sim mean | GPU mean |
  |---|---|---|---|---|
  | LMETRIC | 61.5 / 65.0 | 61.7 / 63.7 | 85.7 | 85.5 |
  | mixsym | 64.7 / 80.5 | 62.3 / 77.4 | 88.2 | 86.4 |
  | sr#180 | 77.8 / 75.0 | 64.5 / 70.3 | 89.1 | 87.5 |

  - LMETRIC matches within ~1 pp, and mixsym within ~3 pp, keeping its per-window pattern.
  - sr#180 is 13 / 5 pp too high at x1.25: the simulated gain of +13 pp shrinks to +4.7 on the GPUs.
  - This is the same direction as sr#351 on the 3-tier traces: the rule the search optimized against the simulator is the one the simulator flatters most.
  - Remedy: refit the calibration on 10658 + 10660, which covers 4 policies including sr#180 itself, before the next search.
- **Noise is not measured.** Per-workload deltas swing by ±5 pp between windows, e.g. x1: +4.8 / -3.2, and mixsym x1.25: +0.5 / +13.7. Each GPU number is a single run. A repeat of LMETRIC + sr#180 at x1 / x1.25 is needed before claiming the +2.0.

### Regime grid result (job 10661, calibrated simulator, windows 0-1)

Each regime at its own LMETRIC 90 % knee; loads x0.6-x1.7 of the knee; pbsnl = SR #38
`P + BS + N_looser` (the grid was set up before #180 existed). Gains: L@90 (relative) and
mean SLO pp over loads >= the knee. Two windows, one run each: differences under ~2-3 pp
are noise (e.g. code50: P + BS 93.4 % at x0.8 but 95.4 % at x1).

| regime | chat share | asymmetry | knee req/s | P+BS vs LMETRIC | best tier rule vs P+BS | best vs LMETRIC |
|---|---|---|---|---|---|---|
| chat + code | 31 % | 1.2x | 0.78 | +11 % / +2.2 | srtier +3 % / +1.3 | +14 % / +3.5 |
| chat + code | 53 % | 1.3x | 0.81 | +7 % / +4.5 | pbsnl +1 % / +1.1 | +8 % / +5.6 |
| chat + code | 63 % | 1.3x | 1.10 | -9 % / +1.8 | pbsnl +17 % / +6.0 | +6 % / +7.8 |
| chat + API | 26 % | 2.2x | 5.10 | -5 % / -1.5 | pbsnl -6 % / -0.3 | -10 % / -1.7 |
| chat + API | 50 % | 2.2x | 2.83 | -11 % / -3.0 | pbsnl -2 % / -0.2 | -13 % / -3.2 |
| chat + API | 62 % | 2.1x | 2.66 | -18 % / -3.1 | pbsnl -3 % / -0.3 | -20 % / -3.2 |

- **The hypothesis is mostly wrong.**
  - *Asymmetry:* chat + API is more prefill-heavy (2.2x) than chat + code, yet there
    LMETRIC wins and no rule beats it. The prompt/output ratio is the wrong measure.
    API prompts are short (~900 tokens, 80 output), so their prefill chunks barely slow
    chat's decodes. The old agents sent 5,300-token prompts. API traffic is also spread over every instance
    (2,300 requests at api25), so chat cannot find an API-free instance. srtier drops
    chat from 80 % to 54 % at api25 x1, as on the 3-tier traces.
  - *Minority strict tier:* with code, the tier features add most at 63 % chat (+6.0 pp
    over P + BS) and little at 31 % (+1.3). This is the opposite of hypothesis (2).
- **No fixed rule wins everywhere.** The best rule is srtier at code31, pbsnl at code53 /
  code63, and LMETRIC with API. srtier is best at code31 and worst at code63 (-7 pp vs
  LMETRIC). This supports searching a rule per workload rather than proposing one formula.
- **Additive rules cost a little at low load.** P + BS and pbsnl are 1-4 pp below LMETRIC at
  x0.6-x0.8 in several regimes, and their L@95 is lower. They gain above the knee.
- **trace2 (62 % chat + code) is the Qwen regime where the tier features help most**, so
  the current setting stays.

### Capped-code test (job 10662, calibrated simulator, windows 0-1)

The same chat + code workloads, but with code outputs capped at 150 tokens. Prompts,
arrivals and think times are unchanged. The capped code tier has mean output ~130 and
prompt/output ~44, so the asymmetry is 8-9x (old mix 26x, uncapped 1.3x). Each regime
runs at its own LMETRIC knee.

| regime | chat % | asym | knee req/s | P+BS vs LMETRIC | best tier rule vs P+BS | best vs LMETRIC |
|---|---|---|---|---|---|---|
| code25 | 31 % | 1.2x | 0.78 | +11 % / +2.2 | srtier +3 % / +1.3 | +14 % / +3.5 |
| code62 | 63 % | 1.3x | 1.10 | -9 % / +1.8 | sr180 +16 % / +6.6 | +5 % / +8.4 |
| codecap25 | 30 % | 8.2x | 1.48 | +2 % / +0.1 | srtier +4 % / +1.0 | +6 % / +1.1 |
| codecap62 | 63 % | 8.9x | 1.44 | -8 % / -2.8 | srtier +6 % / +3.2 | -2 % / +0.4 |

(The first value in each gain is L@90 relative; the second is mean SLO pp over loads >= the knee.)

- **The simulator is deterministic.** code25 and code62 reproduce job 10661's code31 /
  code63 exactly (the shares are labelled by setting vs by request count). The new
  policy sr180 is the best rule at code62: +8.4 pp above the knee vs LMETRIC.
- **The decode-heavy loose tier is not what made the old mix work.**
  - Capping code outputs makes the workload easier. LMETRIC's knee rises from 0.78 / 1.10 to 1.48 / 1.44 req/s.
  - All policies converge: the best rule is only +1.1 / +0.4 pp over LMETRIC, compared with +3.5 / +8.4 uncapped.
  - Short code requests leave the instances quickly, so there is little sustained interference for routing to avoid.
  - At 8-9x asymmetry the tier gain is smaller, not larger. Asymmetry alone does not predict the gain (as with API in 10661).
- **The remaining differences from the old mix are on the strict side.**
  - ShareGPT chat had 838-token prompts, no prefix reuse, and 5 % of the prompt tokens. Qwen chat has 2,000-2,600-token multi-turn prompts with reuse.
  - The old mix also had a 120 s arrival window, compared with 600 s.
  - With a cache-light, decode-only strict tier, isolating it removes all of its interference. With Qwen chat, the strict tier also brings its own prefill load and cache affinity.
  - Not tested yet.
- **No fixed rule wins** (again): srtier is best on codecap25 / codecap62 / code25,
  and sr180 / pbsnl on code62, where srtier is the worst.

## Back to ShareGPT + SWE-bench: regime grid on the old mix (`deploy/sim/submit_mix_grid.sh`)

Decision: the old mix becomes the main workload again. trace2 stays as the realistic
workload where LMETRIC is near the best achievable.

Grid: chat share of the requests 25 % (= the old mix) / 50 % / 60 % x arrival window 120 s
(= the old mix) / 300 s / 600 s.
- Each regime runs at its own LMETRIC 90 % knee (seed 3), then x0.6-x1.4 of it.
- Policies: LOAD, LMETRIC, P+BS, avoid, mixsym, srtier, sr#351, sr#180.
- Calibration: real_10619.
- Seeds: held-out seeds 3-4; 600 s uses seed 3 only (5x the requests per run).
- Check: the 120 s / 25 % workloads are byte-identical to the old mix-L*-s* files.

### Result (jobs 10663: 120 / 300 s, seeds 3-4; 10664: 600 s, seed 3; ~1.5 h each)

Mean SLO % over loads x1-x1.4 of each regime's LMETRIC knee (the region where routing
matters). L@90 is relative to the knee:

| regime | knee req/s | LOAD | LMETRIC | P+BS | srtier | best rule | best − LMETRIC | L@90 LMETRIC → best |
|---|---|---|---|---|---|---|---|---|
| 120 s, 25 % chat (old mix) | 5.74 | 70.6 | 88.4 | 96.1 | 98.2 | avoid 98.7 | **+10.3** | x1.13 → ≥ x1.4 |
| 120 s, 50 % | 4.64 | 62.9 | 79.0 | 86.2 | 86.7 | sr351 / sr180 91.0 | **+12.0** | x1.05 → x1.26 |
| 120 s, 60 % (71 % actual) | 4.48 | 55.7 | 71.5 | 80.4 | 70.2 | P+BS 80.4 | +8.9 | x0.99 → x1.16 |
| 300 s, 25 % | 4.98 | 56.6 | 83.7 | 88.1 | 93.2 | srtier 93.2 | +9.5 | x0.96 → x1.31 |
| 300 s, 50 % | 2.82 | 80.8 | 96.3 | 95.0 | 99.2 | srtier 99.2 | +2.9 * | ≥ x1.4 |
| 300 s, 60 % | 3.37 | 64.4 | 82.6 | 89.0 | 95.0 | avoid 95.4 | **+12.8** | x1.10 → x1.37 |
| 600 s, 25 % | 3.94 | 53.2 | 83.5 | 92.0 | 91.0 | sr351 92.7 | +9.2 | x1.02 → x1.29 |
| 600 s, 50 % | 2.64 | 73.8 | 93.9 | 95.5 | 98.6 | srtier 98.6 | +4.7 * | x1.32 → ≥ x1.4 |
| 600 s, 60 % | 2.45 | 78.9 | 95.7 | 93.7 | 99.4 | avoid 99.5 | +3.8 * | x1.36 → ≥ x1.4 |

\* The knee was estimated too low: LMETRIC is still ≥ 87 % at x1.4, so the grid does not reach the
overload region. At x1.4, avoid / srtier are 99 % vs LMETRIC 88 % (600 s, 60 %). Cause: the
knee search interpolated once over a x2 bracket. The SLO curve is flat and then falls off a
cliff, so the interpolation put the knee too early. Fixed by bisection; see the larger-pool
section below.

- **The old mix's gain is not a warm-up effect.** Over 10-minute steady state, the best rule is +9.2 pp
  above the knee and L@90 is +26 % (25 % chat). srtier is +7.5 pp; at 300 s it is +9.5 pp and L@90 +36 %.
- **The short window overstated capacity, not the gain.** LMETRIC's knee drops with the window:
  - 25 % chat: 5.74 → 4.98 → 3.94 req/s (-31 %);
  - 50 % / 60 % chat: -43 % / -45 %.

  In steady state the cluster holds the agent load of ~45 concurrent sessions. The old x1
  (8 req/s) is about 2x the steady-state knee.
- **The tier features matter most when chat is not a small minority.**
  - At 25 % chat the tier-free P+BS already gives most of the gain (600 s: +8.5 of +9.2).
  - At 60 % chat P+BS is level with or below LMETRIC, and the tier rules add +6 pp over it (300 s: avoid 95.4 vs P+BS 89.0).
  - This matches the trace2 grid, where the tier gain was largest at 63 % chat.
- **No rule wins everywhere.**
  - avoid / srtier / sr351 / sr180 / P+BS each top at least one regime.
  - srtier is within ~2 pp of the best in 7 of 9 regimes. It collapses only at 120 s / 71 % chat (64 % at x1.2 vs sr351 89 %), where chat avoiding agents piles up chat.
  - The from-scratch sr351 is within ~3 pp of the best everywhere. However, on the GPUs it gained only +2.6 (the simulator overrates P-heavy rules).
- The workloads of the 120 s / 60 % regime are small: 14 agent sessions, and the drawn sessions were short, so the actual chat share is 71 %.
- **Paper setting candidate:** 600 s windows (steady state) at 25 % and 60 % chat. One regime where P+BS
  carries the gain and one where the tier features are needed.

### Larger chat pool: 4,000 ShareGPT requests instead of 300 (jobs 10665 / 10666)

Same grid, same seeds and loads; only the chat pool changes.
- Pool: `scripts/make_sharegpt_pool.py`, with the same source, tokenizer, seed and filters as the old pool.
  The old 300 requests are verbatim the first 300 of the new pool (checked).
- The longest window (600 s, 60 % chat, x1.4) draws ~1,250 chat requests. That is no clones,
  instead of ~4 clones per request with the old pool.
- The agent pool is still the 50 SWE-bench sessions.

Mean SLO % over x1-x1.4 of each regime's knee. The policy columns are for the 4000 pool; the last two
columns give best − LMETRIC for both pools:

| regime | knee req/s (old → new) | LMETRIC | P+BS | srtier | best rule | best − LMETRIC 300 pool | 4000 pool |
|---|---|---|---|---|---|---|---|
| 120 s, 25 % (old mix) | 5.74 → 5.79 | 87.6 | 93.8 | 98.3 | srtier 98.3 | +10.3 | **+10.7** |
| 120 s, 50 % | 4.64 → 4.59 | 76.8 | 87.7 | 84.3 | P+BS 87.7 (sr180 87.1) | +12.0 | **+10.9** |
| 120 s, 60 % (71 % actual) | 4.48 → 4.45 | 63.4 | 67.2 | 58.8 | P+BS 67.2 | +8.9 | +3.8 |
| 300 s, 25 % | 4.98 → 4.84 | 83.7 | 88.4 | 89.5 | srtier 89.5 | +9.5 | +5.8 |
| 300 s, 50 % | 2.82 → 2.64 | 97.2 | 96.8 | 99.2 | avoid 99.5 | +2.9 * | +2.3 * |
| 300 s, 60 % | 3.37 → 2.98 | 85.0 | 91.5 | 96.5 | avoid / mixsym 97.3 | +12.8 | **+12.3** |
| 600 s, 25 % | 3.94 → 3.79 | 84.6 | 92.1 | 92.3 | sr351 93.0 | +9.2 | +8.4 |
| 600 s, 50 % | 2.64 → 2.54 | 96.7 | 94.9 | 99.1 | avoid 99.4 | +4.7 * | +2.7 * |
| 600 s, 60 % | 2.45 → 2.41 | 93.5 | 94.4 | 99.3 | srtier 99.3 | +3.8 * | +5.8 * |

\* The knee is still too low; LMETRIC is ≥ 91 % at x1.2. The knee curve is not even monotone:
300 s at 50 % chat (2.64) comes out below 300 s at 60 % chat (2.98).

- **The pool size barely matters.**
  - Knees are within ~4 % (one outlier: 300 s / 60 %, -12 %).
  - In 6 of 9 regimes the gain moves by ≤ 2 pp.
  - The headline regimes hold at about +10 pp: the old mix 120 s / 25 % (+10.7), 120 s / 50 % (+10.9), 300 s / 60 % (+12.3).
  - Steady state, 600 s / 25 %: +8.4.
  - So the gain is not an artefact of replaying 300 requests.
- **Two regimes shrank:**
  - 300 s / 25 %: +9.5 → +5.8. LMETRIC is unchanged (83.7); srtier drops 93.2 → 89.5.
  - 120 s / 60 %: +8.9 → +3.8. Only ~9 agent sessions, and everything is < 65 % at x1.2, so this regime is mostly overload.
  - Seed noise (2 seeds) has not been measured. A 3-4 pp shift is within what one swapped seed can do.
- **Rule ranking unchanged.**
  - srtier is again within ~2 pp of the best in 7 of 9 regimes. It fails in the two 120 s regimes with ≥ 50 % chat, where P+BS / sr180 are better.
  - avoid (= srtier's N_looser penalty without N_same) is best or tied wherever chat is ≥ 50 % and the window is ≥ 300 s.
- **Fix for the starred regimes:** `regime_grid.py` now bisects the knee bracket (log load)
  until it is within x1.1 (`--knee-tol`), instead of one interpolation over a x2 bracket.
  - On a synthetic cliff at x0.42, the bisection finds x0.42; the old interpolation would have given ~x0.33.
  - Next run: resume 10665 / 10666 at x0.5 / 0.75 / 1 / 1.25 / 1.5, seeds 3-4 for all windows.
  - Knees are recomputed and the bracket simulations are reused.

### Bisected knees, 4000 pool, seeds 3-4 everywhere (10665 / 10666 resumed)

- The knees are now consistent:
  - LMETRIC is 85-95 % at x1 in every regime.
  - Knees are monotone in the chat share.
  - The 50 / 60 % long-window knees rose 28-37 % (e.g. 600 s / 60 %: 2.41 → 3.29 req/s).
- x1.5 is deep overload: every policy is ≤ 62 % at 50-60 % chat, so it dilutes `mean>=1`.
- The operating range is therefore x1-x1.25. The table shows mean SLO % over x1 and x1.25, as pp vs LMETRIC:

| regime | knee req/s | LMETRIC | P+BS | avoid | srtier | sr351 | best | L@90 LMETRIC → srtier |
|---|---|---|---|---|---|---|---|---|
| 120 s, 25 % (old mix) | 6.43 | 87.8 | +6.4 | +7.1 | **+10.4** | +9.1 | srtier +10.4 | x1.07 → x1.41 (+32 %) |
| 120 s, 50 % | 5.21 | 71.5 | +10.7 | +6.7 | +6.0 | +10.0 | sr180 +11.0 | x0.91 → x1.05 |
| 120 s, 60 % (66 % actual) | 4.78 | 65.6 | +8.4 | -0.6 | **-5.8** | +5.4 | P+BS +8.4 | x0.88 → x0.83 |
| 300 s, 25 % | 4.82 | 85.8 | +6.2 | +7.7 | **+10.4** | +8.6 | srtier +10.4 | x0.98 → x1.30 (+33 %) |
| 300 s, 50 % | 3.39 | 85.7 | +4.9 | +13.4 | **+13.2** | +11.8 | avoid +13.4 | x1.06 → ≥ x1.5 (≥ +42 %) |
| 300 s, 60 % | 3.46 | 77.8 | +11.3 | +13.4 | **+12.4** | +12.1 | avoid +13.4 | x1.04 → x1.13 |
| 600 s, 25 % | 3.87 | 86.8 | +6.8 | +3.3 | +5.3 | +7.6 | sr351 +7.6 | x1.03 → x1.17 |
| 600 s, 50 % | 3.47 | 76.8 | +10.5 | +9.8 | **+12.2** | +15.1 | sr351 +15.1 | x0.98 → x1.10 |
| 600 s, 60 % | 3.29 | 75.1 | +12.2 | +16.6 | **+18.6** | +17.5 | srtier +18.6 | x1.01 → x1.21 (+20 %) |
| **mean of 9** | | | +8.6 | +8.6 | +9.2 | +10.8 | | |

- **The +10 pp target holds in steady state.**
  - The best rule is ≥ +10 pp in 7 of 9 regimes; srtier alone in 6 of 9.
  - In steady state with ≥ 50 % chat (600 s): +12 to +19 pp.
  - With the wrong (too low) knees, these regimes had looked like +3 to +6.
- **The tier-free P+BS carries much of the gain** (+8.6 mean). The tier rules add most where agents and chat
  compete for the same replicas at moderate chat shares: srtier over P+BS is +8.3 (300 s / 50 %) and +6.4 (600 s / 60 %).
  The tier-aware penalty is not the whole story; the paper must show P+BS as an ablation.
- **srtier's failure case:** 120 s with ≥ 50 % chat (-5.8 at 66 % chat). Its N_looser penalty piles chat onto the few
  agent-free replicas while agents are still ramping up. sr351 / sr180 (P-heavy) do not fail there.
- **sr351 has the best mean (+10.8) and no failure, but this is the simulator.** On the GPUs (10632) the simulator
  overrated sr351 by 4-6.5 pp at x1-x1.25 (GPU: +2.6 mean vs srtier +7.0). sr351's lead here is within that bias.
  A GPU run on a 600 s regime decides it.
- Simulator only (calibration real_10619); 2 seeds; noise not yet measured.

### Paper runs (`deploy/sim/submit_paper.sh`)

- **Regimes:** w600c25 and w600c60 at x1 / x1.25 of their knee (`scripts/make_paper_workloads.py`).
- **Content split** (`make_mixed_workload.py --split`, a fixed hash of the id):
  - 30 % of the ShareGPT conversations (by `conv_id`) and of the SWE-bench sessions (by `session_id`) are test-only.
  - Seeds 0-2 use the train content; seeds 3-4 use the test content.
  - In a local test, train and test share no agent session. A handful of chat requests share their first 20 tokens with a test request (ShareGPT has duplicate openings).
- **CPU job (SR search):**
  - Train seeds 0-2 of both regimes, LMETRIC warm start + random trees.
  - Generic operators only; no hand-written tier terms in the population.
  - Held-out evaluation on seeds 3-4 in the simulator.
- **GPU jobs:**
  - One per regime: LMETRIC, P+BS, srtier, sr351 on seeds 3-4.
  - Then the SR winner (srnew) on the same workloads.

### Known weaknesses of the two datasets (to fix or state in the paper)

| issue | detail | consequence | fix |
|---|---|---|---|
| tiny pools | 300 ShareGPT requests, 50 SWE-bench sessions (765 calls). At x1 a 120 s window uses 240 / 300 chat and 48 / 50 sessions | every seed replays nearly the same requests; seeds differ only in arrival times and start offset. "Held-out" seeds 3-4 are held out in time, not in content. SR selected on seeds 0-2 sees the test requests | disjoint train / test pools (split by conversation / session); larger ShareGPT pool (generator exists; 1000s of requests) |
| short window | 120 s. An agent session lasts ~15 calls x ~7 s ≈ 110 s, so agent concurrency (Little: 0.4/s x 110 s ≈ 44) only reaches steady state at the end of the window, followed by an agents-only drain | the old results measure a ramp-up transient; chat sees fewer agents than in steady state | 300 / 600 s windows (this grid) |
| cloning | longer windows / higher shares cycle the pools (600 s at 60 % chat: ~8 clones per chat request); clones get remapped ids (no fake cache hits) | effectively bootstrap resampling of 300 / 50 items; lengths repeat | larger pools |
| truncated agents | 6-20 calls per session, 19 / 50 sessions hit the 20-call cap; final context mean 8.2k, max 21.6k. Real SWE-agent runs take 30-100+ turns, 30-100k contexts | shorter, lighter agents than in practice | state it; or a longer agent trace |
| tool times | mean 0.19 s, median 0.11 s between calls | near back-to-back calls: maximal cache stickiness and interference; real tool runs (tests, installs) take seconds | tool-time x10 variant |
| model mismatch | SWE-bench sessions recorded with Qwen3-30B-A3B (Qwen tokenizer), served by Llama-3.1-8B; ShareGPT outputs from Llama-3.1-8B (cap 1,024) | lengths come from another model's tokenizer; on the GPUs, agent turns re-prefill their predecessor's output | state it |
| arrivals | Poisson at a fixed rate for both apps | no burstiness or diurnal pattern (the Qwen traces have both) | state it; trace2 covers real arrivals |
| SLOs | k x isolated latency, chat TPOT 1.75x (~50 ms), chosen by us | the gap depends on k (k = 2.0: LMETRIC already 97 % at x1) | k sweep by rescoring the CSVs |
| strict share | 25-27 % chat was a choice | gains may depend on it | this grid |

## Paper stage 1: real baselines at 25 / 50 % strict share (jobs 10675-10678, 2026-12-07/08)

Setup:
- 4x A40, Llama-3.1-8B (unsloth mirror, same weights), blitz-router.
- Paper workloads w600c25 / w600c50 (600 s window, held-out content).
- Loads relative to the simulator knee: 25 % x0.484 = 3.87 req/s, 50 % x0.434 = 3.47 req/s.
- Seeds 3 + 4 at x1 / x1.25 (base jobs), seed 3 at x0.75 / x1.5 (sweep jobs).
- PolyServe:
  - latency model profiled on the A40s: TTFT R^2 0.85 (MAE 520 ms), TPOT R^2 0.99;
  - SLO scale tuned on training seed 0: 0.6 at 25 %, 0.8 at 50 %.
- 0 failed requests.

SLO attainment, mean over x1 / x1.25 and seeds 3-4 (the paper's Table 4 metric):

| share | LOAD | LMETRIC | PolyServe |
|---|---|---|---|
| 25 % | 58.2 | **85.5** | 77.2 |
| 50 % | 52.1 | 73.4 | **83.7** |

By load. x0.75 / x1.5 are seed 3 only; x1 / x1.25 are the mean of seeds 3 and 4. L@90 / L@95 are interpolated over all four loads:

| share | policy | x0.75 | x1 | x1.25 | x1.5 | L@90 | L@95 | chat tier L@90 |
|---|---|---|---|---|---|---|---|---|
| 25 % | LOAD | 81.3 | 68.0 | 48.4 | 29.5 | <x0.75 | <x0.75 | <x0.75 |
| 25 % | LMETRIC | 99.2 | 90.2 | 80.8 | 76.1 | x1.00 | x0.87 | x0.81 |
| 25 % | PolyServe | 94.6 | 82.7 | 71.8 | 53.7 | x0.85 | <x0.75 | x0.78 |
| 50 % | LOAD | 89.0 | 58.2 | 46.0 | 31.9 | <x0.75 | <x0.75 | x0.76 |
| 50 % | LMETRIC | 99.5 | 86.6 | 60.2 | 55.2 | x0.93 | x0.84 | x0.85 |
| 50 % | PolyServe | 97.0 | 96.0 | 71.3 | 49.0 | x1.06 | x1.01 | x1.03 |

Findings:
- **The simulator knee holds on the GPUs.** LMETRIC at x1 is 90.1 % at 25 % (target 90) and 86.6 % at 50 %.
  - Seed variance at 50 % x1 is large: 90.5 (s3) vs 82.7 (s4).
- **The chat tier is always the binding tier.** LMETRIC keeps agents at 99 % at every load, while chat falls to 63-74 % at x1 and 18-31 % at x1.25.
  - This is the gap a tier-aware score can close.
- **PolyServe (tier-aware) beats LMETRIC by +10.3 pp at 50 %** (chat 96 % vs 74 % at x1). It **loses by 8.3 pp at 25 %**, and loses at x0.75 and x1.5 at both shares.
  - Tier awareness pays on real hardware, but PolyServe's gain depends on the share and the load.
- **Consequence for the paper:** at 50 % the bar for SymRoute is PolyServe (83.7 %, goodput x1.06), not LMETRIC (73.4 %, x0.93).
  - In the simulator, sr#351 gained goodput x0.98 → x1.17 over LMETRIC at 50 %. A real gain of that size would clear PolyServe, but only just.
- PolyServe pays in tail latency: TTFT p99 1.0-2.4 s vs LMETRIC 0.65-0.81 s, and agent-tier attainment drops to 86-97 %.

## Paper stage 2: SR from scratch, GPU validation, SymRoute on the GPUs (jobs 10681-10701, 2026-12-08/09)

Setup:
- First search (job 10680) died on a bug: with two rung-0 workloads, new candidates only ran the first one, so none completed rung 0. Fixed in e5ece35 and resubmitted (`resubmit-sr`).
- Search, job 10692:
  - random trees only (LMETRIC and LOAD are references, never parents), calibration real_10619;
  - training on w600c25 + w600c75, x1 / x1.25, seeds 0-2 (12 workloads, 4 rungs);
  - 28 parallel sims for 337 min: 1065 simulations, 209 candidates simulated;
  - skipped before simulation: 175 duplicates, 18 invalid, 6 over the size limit; 0 failed sims;
  - convergence data: `results/paper_stage2_convergence.csv`.
- Validation of the top 3 by training fitness: seed 5 (train content), x1 / x1.25, 25 + 75 % (jobs 10693 / 10694).
- Test: seeds 3-4 at x1 / x1.25 (10696-10698), seed 3 at x0.75 / x1.5 (10699-10701).
- 75 % baselines: 10681 (PolyServe SLO scale 0.8) and 10682.

Top 3, all within 0.05 pp in the simulator:

| rank | expression | size | training fitness (LMETRIC 80.2) | GPU validation |
|---|---|---|---|---|
| 1 (#87) | `add(add(N_looser, add(P, BS)), BS)` = P + 2 BS + N_looser | 7 | 90.19 | not run (see below) |
| 2 (#105) | `add(add(N_looser, add(P, BS)), N_stricter)` = P + BS + N_stricter + N_looser | 7 | 90.14 | not run (selected) |
| 3 (#126) | `add(add(N_looser, mul(add(0.598, 1), BS)), P)` = P + 1.598 BS + N_looser | 9 | 90.18 | not run |

**The validation (10693/10694) did not test these expressions.**
- `deploy/trace_candidates.sh` sets defaults for `C1_EXPR`–`C6_EXPR` (hand-written trace candidates).
- `run_real_eval.sh` read `C<k>_EXPR_FILE` only when `C<k>_EXPR` was empty, so c1-c3 ran:
  - c1 = `P*BS + BS^3`: 94.6 / 81.9 / 84.8 / 47.4 (c25 x1 / x1.25, c75 x1 / x1.25);
  - c2 = `P*BS/(1+N_same) + BS^3`: 97.1 / 93.9 / 91.1 / 79.9;
  - c3 = `P + BS^3`: 95.1 / 81.3 / 77.0 / 45.7.
- Evidence: the hints validation (10704) gave the same pattern for three different expressions that differ only in a constant (c2 91.1 %, c1/c3 ~75 %).
- SymRoute (top2) was picked because trace candidate c2 won. Its test runs (srnew from `selected.txt`) are genuine; the choice among the top 3 is unvalidated.
- Fixed: a given file now wins, and `select_validated.py` refuses runs whose `expr_c<k>.txt` differs from the candidate.
- Side result: the hand-written `P*BS/(1+N_same) + BS^3` reached 90.5 / 91.1 % on the validation workloads (two jobs). It is a strong hand-written reference; it was never run on the test seeds.
- Simulator held-out table (seeds 3-4, report only), Δ vs LMETRIC:
  - sr#105 (c2): +11.4 pp; sr#126: +11.0; sr#87: +9.2;
  - reference rules: sr351 +10.1, mixsym +7.9, P+BS +7.4, srtier +4.6.

SymRoute = P + BS + N_stricter + N_looser ≃ P + 2 BS − N_same (since N_stricter + N_same + N_looser + 1 = BS):
- it adds LMETRIC's terms instead of multiplying them;
- it charges each request on the replica 2, and a request of the same tier only 1;
- the result is soft tier separation, symmetric in the two tiers.

SLO attainment on the real cluster, mean over x1 / x1.25 and seeds 3-4 (Table 4):

| share | LOAD | LMETRIC | PolyServe | SymRoute | Δ vs LMETRIC | Δ vs PolyServe |
|---|---|---|---|---|---|---|
| 25 % | 58.2 | 85.5 | 77.2 | **93.5** | +8.0 | +16.3 |
| 50 % (unseen) | 52.1 | 73.4 | 83.7 | **85.7** | +12.3 | +2.0 |
| 75 % | 51.6 | 71.9 | 70.3 | **85.0** | +13.0 | +14.7 |

By load. x0.75 / x1.5 are seed 3 only; x1 / x1.25 are the mean of seeds 3-4. Goodput is interpolated over all four loads (req/s per GPU = multiple × knee / 4):

| share | policy | x0.75 | x1 | x1.25 | x1.5 | L@90 | req/s/GPU | vs LMETRIC | L@95 |
|---|---|---|---|---|---|---|---|---|---|
| 25 % | LMETRIC | 99.2 | 90.1 | 80.9 | 76.1 | x1.00 | 0.97 | | x0.87 |
| 25 % | PolyServe | 94.6 | 82.7 | 71.8 | 53.7 | x0.85 | 0.82 | −15.6 % | <x0.75 |
| 25 % | SymRoute | 99.4 | 96.7 | 90.2 | 77.9 | x1.25 | 1.21 | **+25.1 %** | x1.07 |
| 50 % | LMETRIC | 99.5 | 86.6 | 60.2 | 55.2 | x0.93 | 0.81 | | x0.84 |
| 50 % | PolyServe | 97.0 | 96.0 | 71.3 | 49.0 | x1.06 | 0.92 | +13.6 % | x1.01 |
| 50 % | SymRoute | 99.6 | 95.4 | 75.9 | 56.7 | x1.07 | 0.93 | **+14.5 %** | x1.00 |
| 75 % | LMETRIC | 99.8 | 85.4 | 58.5 | 32.3 | x0.92 | 0.70 | | x0.83 |
| 75 % | PolyServe | 97.2 | 92.0 | 48.5 | 26.9 | x1.01 | 0.77 | +9.9 % | x0.86 |
| 75 % | SymRoute | 99.6 | 94.7 | 75.2 | 34.3 | x1.06 | 0.81 | **+15.2 %** | x0.99 |

Findings:
- **SymRoute is the best policy at every share**: +11.1 pp mean over LMETRIC, and +12.3 pp at the unseen 50 % share. Goodput gains at 90 % are +15 to +25 %.
- **The gain is the chat tier**, mean over x1 / x1.25 and seeds:

  | share | chat, LMETRIC → SymRoute | agents, LMETRIC → SymRoute |
  |---|---|---|
  | 25 % | 46.2 → 79.2 | 99.2 → 98.5 |
  | 50 % | 47.3 → 72.1 | 99.7 → 99.2 |
  | 75 % | 64.4 → 81.0 | 99.7 → 99.3 |

  Mean TTFT is +2 to +21 ms and mean TPOT −1.2 to +6.2 ms: latency moves from the tight budgets to the loose ones.
- **PolyServe** is the bar only at 50 %, where SymRoute leads by +2.0 pp at equal goodput (0.93 vs 0.92 req/s/GPU). At 25 % and 75 % PolyServe is below LMETRIC.
- **At x1.5 everyone is overloaded.** SymRoute's lead shrinks to +1.5 to +2.0 pp.
- ~~GPU validation was necessary~~: withdrawn, the validation ran other expressions (above).
- Measurement artifact: tsweep-c25 SymRoute x1.5 has one request with HTTP 200 but no token chunk. The client wrote TTFT = TPOT = 1e15 ns and scored it as a miss (−0.03 pp). That single request makes the report's mean TTFT 299 s; the paper excludes it from the latency means. The report's `failed` column (status != 200) does not count it.

## SR with structural hints (jobs 10703 search, 10704 validation, 2026-12-09)

Search 10703, `--seed-set hints`:
- random trees, with LMETRIC as a parent, plus the operators `template` and `augment`;
- otherwise the same setup as 10692;
- 1028 sims, 212 candidates, 105 duplicates, 12 invalid, 6 oversize, 0 failed, 337 min.

Winner #161 = `(P + N_looser) * (BS + 1.31 N_stricter + N_looser)`:
- training fitness 91.0 (+10.8 vs LMETRIC, 10692's best was 90.2);
- multiplicative, like LMETRIC, with a tier-weighted batch: since BS = 1 + N_same + N_stricter + N_looser, it is 1 + N_same + 2.31 N_stricter + 2 N_looser;
- same-tier requests are cheap, other tiers cost about double;
- this is srtier's structure (`P*(BS + 8 N_looser + N_stricter)`) with weights the search set;
- top 2/3 are the same tree with 1.51 / 1.74 (identical on every 75 % workload).

Simulator held-out (seeds 3-4, report only):

| policy | SLO % | Δ vs LMETRIC | L@90 |
|---|---|---|---|
| LMETRIC | 81.4 | – | x1.02 |
| srtier | 86.0 | +4.6 | x1.08 |
| SymRoute | 92.8 | +11.4 | x1.20 |
| **sr#161** | **94.0** | **+12.6** | **≥x1.25** |
| sr#191 | 92.8 | +11.4 | x1.20 |
| sr#179 | 92.3 | +10.8 | x1.17 |

GPU validation 10704 is **invalid**: c1-c3 ran the trace candidates (see stage 2). srtier in 10704 is genuine (own router binary) and is reused as a reference.

Re-validation `bash deploy/sim/submit_sr_hints.sh revalidate` (one GPU job, ~5 h):
- c1-c3 = the top 3 distinct structures (`scripts/distinct_top.py`):
  - #161 (fitness 91.01, size 11);
  - #188 `(P + 16 N_stricter + N_looser)(BS + 2 N_stricter + N_looser)` (90.74, size 15);
  - #193 (90.16, size 15);
- plus LMETRIC and SymRoute (srnew), seed 5, 25 / 75 %, x1 / x1.25;
- srtier from 10704.

Result, job 10706 (4 h 54 min). SLO % on the real cluster, seed 5:

| label | policy | c25 x1 | c25 x1.25 | c75 x1 | c75 x1.25 | mean | vs LMETRIC |
|---|---|---|---|---|---|---|---|
| c1 | #161 `(P + N_looser)(BS + 1.31 N_stricter + N_looser)` | 98.7 | 97.0 | 95.4 | 75.6 | 91.7 | +15.5 |
| c2 **selected** | #188 `(P + 16 N_stricter + N_looser)(BS + 2 N_stricter + N_looser)` | 98.7 | 94.9 | 95.9 | 81.0 | **92.6** | **+16.4** |
| c3 | #193 | 97.3 | 90.3 | 90.3 | 74.1 | 88.0 | +11.8 |
| | LMETRIC | 93.8 | 82.0 | 80.9 | 48.1 | 76.2 | |
| | SymRoute (stage 2) | 97.2 | 94.1 | 90.3 | 62.0 | 85.9 | +9.7 |
| | srtier (job 10704) | 97.5 | 89.5 | 98.2 | 76.6 | 90.4 | +14.2 |

- The selection takes #188: it is 0.9 pp ahead of #161, beyond the 0.5 pp tie margin. One run per workload, so the gap is within run-to-run noise.
- Both product forms beat SymRoute's sum, mostly at 75 % x1.25 (75.6 / 81.0 vs 62.0).
- srtier, the hand-written tier rule, is close: +14.2 pp. The simulator underrated it (held-out +4.6 pp, vs +12.6 for #161).
- How #188 reads (tier 1 = chat, the strict tier, sees N_stricter = 0; agents see N_looser = 0):
  - chat: (P + N_agents)(BS + N_agents), so agent requests count twice in the batch;
  - agents: (P + 16 N_chat)(BS + 2 N_chat), so chat requests count three times;
  - this is srtier's structure (chat counts agents 9x, agents count chats 2x), but the search makes the agents yield more, not the chats.

## Final test of #188 = SymRoute (job 10707, 2026-12-10)

Setup:
- #188 is run as label `symroute`, frozen in `outputs/sr_hints/symroute_final.txt`;
- Llama-3.1-8B on 4×A40, held-out content;
- x1 / x1.25 on seeds 3–4, x0.75 / x1.5 on seed 3;
- the baselines (LOAD, LMETRIC, PolyServe, and the stage-2 SymRoute `srnew`) are copied from stage 1/2 (jobs 10675–10682, 10696–10701);
- runtime 4 h 17 min.

SLO % (mean over x1 / x1.25 and seeds 3–4) and goodput (req/s, same runs):

| policy | 25 % | 50 % (unseen) | 75 % | mean | Δ vs LMETRIC | goodput req/s (mean) |
|---|---|---|---|---|---|---|
| vLLM-LOAD | 58.2 | 52.1 | 51.6 | 54.0 | −22.9 | 1.606 |
| LMETRIC | 85.5 | 73.4 | 71.9 | 76.9 | – | 2.397 |
| PolyServe | 77.2 | 83.7 | 70.3 | 77.0 | +0.1 | 2.235 |
| SymRoute stage 2 (from scratch) | **93.5** | 85.7 | 85.0 | 88.1 | +11.1 | 2.664 |
| **SymRoute #188** | 92.9 | **92.4** | **89.6** | **91.6** | **+14.7** | **2.768** (+15.5 %) |

Δ vs LMETRIC for #188 is +7.4 / +19.0 / +17.7 pp at 25 / 50 / 75 %.

Max load with ≥ 90 % attainment (interpolated over x0.75–x1.5; x1/x1.25 are the mean of 2 seeds, x0.75/x1.5 are 1 seed), in multiples of the knee and as req/s/GPU (knee × 8 / 4):

| policy | 25 % | 50 % | 75 % | gain vs LMETRIC |
|---|---|---|---|---|
| LMETRIC | x1.00 (0.97) | x0.93 (0.81) | x0.92 (0.70) | – |
| PolyServe | x0.85 (0.82) | x1.06 (0.92) | x1.01 (0.77) | −15.7 / +13.6 / +9.8 % |
| SymRoute stage 2 | x1.25 (1.21) | x1.07 (0.93) | x1.06 (0.81) | +24.9 / +14.5 / +15.1 % |
| **SymRoute #188** | x1.19 (1.15) | x1.17 (1.02) | x1.12 (0.85) | **+18.3 / +25.5 / +21.4 %** |

- At ≥ 95 %, #188 reaches x1.08 / x1.07 / x1.03 vs LMETRIC's x0.87 / x0.84 / x0.83, which is +24 / +28 / +24 %.
- Every tier ≥ 90 % (multi-SLO goodput): #188 reaches x1.18 / x1.14 / x1.08. LMETRIC reaches x0.81 / 0.84 / 0.88, stage 2 reaches x1.02 / 1.01 / 1.03, and PolyServe reaches x0.78 / 1.03 / 1.00.
  - That is +46 / +35 / +23 % over LMETRIC.
  - #188 is the only policy that keeps both tiers ≥ 90 % beyond x1.05 of the knee.

Per tier (x1.25, mean of the two seeds; chat / agents):

| | 25 % | 50 % | 75 % |
|---|---|---|---|
| LMETRIC | 29.2 / 99.2 | 20.2 / 99.6 | 47.4 / 99.6 |
| SymRoute stage 2 | 66.9 / 98.5 | 52.5 / 99.0 | 68.7 / 99.5 |
| SymRoute #188 | 86.8 / 87.5 | 83.4 / 88.6 | 77.9 / 99.0 |

Reading:
- #188 balances the two tiers instead of sacrificing chat.
  - At x1.25, chat attainment rises by 30–63 pp over LMETRIC.
  - When chat is a minority (25 / 50 %), the agents pay about 11 pp for it. Their TPOT p99 grows to 136–157 ms, because the agent score charges every chat 16× in P and 3× in the batch, so agents crowd onto fewer replicas.
- Where #188 loses:
  - 25 % at x1.5: #188 reaches 69.7, LMETRIC 76.1 and stage 2 77.9. Its agent tier falls to 74 %; the overload shows up in the majority tier.
  - 25 % x1.25 s4: only +3.3 pp.
  - The stage-2 sum form is slightly better at 25 % (93.5 vs 92.9 SLO, x1.25 vs x1.19 max load).
- Where #188 wins:
  - At 50 % (never seen in search or validation) and at 75 %, by 4–7 pp over stage 2 and 18–19 pp over LMETRIC.
  - At x1.5 for 50 / 75 %: +9.4 / +5.2 pp over LMETRIC.
- Mean TTFT is +24 to +54 ms and mean TPOT +4 to +13 ms vs LMETRIC at 25 / 50 %, and both are unchanged at 75 %. The gain is redistribution, not speed.
- The seed-5 validation ranking (#188 92.6 > #161 91.7 > old SymRoute 85.9 > LMETRIC 76.2) carries over to the test set (#188 91.6, old SymRoute 88.1, LMETRIC 76.9).

## Qwen3-8B (jobs 10715 = A, 10717 = B, 2026-12-11/12)

Setup (`deploy/real/run_model.sh`; A: 11 h 37 min, B: 12 h 31 min; job 10708 failed earlier on an engine start):
- SymRoute = #188, frozen; not re-searched for this model.
- SLO model: isolated-latency probe on the A40s (35 points; TTFT mean relative error 5 %).
  - TTFT a = 50.1 ms, b = 0.125 ms/token, c = 0.0043, g = 6.94 ms/kctx.
  - TPOT d = 30.6 ms, e = 0.262 ms/kctx (Llama: a 22.5, b 0.112, d 28.2, e 0.23).
- Knees: LMETRIC at 90 % on training seed 0, adaptive search (`scripts/knee_search.py`).
  - 25 %: 0.5822 (x1.203 of Llama's knee), 1.16 req/s/GPU.
  - 50 %: 0.4559 (x1.050), 0.91 req/s/GPU.
  - 75 %: 0.3876 (x1.017), 0.78 req/s/GPU.
- Loads and seeds as for Llama: x1 / x1.25 on seeds 3–4, x0.75 / x1.5 on seed 3; all four policies at every load.
- PolyServe: latency model profiled once on the A40s (job B), SLO scale tuned per share on seed 0.
- Tables: `~/sr_real/model_eval/qwen3-8b/final-<share>/report.md`.

SLO % (mean over x1 / x1.25 and seeds 3–4) and goodput (req/s, same runs):

| policy | 25 % | 50 % | 75 % | mean | Δ vs LMETRIC | goodput 25 / 50 / 75 % | goodput mean |
|---|---|---|---|---|---|---|---|
| vLLM-LOAD | 38.4 | 47.8 | 49.9 | 45.4 | −25.9 | 1.22 / 1.45 / 1.37 | 1.345 |
| LMETRIC | **79.9** | 67.5 | 66.3 | 71.3 | – | 3.08 / 2.16 / 1.85 | 2.361 |
| PolyServe | 62.0 | 81.1 | 67.1 | 70.1 | −1.2 | 2.10 / 2.31 / 1.85 | 2.084 |
| **SymRoute #188** | 76.2 | **87.4** | **86.3** | **83.3** | **+12.0** | 2.69 / 2.68 / 2.41 | **2.593** (+9.8 %) |

SymRoute vs LMETRIC: −3.7 / +19.9 / +20.0 pp; vs PolyServe: +14.2 / +6.3 / +19.2 pp (mean +13.2).
Chat / agent tier over both loads: LMETRIC 25.2 / 99.8, 35.5 / 99.9, 56.8 / 100.0; SymRoute 62.0 / 81.4, 82.7 / 92.0, 82.5 / 99.7 (25 / 50 / 75 %).

By load (mean of seeds where there are two):

| | x0.75 | x1 | x1.25 | x1.5 |
|---|---|---|---|---|
| 25 % LOAD / LMETRIC / PolyServe / SymRoute | 76.0 / 96.9 / 92.3 / **99.7** | 48.4 / 82.7 / 78.9 / **89.3** | 28.4 / **77.2** / 45.1 / 63.1 | 17.1 / **41.7** / 27.1 / 35.6 |
| 50 % LOAD / LMETRIC / PolyServe / SymRoute | 93.9 / 99.8 / 99.0 / **99.9** | 54.1 / 75.3 / **97.2** / 97.0 | 41.4 / 59.8 / 64.9 / **77.8** | 25.7 / **54.5** / 37.1 / 44.3 |
| 75 % LOAD / LMETRIC / PolyServe / SymRoute | 97.8 / **100.0** / 98.9 / 99.9 | 67.7 / 83.3 / 91.8 / **97.1** | 32.0 / 49.2 / 42.3 / **75.5** | 23.2 / 30.9 / 27.8 / **32.5** |

Max load with ≥ 90 % attainment (x knee, req/s/GPU):

| | 25 % | 50 % | 75 % |
|---|---|---|---|
| vLLM-LOAD | < x0.75 | x0.77 (0.70) | x0.81 (0.63) |
| LMETRIC | x0.87 (1.01) | x0.85 (0.78) | x0.90 (0.70) |
| PolyServe | x0.79 (0.92) | x1.06 (0.97) | x1.01 (0.78) |
| SymRoute #188 | x0.98 (1.14) | x1.09 (0.99) | x1.08 (0.84) |
| gain vs LMETRIC | **+12.6 %** | **+28.2 %** | **+20.0 %** |
| gain vs PolyServe | +24.1 % | +2.8 % | +6.9 % |

- At ≥ 95 %: SymRoute x0.86 / 1.03 / 1.02; LMETRIC x0.78 / 0.80 / 0.82 (+10 / +29 / +24 %); PolyServe < x0.75 / 1.02 / 0.89.
- Every tier ≥ 90 %: SymRoute x0.86 / 1.04 / 1.06; LMETRIC < x0.75 / 0.80 / 0.87 (+30 / +22 % at 50 / 75 %); PolyServe < x0.75 / 1.03 / 0.99.

Per tier at x1.25 (mean of seeds 3–4; chat / agents):

| | 25 % | 50 % | 75 % |
|---|---|---|---|
| LMETRIC | 16.3 / 99.7 | 19.2 / 99.9 | 35.2 / 100.0 |
| PolyServe | 28.8 / 51.1 | 35.5 / 94.1 | 26.9 / 97.9 |
| SymRoute #188 | 46.6 / 69.2 | 66.6 / 89.1 | 68.7 / 99.5 |

Reading:
- SymRoute is the best policy at every share except 25 %, where LMETRIC leads; it beats PolyServe at all three shares (+6–19 pp).
- PolyServe is strong only at 50 % x1 (97.2, tied with SymRoute) and collapses at x1.25 (chat 27–36 %); at 25 % it is below LMETRIC at every load (agents 51 % at x1.25).
- The Llama result carries over at 50 / 75 % (+19.9 / +20.0 pp, vs +19.0 / +17.7 on Llama) and on goodput at every share (max load +13 / +28 / +20 %).
- 25 % is where it breaks:
  - SymRoute still wins at x1 (+6.6 pp) but loses at x1.25 (−14.1 pp), one load step earlier than on Llama (where it lost only at x1.5).
  - The agents (75 % of the traffic) pay: 69 % met, TPOT p99 206–209 ms vs LMETRIC's 112–115 ms. Chats gain 30 pp, which is not enough to offset agents that are 3× as numerous.
  - Qwen3-8B's 25 % knee is x1.20 of Llama's, so the absolute agent load per replica at x1.25 is higher; the constants of #188 (16 in P, 2 / 3 in BS) were fitted on Llama's latency scale.
- At x1.5 SymRoute loses at 25 / 50 % (−6.1 / −10.2 pp) for the same reason (agents 38 / 68 %), and ties at 75 % (+1.5).
- On the test seeds LMETRIC is at 75–83 % at x1, below its 90 % on seed 0: the curves are steep and the seeds differ (75 % x1: 76.3 on seed 3, 90.3 on seed 4; SymRoute 75 % x1.25: 63.8 vs 87.2).
- Latency: at 50 / 75 % mean TTFT −3 to +66 ms and mean TPOT −2.4 to +6.6 ms vs LMETRIC; at 25 % SymRoute's TTFT p99 is 1.5–8.2 s vs 0.8–0.9 s.

## Qwen3-14B, job A only (jobs 10718 + 10719, 2026-12-12/13; parked)

- 10718 (A) hit its 15 h limit in sweep-a-w600c50; 10719 (B) finished sweep-a-w600c75, then every PolyServe step failed in the latency profiling (`ERROR: polyserve profiling failed`).
  - Likely cause: `profile_polyserve.py` profiled batches up to a fixed 170k KV tokens (8B), but 14B holds ~75k per A40. Fixed: the profiler now takes `--max-kv-tokens`, set to 85 % of the engine's reported KV cache.
  - LOAD at x1 / x1.25 and PolyServe are missing; 14B is parked for now.
- SLO model: TTFT a = 65.7 ms, b = 0.216 ms/token; TPOT d = 54.9 ms, e = 0.288 ms/kctx (TTFT mean error 6.5 %). Median SLO chat 778 / 97 ms, agents 1190 / 226 ms.
- Knees: x0.857 / 0.809 / 0.856 of Llama's (0.83 / 0.70 / 0.65 req/s/GPU). The curve is a cliff: at 25 %, LMETRIC on seed 0 is 99.8 % at x0.843 and 88.3 % at x0.859.

LMETRIC vs SymRoute (x1 / x1.25 mean of seeds 3–4; x0.75 / x1.5 seed 3):

| share | x0.75 | x1 | x1.25 | x1.5 | mean x1 / x1.25 | max load @90 % |
|---|---|---|---|---|---|---|
| 25 % | 99.9 / 95.1 | 62.0 / 54.2 | 31.2 / 28.6 | 19.3 / 19.1 | 46.6 / 41.4 (−5.2) | x0.82 / x0.78 |
| 50 % | 99.8 / 95.8 | 92.1 / 83.2 | 47.9 / 44.5 | 22.6 / 27.8 | 70.0 / 63.9 (−6.2) | x1.01 / x0.87 |
| 75 % | 99.8 / 99.9 | 93.4 / 95.6 | 31.2 / 37.6 | 16.6 / 15.6 | 62.3 / 66.6 (+4.3) | x1.01 / x1.02 |

Mean over shares: LMETRIC 59.6, SymRoute 57.3.

Reading (hypothesis, preemption counts not checked yet):
- 14B is KV-bound: ~29.5 GB of weights leave ~75k KV tokens per A40 (8B: ~170–200k), and an agent session holds 10–20k.
- Past the cliff (x1 on the test seeds at 25 %, x1.25 everywhere) every policy fails both tiers: TTFT means of 3–20 s, total throughput capped at ~1.7–2.1 req/s.
- SymRoute loses even at x0.75 (−4.8 / −4.0 pp at 25 / 50 %), in the agent tier (93–94 %), with TTFT p99 4.3–6.3 s vs LMETRIC's ~1.1 s. Packing agent calls onto fewer replicas (its chat protection) overflows their small KV caches. LMETRIC's P counts only uncached tokens; SymRoute's BS term counts requests, not memory.
- Expectation: the frozen expression transfers to compute-bound deployments (Llama-3.1-8B, Qwen3-8B, likely Llama-3.2-3B with ~300k KV tokens) but not to KV-bound ones (Qwen3-14B, possibly Qwen3-30B-A3B FP8 with ~115k).
  - Llama-3.2-3B (below) only partly confirms this: it also loses at 25 % past the knee, without being KV-bound.

## Llama-3.2-3B, job A (job 10720, 2026-12-13/14, 11 h 24 min)

- SLO model: TTFT a = 31.9 ms, b = 0.051 ms/token; TPOT d = 14.4 ms, e = 0.190 ms/kctx (TTFT mean error 4.8 %). Median SLO chat 250 / 26 ms, agents 583 / 62 ms.
- Knees: 0.850 / 0.737 / 0.619 = x1.756 / 1.699 / 1.625 of Llama-3.1-8B's (1.70 / 1.47 / 1.24 req/s/GPU).
- LOAD (x0.75 / x1.5, seed 3 only so far): 85.9 / 15.9, 92.3 / 20.3, 99.0 / 23.8 at 25 / 50 / 75 %. LOAD at x1 / x1.25 and PolyServe come from job B.

LMETRIC / SymRoute (x1 / x1.25 mean of seeds 3–4; x0.75 / x1.5 seed 3):

| share | x0.75 | x1 | x1.25 | x1.5 | mean x1 / x1.25 | goodput x1 / x1.25 (req/s) | max load @90 % (req/s/GPU) |
|---|---|---|---|---|---|---|---|
| 25 % | 97.7 / 99.9 | 85.9 / 97.4 | 76.3 / 52.1 | 56.8 / 35.9 | 81.1 / 74.8 (−6.3) | 5.082 / 4.447 (−12.5 %) | x0.91 (1.55) / x1.04 (1.77), +14 % |
| 50 % | 99.1 / 99.7 | 74.5 / 88.9 | 55.2 / 58.1 | 48.1 / 30.4 | 64.8 / 73.5 (+8.7) | 3.778 / 4.016 (+6.3 %) | x0.84 (1.23) / x0.97 (1.43), +15 % |
| 75 % | 99.9 / 99.8 | 90.7 / 97.8 | 38.8 / 72.3 | 27.0 / 27.4 | 64.8 / 85.0 (+20.3) | 3.058 / 4.107 (+34.3 %) | x1.00 (1.24) / x1.08 (1.34), +8 % |

- Mean over shares: LMETRIC 70.2, SymRoute 77.8 (+7.5 pp); goodput 3.973 vs 4.190 req/s (+5.5 %).
- Max load with every tier ≥ 90 %: LMETRIC x0.76 / 0.79 / 0.96, SymRoute x1.03 / 0.88 / 1.05 (+36 / +11 / +9 %).
- Tightest SLO scale at 90 %, load x1: LMETRIC x1.09 / 1.19 / 0.99, SymRoute x0.91 / 1.03 / 0.90.

Reading:
- The load curve is a cliff between x1 and x1.25 (LMETRIC at 75 %: 90.7 → 38.8), so x1.25 is well past the knee.
- At x1, SymRoute keeps both tiers high (25 %: chat 98–99 %, agents 95–99 %). LMETRIC gives up the chat tier (48 / 50 / 82–94 % at 25 / 50 / 75 %) and keeps agents at 100 %.
- At 25 % x1.25, the roles flip. SymRoute: chat 84 / 74 %, agents 40 / 43 %, agent TPOT p99 92–94 ms against a median agent TPOT SLO of 62 ms. LMETRIC: chat 14 %, agents 100 %. With agents at 75 % of the requests, LMETRIC's choice scores higher per request.
- At x1.5, SymRoute is 21 / 18 pp behind at 25 / 50 %, the same direction as Llama-3.1-8B's SLO-scale data at x1.5.
- Cross-model pattern: the 25 %-share loss past the knee now appears on Qwen3-8B (−3.7, agents 69 %), Llama-3.2-3B (−6.3, agents 40–43 %) and Qwen3-14B, but not on Llama-3.1-8B (+7.4), the model #188 was searched on.
  - #188's agents avoid chat replicas with weight 16 (agents see `(P + 16 N_stricter)(BS + 2 N_stricter)`), so they pile up on the few chat-free replicas. When agents are 75 % of the traffic and load is past the knee, that pile-up costs more than the chat protection gains.
  - Hypothesis: the weight 16 is tuned to Llama-3.1-8B's headroom. The KV explanation for Qwen3-14B is therefore at most part of the story.
  - This is an argument for searching per model (the planned transfer matrix): the expected re-search change is a smaller agent-avoidance weight at low strict shares.

## SR search on Qwen3-8B itself (jobs 10728 search, 10729 validation, 10730 test, 2026-12-15/16)

Setup: #188's search settings (hints seed set, w600c25 + w600c75, seeds 0-2) on Qwen3-8B's own profile, workloads and calibration (10727). 253 candidates, 1,054 simulations, 337 min. 0 failed requests in the test.

Validation (seed 5, real GPUs, mean of 25 / 75 % at x1 / x1.25):

| candidate | expression | SLO % | vs LMETRIC |
|---|---|---|---|
| #4 (sim rank 1) | `P + N_same + N_looser` | 75.1 | +2.2 |
| **#176 (chosen)** | `P + BS + 2.06 N_looser + N_same (1 + 0.141 N_looser)` | **76.9** | **+4.1** |
| #218 (sim rank 3) | `P + N_looser + N_same (1 + 0.096 N_looser)` | 73.7 | +0.9 |
| LMETRIC | `P BS` | 72.8 | |

Llama's #188 was not validated on seed 5 for Qwen3-8B.

Test (seeds 3-4, mean of x1 / x1.25), SLO %:

| policy | 25 % | 50 % | 75 % | mean | chat | agents | goodput req/s |
|---|---|---|---|---|---|---|---|
| LMETRIC | 79.9 | 67.5 | 66.3 | 71.2 | 39.2 | 99.9 | 2.361 |
| PolyServe | 62.0 | 81.1 | 67.1 | 70.1 | 52.9 | 88.8 | 2.084 |
| **own search (#176)** | **83.3** | 74.3 | 79.7 | 79.1 | 53.6 | 99.8 | 2.589 |
| Llama's #188 | 76.2 | **87.4** | **86.3** | **83.3** | 75.7 | 91.0 | 2.593 |

- Own vs LMETRIC: +3.4 / +6.7 / +13.4 pp, mean +7.8; positive in all 12 runs.
- Own vs Llama's #188: +7.1 / -13.1 / -6.6 pp, mean -4.2 (transfer table cell: +4.2).
- At x1.5 the own policy is the best of all (mean 45.7 vs LMETRIC 42.4, #188 37.5).
- Max load at >= 90 %: own 1.08 / 0.83 / 0.80 req/s/GPU, #188 1.14 / 0.99 / 0.84, LMETRIC 1.01 / 0.78 / 0.70.

Simulator vs real on the 8 test runs at 25 / 75 %, x1 / x1.25:

| policy | sim | real | bias |
|---|---|---|---|
| LMETRIC | 74.0 | 73.1 | +0.9 |
| own (#176) | 79.7 | 81.5 | -1.8 |
| Llama's #188 | 71.6 | 81.2 | **-9.6** |

- Where the bias comes from (10727 fidelity report, 25 % x1.25 s3, #188): agent TPOT 130.7 sim vs 104.2 ms real, agent TTFT p90 8.8 s vs 1.2 s. The simulator makes replicas packed with agents too slow, so they saturate too early.
- The calibration fits LOAD + LMETRIC only, which never pack agents. Llama's calibration has the same gap, but the bias there is smaller (-1.8 pp over 36 runs).
- Possible fix: add #188's runs on training seed 0 to the calibration fit. Not certain to help: the knobs only add time, and the two context knobs are already at 0.

## Simulator fidelity on the paper workloads (CPU job 10721, 2026-12-14)

- `STAGES=fidelity deploy/sim/run_sim_sr.sh`: the simulator replays the exact workload files of the real Llama-3.1-8B final run (job 10707): 25 / 50 / 75 % share, x0.75 / x1 / x1.25 / x1.5, seed 3 (test content).
- Policies: LMETRIC, LOAD, SymRoute #188 (simulator label `sr188`).
- Two simulators: calibrated with `real_10619` (the one the paper's search used; fitted on the old 120 s mix, never on these workloads) and uncalibrated. 36 runs each, 29 min in total.

| | mean \|sim − real\| | runs within 2 pp | max error | bias LMETRIC / LOAD / SymRoute |
|---|---|---|---|---|
| **calibrated** | **2.0 pp** | 26 / 36 | 11.3 pp | −0.1 / +1.7 / −1.8 pp |
| uncalibrated | 10.6 pp | 9 / 36 | 49.7 pp | +9.9 / +13.6 / +8.2 pp |

50 % share (seen by neither the search nor the calibration), SLO % real / sim:

| load | LMETRIC | SymRoute |
|---|---|---|
| x0.75 | 99.5 / 99.6 | 99.4 / 99.3 |
| x1 | 90.5 / 89.9 | 99.1 / 98.3 |
| x1.25 | 60.8 / 59.6 | 84.0 / 81.1 |
| x1.5 | 55.2 / 54.8 | 64.6 / 60.0 |

Mean error 1.3 pp, max 4.6 pp.

Reading:
- #188 does not diverge. The calibrated simulator is slightly pessimistic about it (bias −1.8 pp, max −7.8 pp at 25 % x1.5), unlike sr#180 / sr#351, which it overrated by 5–13 pp. The SymRoute − LMETRIC gap is off by 2.9 pp on average (−1.7 pp bias).
- Ranking: the calibrated simulator orders the three policies as the real cluster does on 11 of 12 workloads. The exception is a tie at 25 % x0.75 (sim 99.3 vs 99.2, real 99.2 vs 99.2).
- Without calibration, every policy is overrated by 8–14 pp on average. The ranking flips on 3 workloads, including 75 % x1: LMETRIC above SymRoute in the simulator (99.5 vs 99.3), the reverse on the GPUs (81.6 vs 96.5). The error grows with load (6.4 pp at x0.75–x1, 14.8 pp at x1.25–x1.5).
- The largest calibrated errors are LMETRIC at 75 % near its cliff: x1 is 92.9 in the simulator vs 81.6 real; x1.25 is 52.1 vs 60.0.
- The calibration came from the old 120 s mix and transfers to the 600 s paper workloads and to the unseen 50 % share. This softens the possible-leak concern (fit on old-mix seed 3).

## Next

-2. Recalibration + high-load search (`deploy/sim/submit_recal_highload.sh`):
   - CPU job A refits the simulator to the fixed-router run 10632 (seed 3).
     - It fits LOAD, LMETRIC and sr#351. sr#351 adds the hot-replica regime that
       LOAD and LMETRIC never produce.
     - It starts from real_10619. The new knob `step_ms_per_decode_kctx` covers the TPOT
       growth with the KV in flight.
     - Validation: seed 4 and srtier (never fitted), for the new calibration, real_10619
       and none.
   - CPU job B searches from scratch for 2 h on the new calibration.
     - Fitness: x1 and x1.25 of seeds 0-2 only.
     - Held out: seeds 3-4 at all loads, with sr#351 as a reference.
     - Its winner then runs on the GPUs as `srhigh`, next to 10632's policies.
-1. Paper premise = SR from the raw features only (P, BS, N_stricter, N_same, N_looser).
   `deploy/sim/submit_sr_scratch.sh`: SR from scratch (random initial trees, generic GP
   operators, no hand-written seeds) on the calibrated simulator, 2 h search (-> srnew),
   then its GPU job. Later (`ABLATION=1`): the same search on the uncalibrated simulator
   (-> srnocal, same GP seed) as the calibration ablation. Convergence plot per search (`sr/convergence.png`).
   Final real table: LOAD, LMETRIC, PolyServe (`polyserve-q`, real router only: LMETRIC's
   re-implementation with a latency model profiled on the A40s and an SLO scale tuned on
   seed 0; queued by the same wrapper), SR. srtier/srnew from the seeded runs become the
   "hand-written prior" ablation.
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

## Llama-3.2-3B, job B (job 10731, 2026-12-16/17, 10 h 51 min): baselines complete

SLO attainment %, mean of x1 / x1.25, seeds 3-4 (72 runs in the final tables, 0 failed):

| policy | 25 % | 50 % | 75 % | mean | goodput req/s | chat (25 / 50 / 75 %) | agents (25 / 50 / 75 %) |
|---|---|---|---|---|---|---|---|
| vLLM-LOAD | 51.6 | 50.5 | 56.6 | 52.9 | 2.854 | 11.3 / 16.2 / 45.2 | 66.6 / 85.7 / 95.1 |
| LMETRIC | 81.1 | 64.8 | 64.8 | 70.2 | 3.973 | 30.8 / 30.7 / 54.4 | 99.9 / 100.0 / 99.9 |
| PolyServe | 79.2 | 71.5 | 67.6 | 72.8 | 3.946 | 39.1 / 44.7 / 58.1 | 94.2 / 98.8 / 99.9 |
| Llama-3.1-8B's #188 | 74.7 | 73.5 | 85.1 | 77.8 | 4.190 | 88.8 / 76.9 / 80.7 | 69.4 / 69.9 / 100.0 |

- PolyServe is 2.5 pp above LMETRIC on average (-1.9 / +6.6 / +2.8), with the same goodput in req/s (-0.7 %).
- Max load with >= 90 % (req/s per GPU, 25 / 50 / 75 %): LMETRIC 1.55 / 1.24 / 1.24, PolyServe 1.62 / 1.32 / 1.26, #188 1.77 / 1.43 / 1.34.
- Bar for the model's own search: LMETRIC 70.2 (baseline), 77.8 (#188). The gap to #188 at 25 % is in the agent tier at x1.25 (40-43 %).

## Llama-3.2-3B, simulator prep (jobs 10732 profile + calibration runs 13 h 46 min, 10733 fit + fidelity 6 h 54 min, 2026-12-17)

- Fit on seed 0 with LOAD, LMETRIC and #188: no neighbour beat the starting point (score 0.295), so best.json = configs/calibration/iso_init.json (16 ms, 4.4 ms/ktok, 1.2 ms, 0.10 ms/seq, context knobs 0). Adding #188 to the fit therefore changed no knob; the better fidelity than on Qwen3-8B cannot be credited to it.
- Fidelity on the test runs (seed 3, 3 shares x 4 loads x 3 policies = 36 runs): mean |sim - real| 2.2 pp calibrated, 16.8 pp uncalibrated.

| policy | mean error (sim - real) | mean abs. error | 25 + 75 %, x1 / x1.25: sim / real |
|---|---|---|---|
| LOAD | +0.6 | 1.6 | 55.1 / 53.0 |
| LMETRIC | -0.6 | 1.8 | 71.8 / 70.9 |
| #188 | -2.5 | 3.1 | 74.6 / 79.0 |

- Order of the three policies per workload: 34 of 36 pairs as on the GPUs; the two wrong pairs differ by < 1 pp in reality.
- One large miss: #188 at 75 % x1.25, 50.1 sim vs 70.1 real (chat 35 vs 61 %). The chat TPOT is only 0.9 ms too high there (26.5 vs 25.6 ms), but it sits at the median chat SLO of 26 ms. Agent-packed replicas are not badly off as on Qwen3-8B (25 % x1.25: agent TPOT 64.6 vs 62.5 ms, TTFT p90 406 vs 384 ms).
- Remaining bias for the search: #188 is underrated by 4.4 pp on the search-type workloads (Qwen3-8B: 9.6 pp, over seeds 3-4), all from that one run.

## SR search on Llama-3.2-3B itself (jobs 10734 search 6 h 29 min, 10735 validation 2 h 39 min, 10736 test 3 h 55 min, 2026-12-17/18)

- Search: 595 simulations, 117 candidates, 0 failed, 342 min (Llama-3.1-8B: 1028 simulations in 337 min).
- Validation on seed 5 (GPU, 25 + 75 %, x1 / x1.25): #98 83.3, **#87 84.2 (chosen)**, #76 `P*(BS+N_looser)` 83.4.
- Selected (#87): `add(add(N_looser, mul(mul(BS, BS), add(0.718, mul(0.25, N_looser)))), P)` = P + N_looser + BS^2 (0.718 + 0.25 N_looser).

SLO attainment %, mean of x1 / x1.25, seeds 3-4 (0 failed requests):

| policy | 25 % | 50 % | 75 % | mean | chat | agents | goodput req/s |
|---|---|---|---|---|---|---|---|
| vLLM-LOAD | 51.6 | 50.5 | 56.6 | 52.9 | 24.2 | 82.5 | 2.854 |
| LMETRIC | 81.1 | 64.8 | 64.8 | 70.2 | 38.6 | 99.9 | 3.973 |
| PolyServe | 79.2 | 71.5 | 67.6 | 72.8 | 47.3 | 97.6 | 3.946 |
| Llama-3.1-8B's #188 | 74.7 | 73.5 | 85.1 | 77.8 | 82.1 | 79.8 | 4.190 |
| **own search (#87)** | **85.6** | **75.3** | 75.9 | **78.9** | 57.0 | 99.5 | **4.379** |

- vs LMETRIC: +4.5 / +10.5 / +11.1 pp (mean +8.7), better in 11 of 12 runs (25 % x1.25 seed 4: -1.4). By load: x1 +9.4 / +14.9 / +7.6, x1.25 -0.4 / +5.9 / +14.6, x1.5 (seed 3) -0.9 / -5.3 / +0.4.
- vs #188: +10.9 / +1.8 / -9.2 pp (mean +1.1).
- Max load with >= 90 % (req/s per GPU): 1.82 / 1.46 / 1.30 (LMETRIC 1.55 / 1.24 / 1.24, #188 1.77 / 1.43 / 1.33).
- Simulator vs real, test seeds, 25 + 75 %, x1 / x1.25: LMETRIC 73.6 / 73.0, own 79.6 / 80.7, #188 74.6 / 79.9. The #188 error is almost all at 75 % x1.25 (52.5 vs 72.3).

## Qwen3-14B, job B (job 10757, 2026-12-18/19, 15 h 15 min): baselines complete

SLO attainment %, mean of x1 / x1.25, seeds 3-4 (72 runs in the final tables, 0 failed requests):

| policy | 25 % | 50 % | 75 % | mean | goodput req/s | max load @90 % (req/s/GPU) |
|---|---|---|---|---|---|---|
| vLLM-LOAD | 26.7 | 40.1 | 38.4 | 35.1 | 0.644 | < 0.62 / < 0.53 / 0.51 |
| LMETRIC | 46.6 | 70.0 | 62.3 | 59.6 | 1.166 | 0.68 / 0.71 / 0.66 |
| PolyServe | 33.6 | 58.3 | 57.0 | 49.6 | 0.949 | < 0.62 / 0.58 / 0.65 |
| Llama-3.1-8B's #188 | 41.4 | 63.8 | 66.6 | 57.3 | 1.103 | 0.65 / 0.61 / 0.67 |

- LMETRIC is the strongest baseline here; PolyServe is 10 pp below it (other models: +2.6 Llama-3.2-3B, level Llama-3.1-8B, -1.2 Qwen3-8B). Bar for the own search: 59.6.
- At x1.25 no policy exceeds 52 % and mean TTFT is 1.4-20 s: the cluster is past its capacity, so x1 is where the policies can differ.
- At 25 % even x1 is past the cliff on the test seeds (LMETRIC 62.0 vs 90 on seed 0).
- PolyServe's tuned SLO scale is 0.6 at 50 and 75 %, the lowest value tested (0.6 / 0.8 / 1.0).
- The profiling that failed in 10719 worked with batches limited to the KV cache.

## Qwen3-14B, simulator prep (jobs 10761 profile + calibration runs 15 h 26 min, 10762 fit + fidelity 2 h 59 min, collected 2026-12-20)

- Fit on seed 0 (LOAD, LMETRIC, #188; score 5.49): the per-step delay drops to 0.2 ms, the other knobs stay at 16 ms, 4.4 ms/ktok, 0.10 ms/seq, context knobs 0.
- Fidelity on the test runs (seed 3, 3 shares x 4 loads x 3 policies = 36 runs): mean |sim - real| 4.1 pp calibrated (largest 18.5), 7.3 pp uncalibrated (25.3). Worse than Llama-3.1-8B (2.0) and Llama-3.2-3B (2.2).

| policy | mean error (sim - real) | mean abs. error | 25 + 75 %, x1 / x1.25: sim / real |
|---|---|---|---|
| LOAD | +2.4 | 2.7 | 37.6 / 33.8 |
| LMETRIC | +3.5 | 3.6 | 62.0 / 56.4 |
| #188 | -3.4 | 6.0 | 51.2 / 55.7 |

- Order of the three policies per workload: 33 of 36 pairs as on the GPUs; all three wrong pairs are LMETRIC vs #188.
- Bias for the search: LMETRIC is overrated by 5.7 pp and #188 underrated by 4.4 pp on the search-type workloads, so a real gap of 0.7 pp looks like 10.8 pp. Most of it is the agent tier at 25 % (x1: 30 % sim vs 60 % real for #188, TTFT p50 9.5 vs 0.6 s).

## SR search on Qwen3-14B itself (jobs 10763 search 5 h 58 min, 10764 validation 3 h 51 min, 10765 test 5 h 39 min, 2026-12-20/21)

- Search: 1303 simulations, 284 candidates, 0 failed, 159 duplicates skipped, 336 min. The top 10 are one structure with different constants.
- Validation on seed 5 (GPU, 25 + 75 %, x1 / x1.25): **#109 60.8 (chosen)**, #126 58.4, #201 57.8.
- Selected (#109): `mul(P, add(BS, sub(mul(add(N_same, N_looser), add(mul(BS, N_stricter), mul(15.7, N_stricter))), logabs(N_stricter))))` = P (BS + (N_same + N_looser) N_stricter (BS + 15.7) - log(1 + N_stricter)). Chats (N_stricter = 0) are routed exactly as by LMETRIC; an agent call pays a penalty proportional to agents x chats on the replica.

SLO attainment %, mean of x1 / x1.25, seeds 3-4 (90 runs, 0 failed requests):

| policy | 25 % | 50 % | 75 % | mean | chat | agents | goodput req/s | max load @90 % (req/s/GPU) |
|---|---|---|---|---|---|---|---|---|
| vLLM-LOAD | 26.7 | 40.1 | 38.4 | 35.1 | 29.0 | 47.5 | 0.644 | < 0.62 / < 0.53 / 0.51 |
| LMETRIC | 46.6 | 70.0 | **62.3** | 59.6 | 53.6 | 71.7 | 1.166 | 0.68 / 0.71 / 0.66 |
| PolyServe | 33.6 | 58.3 | 57.0 | 49.6 | 43.0 | 62.2 | 0.949 | < 0.62 / 0.58 / 0.65 |
| Llama-3.1-8B's #188 | 41.4 | 63.8 | 66.6 | 57.3 | 52.5 | 65.1 | 1.103 | 0.65 / 0.61 / 0.67 |
| **own search (#109)** | **68.5** | **77.8** | 60.5 | **68.9** | 66.3 | 80.0 | **1.357** | 0.70 / 0.74 / 0.66 |

- vs LMETRIC: +21.9 / +7.8 / -1.8 pp (mean +9.3), better in 9 of 12 runs (all losses at 75 %: -0.6, -1.2, -6.2). By load: x1 +19.5 / +5.8 / -0.9, x1.25 +24.4 / +9.7 / -2.7, x1.5 (seed 3) +17.9 / +2.2 / -1.1, x0.75 -4.7 / -0.1 / -0.9.
- Goodput (req/s within SLO, x1 / x1.25): +16.4 %. The 90 % point barely moves (+3 / +4 / 0 %): the gain is above the knee.
- vs PolyServe +19.3, vs #188 +11.6 pp on average. Transfer table: Llama-3.1-8B's policy on Qwen3-14B = -11.6 pp vs own.
- Simulator (held-out seeds 3-4, 25 + 75 %, x1 / x1.25): own 63.9 (real 64.5), LMETRIC 60.7 (real 54.4). The simulator understates the gain (+3.2 vs +10.1 pp).

## Policy transfer between models (jobs 10766-10769, 2026-12-21/22, 26 h 53 min in total, 0 failed requests)

Each model's own policy, unchanged, on the other models: x1 / x1.25, seeds 3-4, all three shares (12 runs per cell), next to the target's finished runs. Labels: l3b = Llama-3.2-3B's #87, q8b = Qwen3-8B's #176, q14b = Qwen3-14B's #109; Llama-3.1-8B's #188 = symroute.
Llama-3.1-8B uses the simulator's SLOs as in Table 3 (its reports also have a real-GPU-fit section; there: l3b -1.4, q8b -5.2, q14b -14.6 pp vs #188).

SLO attainment minus the row model's own policy (pp); in brackets: vs LMETRIC on that model.

| runs on \ searched on | own % | Llama-3.2-3B | Llama-3.1-8B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|---|
| Llama-3.2-3B | 78.9 | 0 | -1.1 (+7.5) | -4.2 (+4.4) | -12.4 (-3.7) |
| Llama-3.1-8B | 91.6 | -3.4 (+11.2) | 0 | -6.7 (+8.0) | -18.2 (-3.6) |
| Qwen3-8B | 79.1 | +3.2 (+11.0) | +4.2 (+12.0) | 0 | -10.7 (-2.9) |
| Qwen3-14B | 68.9 | -13.8 (-4.5) | -11.6 (-2.4) | -11.5 (-2.2) | 0 |

- Per share (25 / 50 / 75 %): on Llama-3.2-3B q8b 82.1 / 70.0 / 71.9, q14b 76.0 / 62.9 / 60.6; on Llama-3.1-8B l3b 91.1 / 87.7 / 85.8, q8b 88.2 / 82.2 / 84.4, q14b 85.2 / 71.2 / 63.8; on Qwen3-8B l3b 83.3 / 82.0 / 81.5, q14b 79.7 / 65.8 / 59.6; on Qwen3-14B l3b 37.4 / 60.4 / 67.7, q8b 41.3 / 65.7 / 65.2.
- Among the three smaller models, moving costs -6.7 to +4.2 pp and always beats LMETRIC (+4.4 to +12.0). To and from Qwen3-14B it costs 10.7-18.2 pp and ends below LMETRIC.
- q14b protects chats less on the other models (chat 49.6 % on Llama-3.1-8B vs 90.5 with #188): it leaves chats to LMETRIC's P*BS.

## Bottleneck checks (jobs 10770-10772, 2026-12-23)

- Check 1 (real engine logs, x1/x1.25, seeds 3-4): only Qwen3-14B is memory-bound (LMETRIC x1.25: KV 72.9 %, full 26.3 % of samples, 3,488 preemptions; own 2,168; Llama-3.1-8B's 3,925). Preemptions of Llama-3.1-8B's policy at x1.25: 3B 0, L8B 21, Q8B 157, Q14B 3,925.
- Check 2 (simulator, x1/x1.25 mean, seed 3; LMETRIC / L8B's / 3B's / Q8B's / Q14B's):
  - Llama-3.1-8B 203k: 77.4 / 90.8 / 87.4 / 87.8 / 77.1; with 80k: 71.5 / 61.9 / 72.4 / 73.2 / 72.6.
  - Qwen3-14B 80k: 65.8 / 53.6 / 57.2 / 59.8 / 66.3; with 203k (job 10772, 60 GiB simulated GPU): 83.4 / 90.5 / 89.6 / 87.1 / 81.6.
  - The ranking follows the cache size, not the model.
- Check 3 (real, Llama-3.2-3B, job 10771): own 78.9, BS^2 -> 16*BS 77.6, P + N_looser 57.2, LMETRIC 70.2.
- Check 2 on the GPUs (job 10773, Llama-3.1-8B capped at 79,792 KV tokens/GPU via --num-gpu-blocks-override, x1/x1.25 seeds 3-4; 25 / 50 / 75 % / mean):
  - LMETRIC 65.9 / 70.4 / 71.5 / 69.3 (full KV 85.5 / 73.4 / 71.9 / 76.9)
  - own #188 59.8 / 71.7 / 90.1 / 73.9 (full 92.9 / 92.4 / 89.6 / 91.6)
  - q14b 72.0 / 69.5 / 63.3 / 68.3 (full 85.2 / 71.2 / 63.8 / 73.4)
  - Preemptions x1 / x1.25: LMETRIC 22 / 1598, own 196 / 1940, q14b 249 / 700.
  - The cap removes the packing policy's lead where agents dominate (25 %: below LMETRIC, q14b best) and leaves it at 75 %. The simulator ranked 25 / 75 % the same but overstated the collapse (own 61.9 vs 73.9 real).
