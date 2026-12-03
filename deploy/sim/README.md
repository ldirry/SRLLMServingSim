# Calibrated simulator + symbolic regression on the cluster (CPU job)

Stage 2 of the sim-to-real pipeline:

```
real run (deploy/real, GPUs)  ->  calibrate simulator  ->  SR on calibrated simulator  ->  real run of the winner
   LOAD, LMETRIC, srtier            fit on LOAD+LMETRIC        ~60 sims in parallel           srnew vs LOAD, LMETRIC,
   (router fix included)            seed 3; validate on        training seeds 0-2,            srtier (baselines copied
                                    seed 4 and on srtier       held out seeds 3-4             from the first run)
```

`run_sim_sr.sh` runs the middle two stages as one SLURM job without GPUs, and at
the end submits the GPU job for the winner (`CHAIN_REAL=1`, the default).

## Usage

```bash
# login node, once (internet; no apptainer needed there)
cd ~/SRLLMServingSim && git pull
bash deploy/sim/run_sim_sr.sh setup         # downloads: image tarball (crane), wheels, ASTRA-Sim sources
bash deploy/real/run_real_eval.sh setup     # rebuilds the routers, incl. router-srnew (sr-expr-q)

# CPU job, after the real run with the router fix has finished
sbatch --dependency=afterok:<real-jobid> deploy/sim/run_sim_sr.sh

# paper run: SR from scratch on the calibrated simulator (2 h search), then the
# GPU job with its winner (srnew), and the PolyServe GPU job
bash deploy/sim/submit_sr_scratch.sh
# ABLATION=1: also the same search on the uncalibrated simulator (srnocal)
```

SR "from scratch" (`SR_SEED_SET=none`, the default) starts from random
expressions only, one per parallel simulation, and uses only generic GP
operators (crossover, subtree, point, constant, hoist). LMETRIC and LOAD are
simulated on every rung as reference lines but never enter the population. The
older seeded mode (`human`) started from hand-written tier-aware expressions.

The real run defaults to the newest directory under `~/sr_real/runs` that has
LOAD and LMETRIC CSVs (override with `REAL_RUN=`). If you exported `MODEL_ID`
for the real setup, export it for this job as well; the chained GPU job
inherits it.

## Settings (environment)

| variable | default | |
|---|---|---|
| `STAGES` | `calibrate validate sr real` | subset, e.g. `validate sr real` with `CALIBRATION=configs/calibration/real_10619.json` |
| `JOBS` | cpus − 4 (60) | parallel simulations |
| `CAL_ROUNDS` | 4 | coordinate-search rounds (11 candidates × 8 sims each) |
| `SR_BUDGET_MIN` | 180 | search phase; the held-out evaluation comes after |
| `SR_RUNGS` | L1-s0 → L0.75/L1.25-s0 → 4 loads s1 → 4 loads s2 | successive-halving rungs |
| `SR_SEED_SET` | `none` | `none` = from scratch (random trees), `human` = hand-written seeds, `lmetric` = P*BS + random trees, `tierfree` = only P and BS |
| `SR_SEED` / `SR_N_RANDOM` | 0 / `JOBS` | GP random seed (same seed = same initial population); random initial trees |
| `CALIBRATION` | empty | JSON (skips `calibrate`), or `none` for the uncalibrated simulator |
| `SR_LABEL` | `srnew` | label of this job's winner in the GPU job (`srnew` or `srnocal`) |
| `REAL_EXTRA` | empty | more winners for the same GPU job, `label=path/winner.txt ...` |
| `IMPORT_DIR` | this job's `calib/validate` | held-out baseline CSVs, e.g. `outputs/cluster/10622/calib/validate` when skipping `validate` |
| `CLUSTER_CONFIG` | `A40_4_instances_realkv.json` | KV capacity of the real engines |
| `CHAIN_REAL` | 1 | submit the srnew GPU job at the end |

Apptainer exists only on the compute node, and the compute node may have no
internet. So `setup` only downloads, on the login node. The job then finishes
the setup on the compute node, about 10–15 min on the first run and skipped
after that: it builds the `.sif` from the tarball, installs the wheels offline,
builds ASTRA-Sim and runs a 40-request smoke test. Chakra is imported from its
source tree, because pip-installing it needs git and network access. To test
that part before the real job:
`srun -p nvidiaA40 -c 16 --mem=32G -t 1:00:00 bash deploy/sim/run_sim_sr.sh setup-node`.

Every simulator runs with one BLAS/OpenMP thread, and ASTRA-Sim's per-run input
files go to node-local `$TMPDIR` instead of the NFS home. Without both, 60
parallel simulations each took 45–60 min instead of about 2 min (job 10620).

Expected time: setup about 10 min, mostly the image download. The job takes
about 1 h for calibration and validation, 3 h for the search and 10 min for the
held-out runs.

## Outputs (`outputs/cluster/<jobid>/`)

- `calib/best.json`: the fitted calibration. `calibration_validation.txt`
  compares the simulator with the real run, calibrated and uncalibrated, on the
  fit set, on held-out seed 4 and on held-out srtier.
- `sr/leaderboard.txt`, `sr/progress.log`, `sr/candidates.json`: the search.
- `sr/final.txt`: held-out seeds 3 and 4 in the calibrated simulator, with
  LMETRIC, LOAD, srtier and the top 3 new expressions. Columns: SLO %, Δ vs
  LMETRIC, per tier, TTFT, TPOT, goodput, and DistServe goodput (L@90%, L@95%).
- `sr/winner.txt`: the best new expression (in the seeded mode excluding srtier
  itself; `sr/winner.json` records where srtier ranked).
- `sr/convergence.png/.pdf/.csv`: SLO attainment of every candidate on the
  first-rung workload and the best so far on the full training set, against
  simulations finished, with LMETRIC and LOAD as reference lines
  (`scripts/plot_sr_convergence.py`; data from `sr/history.jsonl`).

These are the same workloads (byte-identical, checked in setup) and SLOs as
the real run, so the final real report compares all four policies on equal
terms.
