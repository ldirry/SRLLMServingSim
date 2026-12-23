#!/usr/bin/env python3
"""Symbolic-regression search for an SLO-aware routing expression.

Genetic programming over expressions in P, BS, N_stricter, N_same, N_looser
(the router's CUSTOM policy, lower score wins). Fitness is the mean SLO
attainment over a small grid of training workloads, measured by running the
simulator. Each simulation costs ~2-3 min, so the search is built to make the
most of a few dozen of them:

* Human seeds: LMETRIC and the hand-written tier-penalty expressions start the
  population; runs that already exist (outputs/slo/knee) are imported, not redone.
* Semantic dedup: every candidate is scored on a fixed bank of synthetic routing
  situations; two expressions that pick the same instance everywhere (e.g.
  2*P*BS and P*BS) are the same policy and are simulated only once.
* Asynchronous successive halving (ASHA): a candidate first runs one workload
  (rung 0); only the top 1/ETA of each rung gets the next rung's workloads.
  Workers never wait for a generation barrier.
* Ablations (paper): --no-dedup simulates every new expression string (only exact
  repeats are skipped), --no-halving runs every candidate on all rungs at once, and
  --random-search replaces the variation operators by fresh random trees.
* Held-out check: after the time budget, the best expressions and the baselines
  run on seeds the search never saw.

Run inside the sim container from the repo root:
  nohup python3 scripts/sr_search.py --run-dir outputs/slo/sr/run1 \
      --budget-min 40 --jobs 6 > /dev/null 2>&1 &
Progress (one line per finished simulation, with a bar) goes to
<run-dir>/progress.log; ranking to leaderboard.txt; held-out table to final.txt.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_goodput import evaluate_csv, load_slos  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# Workload files, repo-relative (another model's workloads: e.g. workloads/slo/qwen3-8b)
WL_DIR = os.environ.get("SIM_WL_DIR", "workloads/slo").rstrip("/")

# --------------------------------------------------------------------------
# Search space
# --------------------------------------------------------------------------
VARS = ["P", "BS", "N_stricter", "N_same", "N_looser"]
TIER_VARS = ["N_stricter", "N_same", "N_looser"]
BINARY = ["add", "add", "mul", "mul", "sub", "pdiv"]       # weighted draw
UNARY = ["sqrtabs", "logabs", "square"]
CONSTS = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0]
MAX_SIZE, MAX_DEPTH = 19, 7

FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "pdiv": lambda a, b: a / b if abs(b) > 1e-12 else 1.0,   # same as router.py
    "sqrtabs": lambda x: math.sqrt(abs(x)),
    "logabs": lambda x: math.log1p(abs(x)),
    "square": lambda x: x * x,
}

# Rung r = workloads added at that rung; fitness at rung r = mean SLO% over
# rungs 0..r. Rung 0 is the crossover load where expressions differ most.
RUNGS = [
    ["mix-L1.5-s0"],
    ["mix-L1-s0", "mix-L2-s0"],
    ["mix-L1.5-s1", "mix-L1-s1", "mix-L2-s1"],
]
HOLDOUT = ["mix-L1-s3", "mix-L1.5-s3", "mix-L2-s3", "mix-L1-s4", "mix-L1.5-s4", "mix-L2-s4"]

LMETRIC_EXPR = "mul(P, BS)"
SRTIER_EXPR = "mul(P, add(BS, add(mul(8, N_looser), N_stricter)))"   # run 2 best = real `srtier`
# expression -> label of an existing run in --import-dir (no re-simulation)
IMPORTS = {
    LMETRIC_EXPR: "lmetric",
    "mul(P, add(BS, mul(4, add(N_stricter, N_looser))))": "mixsym",
    "mul(P, add(BS, mul(4, N_stricter)))": "protect",
    "mul(P, add(BS, mul(4, N_looser)))": "avoid",
    "add(P, BS)": "pplusbs",          # strongest tier-unaware simple rule (controls)
}
# Human-designed starting points (2-tier mix: N_looser > 0 only for chat
# requests, N_stricter > 0 only for agent requests).
HUMAN_SEEDS = [
    "mul(P, add(BS, mul(2, N_looser)))",                       # milder chat-avoids-agents
    "mul(P, add(BS, mul(8, N_looser)))",                       # stronger
    "mul(P, add(BS, mul(2, add(N_stricter, N_looser))))",      # milder segregation
    "mul(P, add(BS, add(mul(4, N_looser), N_stricter)))",      # asymmetric segregation
    "mul(mul(P, BS), add(1, N_looser))",                       # multiplicative penalty
    "mul(mul(P, BS), add(1, pdiv(N_looser, BS)))",             # penalty ~ fraction of other tier
    "mul(P, add(BS, pdiv(mul(16, N_looser), BS)))",            # penalty fades on crowded instances
    "mul(P, add(BS, mul(4, pdiv(N_looser, add(1, N_same)))))",  # other-tier : same-tier ratio
    "add(mul(P, BS), mul(2000, N_looser))",                    # additive (P-independent) penalty
    "mul(sqrtabs(P), add(BS, mul(4, N_looser)))",              # weaker P weight
    "mul(logabs(P), add(BS, mul(4, add(N_stricter, N_looser))))",
    "mul(P, sub(add(BS, mul(4, N_looser)), mul(0.5, N_same)))",  # same-tier attraction
    "mul(P, square(add(BS, mul(2, N_looser))))",               # convex in batch size
    # found in earlier runs / controls (2-tier mix)
    "mul(P, add(BS, add(mul(8, N_looser), N_stricter)))",      # run 2 best
    "add(add(N_looser, N_same), P)",                           # run 3 (unseeded) best
    "add(P, add(BS, mul(4, N_looser)))",                       # additive P + tier penalty
]


def to_str(t) -> str:
    if t[0] == "var":
        return t[1]
    if t[0] == "const":
        return f"{t[1]:.4g}"
    return f"{t[0]}({', '.join(to_str(c) for c in t[1:])})"


def struct_key(expr: str) -> str:
    """The expression with every constant replaced by 'c'. Candidates that differ only
    in a constant (const mutations: 1.31 / 1.51 / 1.74 * N_stricter) share it."""
    def k(t):
        if t[0] == "const":
            return "c"
        if t[0] == "var":
            return t[1]
        return f"{t[0]}({', '.join(k(c) for c in t[1:])})"
    return k(parse(expr))


def distinct(rows, n):
    """The first n of rows (best first) with distinct struct_key: the best constant of
    each structure. GPU validation then chooses among structures, not among constants
    the simulator already scores alike."""
    out, seen = [], set()
    for c in rows:
        key = struct_key(c.expr)
        if key not in seen:
            seen.add(key)
            out.append(c)
        if len(out) == n:
            break
    return out


def parse(s: str):
    def conv(n):
        if isinstance(n, ast.Call):
            return (n.func.id, *(conv(a) for a in n.args))
        if isinstance(n, ast.Name):
            return ("var", n.id)
        if isinstance(n, ast.Constant):
            return ("const", float(n.value))
        raise ValueError(f"unsupported node in {s!r}")
    return conv(ast.parse(s, mode="eval").body)


def nodes(t, path=()):
    yield path, t
    if t[0] not in ("var", "const"):
        for i, c in enumerate(t[1:], 1):
            yield from nodes(c, path + (i,))


def replace(t, path, new):
    if not path:
        return new
    lst = list(t)
    lst[path[0]] = replace(t[path[0]], path[1:], new)
    return tuple(lst)


def size(t) -> int:
    return sum(1 for _ in nodes(t))


def depth(t) -> int:
    return 1 if t[0] in ("var", "const") else 1 + max(depth(c) for c in t[1:])


def rand_leaf(rng, vars_=VARS):
    return ("const", rng.choice(CONSTS)) if rng.random() < 0.25 else ("var", rng.choice(vars_))


def rand_tree(rng, d, vars_=VARS):
    if d <= 1 or rng.random() < 0.3:
        return rand_leaf(rng, vars_)
    if rng.random() < 0.15:
        return (rng.choice(UNARY), rand_tree(rng, d - 1, vars_))
    return (rng.choice(BINARY), rand_tree(rng, d - 1, vars_), rand_tree(rng, d - 1, vars_))


# --------------------------------------------------------------------------
# Semantic signature: which instance(s) the expression picks in a fixed bank
# of synthetic 4-instance routing situations.
# --------------------------------------------------------------------------
def make_situations(n=600, seed=12345):
    rng = random.Random(seed)
    sits = []
    for _ in range(n):
        tier = rng.choice([1, 2])                      # incoming request's tier
        new = int(math.exp(rng.uniform(math.log(32), math.log(24000))))
        insts = []
        for _ in range(4):
            n1, n2 = rng.randint(0, 14), rng.randint(0, 26)   # chat / agent requests
            queued = rng.choice([0, 0, rng.randint(1, 3000), rng.randint(3000, 40000)])
            hit = rng.random() < 0.3
            P = queued + (max(1, int(new * rng.uniform(0.01, 0.3))) if hit else new)
            insts.append({"P": float(P), "BS": float(n1 + n2 + 1),
                          "N_same": float(n1 if tier == 1 else n2),
                          "N_stricter": float(n1 if tier == 2 else 0),
                          "N_looser": float(n2 if tier == 1 else 0)})
        sits.append(insts)
    return sits


SITUATIONS = make_situations()


def signature(t):
    """Tuple of argmin bitmasks, or None if invalid (non-finite / constant)."""
    code = compile(to_str(t), "<expr>", "eval")
    sig = []
    for insts in SITUATIONS:
        try:
            scores = [eval(code, {"__builtins__": {}, **FUNCS}, env) for env in insts]
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
        if not all(math.isfinite(s) for s in scores):
            return None
        lo = min(scores)
        tol = 1e-9 * max(1.0, abs(lo))
        sig.append(sum(1 << i for i, s in enumerate(scores) if s - lo <= tol))
    if all(m == 0b1111 for m in sig):                   # never discriminates
        return None
    return tuple(sig)


def sig_key(sig) -> str:
    return hashlib.sha1(bytes(sig)).hexdigest()[:12]


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------
class Cand:
    def __init__(self, cid, tree, origin, sig):
        self.id, self.tree, self.origin, self.sig = cid, tree, origin, sig
        self.expr = to_str(tree)
        self.size = size(tree)
        self.results: dict[str, dict] = {}
        self.pending: set[str] = set()
        self.promoted_to = 0
        self.policy = "CUSTOM"     # builtin policy name for references such as LOAD
        self.ref = False           # reference: simulated on every rung, never bred or ranked
        self.label = None

    def rung_done(self) -> int:
        r = -1
        for i in range(len(RUNGS)):
            if all(w in self.results for w in sum(RUNGS[: i + 1], [])):
                r = i
            else:
                break
        return r

    def fitness(self, r) -> float:
        tasks = sum(RUNGS[: r + 1], [])
        return sum(self.results[w]["slo_pct"] for w in tasks) / len(tasks)

    def best(self):
        r = self.rung_done()
        return (r, self.fitness(r) - 0.02 * self.size) if r >= 0 else (-1, 0.0)


def sim_id(expr: str) -> str:
    return hashlib.sha1(expr.encode()).hexdigest()[:10]


def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 99.0


_LAUNCH_LOCK = threading.Lock()
_last_launch = [0.0]


def _rss_gb(pid: int) -> float:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0.0


def run_sim(wl: str, policy: str, expr: str | None, out_csv: Path, args):
    """Simulate one (workload, policy), retrying crashes. Returns (rc, wall_s, peak_gb).

    rc -9999 = timeout, -9998 = RSS cap exceeded (both treated as a bad policy,
    not retried); any other non-zero rc is a crash and is retried once.
    """
    if out_csv.exists():
        return 0, 0.0, 0.0
    for attempt in range(2):
        rc, wall, gb = _run_sim_once(wl, policy, expr, out_csv, args)
        if rc in (0, -9999, -9998):
            break
    return rc, wall, gb


def _run_sim_once(wl, policy, expr, out_csv, args):
    tmp_csv = out_csv.with_name(out_csv.stem + ".part.csv")
    log = out_csv.with_suffix(".log")
    cmd = [sys.executable, "-m", "serving", "--cluster-config", args.cluster_config,
           "--dtype", "bfloat16", "--block-size", "16", "--request-routing-policy", policy,
           "--dataset", f"{WL_DIR}/{wl}.jsonl",
           "--output", str(tmp_csv.relative_to(REPO).as_posix()), "--log-interval", "1000"]
    env = dict(os.environ)
    if expr:
        env["ROUTING_EXPR"] = expr
    # Simultaneous starts crashed ASTRA-Sim at startup: stagger launches, and
    # never start into memory pressure.
    with _LAUNCH_LOCK:
        while mem_available_gb() < args.min_avail_gb:
            time.sleep(5)
        time.sleep(max(0.0, _last_launch[0] + args.stagger_s - time.time()))
        _last_launch[0] = time.time()
    t0 = time.time()
    peak = 0.0
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                rc = os.waitstatus_to_exitcode(status)
                break
            peak = max(peak, _rss_gb(proc.pid))
            killed = (-9999 if time.time() - t0 > args.timeout
                      else -9998 if peak > args.max_rss_gb else 0)
            if killed:
                os.killpg(proc.pid, signal.SIGKILL)
                _, status, ru = os.wait4(proc.pid, 0)
                rc = killed
                break
            time.sleep(1.0)
        proc.returncode = rc
    if rc == 0 and tmp_csv.exists():
        tmp_csv.replace(out_csv)
    return rc, time.time() - t0, max(peak, ru.ru_maxrss / 1024 ** 2)


class Search:
    def __init__(self, args):
        self.args = args
        self.rng = random.Random(args.seed)
        self.run_dir = (REPO / args.run_dir).resolve()
        self.sims_dir = self.run_dir / "sims"
        self.sims_dir.mkdir(parents=True, exist_ok=True)
        self.slos = {}
        self.cands: list[Cand] = []
        self.by_sig: dict[tuple, Cand] = {}
        self.seen: set = set()     # dedup keys: the signature, or (--no-dedup) the expression
        self.queue: list[tuple[Cand, str]] = []    # promoted tasks waiting for a worker
        # --seed-set none: start from random trees only; LMETRIC and LOAD are
        # simulated on every rung as references but never enter the population.
        # --seed-set lmetric / tierfree: P*BS (+ P+BS) and random trees.
        # All three use only generic GP operators (no tier-term templates).
        # --seed-set hints: P*BS and random trees like 'lmetric', plus the two
        # structural operators (template: P*(BS + f(tier counts, BS)); augment:
        # insert c*N_tier); no hand-written tier rules in the population.
        if args.seed_set in ("none", "lmetric", "tierfree", "hints"):
            self.human = []
            self.random_init = args.n_random
            self.ops = (list(self.OPS) if args.seed_set == "hints" else
                        [o for o in self.OPS if o[0] not in ("augment", "template")])
        else:
            self.human = list(HUMAN_SEEDS)
            self.random_init = 0
            self.ops = list(self.OPS)
        self.n_sims = self.n_failed = self.n_rejected = 0
        # variations dropped before simulation (search-cost table of the paper)
        self.n_dup = self.n_oversize = 0
        self.t0 = time.time()
        self.progress = (self.run_dir / "progress.log").open("a", buffering=1)
        # one line per finished simulation, for the convergence plot
        self.history = (self.run_dir / "history.jsonl").open("a", buffering=1)
        (self.run_dir / "search.json").write_text(json.dumps(
            {"seed_set": args.seed_set, "n_random": args.n_random, "seed": args.seed,
             "budget_min": args.budget_min, "jobs": args.jobs, "eta": args.eta,
             "rungs": RUNGS, "vars": VARS, "ops": self.ops, "parsimony": 0.02,
             "max_size": MAX_SIZE, "max_depth": MAX_DEPTH,
             "dedup": not args.no_dedup, "halving": not args.no_halving,
             "random_search": args.random_search,
             "calibration": os.environ.get("SIM_CALIBRATION") or None,
             "cluster_config": args.cluster_config}, indent=1))

    # ---------------------------------------------------------------- utils
    def log(self, msg):
        self.progress.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    def slo_table(self, wl):
        if wl not in self.slos:
            self.slos[wl] = load_slos(REPO / WL_DIR / f"{wl}.jsonl", 0)
        return self.slos[wl]

    def score(self, wl, csv: Path):
        try:
            r = evaluate_csv(csv, self.slo_table(wl))
        except (SystemExit, Exception) as exc:  # incomplete / corrupt CSV
            self.log(f"   eval failed {csv.name}: {exc}")
            return None
        return {"slo_pct": r["slo_pct"], "ttft_pct": r["ttft_pct"], "tpot_pct": r["tpot_pct"],
                "goodput_rps": r["goodput_rps"], "mean_ttft": r["mean_ttft"],
                "mean_tpot": r["mean_tpot"], "p99_ttft": r["p99_ttft"], "p99_tpot": r["p99_tpot"],
                "tiers": {str(k): v["slo_pct"] for k, v in r["tiers"].items()}}

    def add_cand(self, tree, origin) -> Cand | None:
        if size(tree) > MAX_SIZE or depth(tree) > MAX_DEPTH:
            self.n_oversize += 1
            return None
        sig = signature(tree)
        if sig is None:
            self.n_rejected += 1
            return None
        # semantic dedup: same routing decisions as an earlier candidate; without it
        # (ablation) only an identical expression string, which would reuse its CSVs
        key = ("expr", to_str(tree)) if self.args.no_dedup else sig
        if key in self.seen:
            self.n_dup += 1
            return None
        c = Cand(len(self.cands), tree, origin, sig)
        self.cands.append(c)
        self.seen.add(key)
        self.by_sig.setdefault(sig, c)
        return c

    def csv_for(self, c: Cand, wl: str) -> Path:
        return self.sims_dir / f"{wl}__{sim_id(c.expr)}.csv"

    # ------------------------------------------------------------- seeding
    def import_csv(self, wl, label, dst: Path) -> bool:
        """Copy an existing <wl>__<label>.csv from any --import-dir to dst."""
        if dst.exists():
            return True
        for d in self.args.import_dir:
            src = (REPO / d).resolve() / f"{wl}__{label}.csv"
            if src.exists():
                shutil.copyfile(src, dst)
                return True
        return False

    def import_baselines(self):
        none = self.args.seed_set == "none"
        for expr, label in IMPORTS.items():
            if self.args.seed_set in ("lmetric", "none", "hints") and expr != LMETRIC_EXPR:
                continue
            if self.args.seed_set == "tierfree" and expr not in (LMETRIC_EXPR, "add(P, BS)"):
                continue
            c = self.add_cand(parse(expr), f"{'ref' if none else 'import'}:{label}")
            assert c is not None, expr
            c.label, c.ref = label, none
        # LOAD (builtin, not an expression): reference line for every rung
        c = Cand(len(self.cands), ("var", "LOAD"), "ref:load", None)
        c.policy, c.ref, c.label = "LOAD", True, "load"
        self.cands.append(c)
        for c in self.cands:
            for wl in sum(RUNGS, []):
                dst = self.csv_for(c, wl)
                self.import_csv(wl, c.label, dst)
                if dst.exists():
                    res = self.score(wl, dst)
                    if res:
                        c.results[wl] = res
            c.promoted_to = c.rung_done()
        # Baselines without an importable CSV (e.g. a fresh calibration) are
        # simulated first, on all rungs, so every rung has its LMETRIC reference.
        for c in [c for c in self.cands if c.origin.startswith(("import", "ref"))]:
            todo = [wl for wl in sum(RUNGS, []) if wl not in c.results]
            self.queue += [(c, wl) for wl in todo]
            if todo:
                c.promoted_to = len(RUNGS) - 1
        if self.queue:
            self.log(f"   {len(self.queue)} baseline sims queued (no CSV to import)")
        self.lmetric = self.by_sig[signature(parse(LMETRIC_EXPR))]
        self.log(f"{sum(c.origin.startswith(('import', 'ref')) for c in self.cands)} baselines "
                 f"({', '.join(c.label for c in self.cands)}); LMETRIC rung fitness "
                 + ", ".join(f"r{r}={self.lmetric.fitness(r):.1f}"
                             for r in range(self.lmetric.rung_done() + 1)))

    def lm(self, r) -> float:
        """LMETRIC's fitness at rung r (nan while its runs are pending)."""
        L = self.lmetric
        return L.fitness(r) if L.rung_done() >= r else float("nan")

    # ---------------------------------------------------------- scheduling
    def promotable(self, c: Cand) -> bool:
        r = c.rung_done()
        if c.ref or r < 0 or r + 1 >= len(RUNGS) or c.pending or c.promoted_to > r:
            return False
        peers = sorted((x.fitness(r) for x in self.cands if x.rung_done() >= r and not x.ref),
                       reverse=True)
        k = max(1, math.ceil(len(peers) / self.args.eta))
        return c.fitness(r) >= peers[k - 1]

    def next_job(self):
        if not self.queue:
            for c in sorted(self.cands, key=lambda x: x.best(), reverse=True):
                if self.promotable(c):
                    c.promoted_to = c.rung_done() + 1
                    for wl in RUNGS[c.promoted_to]:
                        if wl not in c.results:
                            self.queue.append((c, wl))
                    self.log(f"   promote #{c.id} to rung {c.promoted_to}: {c.expr}")
                    break
        if self.queue:
            return self.queue.pop(0)
        c = None
        while c is None and self.human:
            c = self.add_cand(parse(self.human.pop(0)), "human")
        while c is None and self.random_init > 0:   # ramped random initial population
            self.random_init -= 1
            for _ in range(200):
                c = self.add_cand(rand_tree(self.rng, self.rng.choice([3, 4, 5])), "random-init")
                if c:
                    break
        if c is None and self.args.random_search:   # ablation: no variation, fresh random trees
            for _ in range(200):
                c = self.add_cand(rand_tree(self.rng, self.rng.choice([3, 4, 5])), "random")
                if c:
                    break
        if c is None:
            c = self.offspring()
        if c is None:
            return None
        if self.args.no_halving:   # ablation: every candidate runs the whole training set
            c.promoted_to = len(RUNGS) - 1
            rest = sum(RUNGS, [])
            self.queue += [(c, wl) for wl in rest[1:]]
            return c, rest[0]
        # every rung-0 workload, not just the first: with several (one per regime, e.g.
        # w600c25 + w600c75) a candidate otherwise never completes rung 0, is never ranked
        # or bred, and the search stops once the initial population is simulated (job 10680)
        self.queue += [(c, wl) for wl in RUNGS[0][1:]]
        return c, RUNGS[0][0]

    # ------------------------------------------------------------ variation
    def parent_pool(self):
        r1 = sorted((c for c in self.cands if c.rung_done() >= 1 and not c.ref),
                    key=lambda c: c.fitness(1) - 0.02 * c.size, reverse=True)[:10]
        if len(r1) < 6:
            r0 = sorted((c for c in self.cands if c.rung_done() == 0 and not c.ref),
                        key=lambda c: c.fitness(0) - 0.02 * c.size, reverse=True)
            r1 += r0[: 6 - len(r1)]
        return r1

    def tournament(self, pool, k=3):
        return pool[min(self.rng.randrange(len(pool)) for _ in range(k))]

    def mutate(self, op, t, other):
        rng = self.rng
        paths = [p for p, _ in nodes(t)]
        if op == "xover":
            src = rng.choice([n for _, n in nodes(other)])
            return replace(t, rng.choice(paths), src)
        if op == "subtree":
            return replace(t, rng.choice(paths), rand_tree(rng, 3))
        if op == "point":
            p = rng.choice(paths)
            n = dict(nodes(t))[p]
            if n[0] == "var":
                new = ("var", rng.choice([v for v in VARS if v != n[1]]))
            elif n[0] == "const":
                new = ("const", rng.choice([c for c in CONSTS if c != n[1]]))
            elif len(n) == 3:
                new = (rng.choice([f for f in set(BINARY) if f != n[0]]), n[1], n[2])
            else:
                new = (rng.choice([f for f in UNARY if f != n[0]]), n[1])
            return replace(t, p, new)
        if op == "const":
            cps = [p for p, n in nodes(t) if n[0] == "const"]
            if not cps:   # no constant: fall back to a tier-term insert, or (ablation) a point mutation
                if not any(o == "augment" for o, _ in self.ops):
                    return self.mutate("point", t, other)
                op = "augment"
            else:
                p = rng.choice(cps)
                v = dict(nodes(t))[p][1] * math.exp(rng.gauss(0.0, 0.7))  # log-normal step
                return replace(t, p, ("const", float(f"{v:.3g}")))
        if op == "augment":   # add a tier term somewhere: n -> n + c*N or n*(1 + c*N)
            p = rng.choice(paths)
            n = dict(nodes(t))[p]
            term = ("mul", ("const", rng.choice(CONSTS)), ("var", rng.choice(TIER_VARS)))
            new = ("add", n, term) if rng.random() < 0.6 else ("mul", n, ("add", ("const", 1.0), term))
            return replace(t, p, new)
        if op == "template":  # P-weighted load + learned tier penalty
            pen = rand_tree(rng, 3, vars_=TIER_VARS + ["BS"])
            return ("mul", ("var", "P"), ("add", ("var", "BS"), pen))
        if op == "hoist":
            return rng.choice([n for _, n in nodes(t)])
        raise ValueError(op)

    OPS = [("xover", 25), ("subtree", 12), ("point", 12), ("const", 20),
           ("augment", 14), ("template", 12), ("hoist", 5)]

    def offspring(self):
        pool = self.parent_pool()
        if not pool:
            return None
        ops, weights = zip(*self.ops)
        for _ in range(400):
            op = self.rng.choices(ops, weights)[0]
            a, b = self.tournament(pool), self.tournament(pool)
            c = self.add_cand(self.mutate(op, a.tree, b.tree), f"{op}(#{a.id}" +
                              (f",#{b.id})" if op == "xover" else ")"))
            if c:
                return c
        return self.add_cand(rand_tree(self.rng, 5), "random")

    # --------------------------------------------------------------- report
    def bar(self, frac, width=24):
        n = int(round(min(1.0, frac) * width))
        return "[" + "#" * n + "-" * (width - n) + "]"

    def leaderboard(self):
        rows = sorted((c for c in self.cands if c.rung_done() >= 0 and not c.ref),
                      key=lambda c: c.best(), reverse=True)
        refs = [c for c in self.cands if c.ref and c.rung_done() >= 0]
        lines = [f"{'id':>4} {'rung':>4} {'fit%':>6} {'dLM':>6} {'size':>4}  "
                 + " ".join(f"{w:>11}" for w in sum(RUNGS, [])) + "  expression (origin)"]
        for c in rows[:25] + refs:
            r = c.rung_done()
            per = " ".join(f"{c.results[w]['slo_pct']:>11.1f}" if w in c.results else f"{'':>11}"
                           for w in sum(RUNGS, []))
            lines.append(f"{c.id:>4} {r:>4} {c.fitness(r):>6.1f} {c.fitness(r) - self.lm(r):>+6.1f} "
                         f"{c.size:>4}  {per}  {c.expr}  ({c.origin})")
        (self.run_dir / "leaderboard.txt").write_text("\n".join(lines) + "\n")
        (self.run_dir / "candidates.json").write_text(json.dumps(
            [{"id": c.id, "expr": c.expr, "origin": c.origin, "size": c.size, "ref": c.ref,
              "policy": c.policy, "rung": c.rung_done(), "results": c.results}
             for c in self.cands], indent=1))
        return rows

    def status(self, line):
        el = (time.time() - self.t0) / 60
        rows = self.leaderboard()
        rate = self.n_sims / max(el, 1e-6)
        est = int(self.n_sims + rate * max(0.0, self.args.budget_min - el))
        top = rows[0] if rows else None
        best = (f"best r{top.rung_done()} #{top.id} {top.fitness(top.rung_done()):.1f}% "
                f"({top.fitness(top.rung_done()) - self.lm(top.rung_done()):+.1f} vs LMETRIC)"
                if top else "")
        nr = [sum(1 for c in self.cands if c.rung_done() >= r) for r in range(len(RUNGS))]
        self.log(f"{self.bar(el / self.args.budget_min)} sims {self.n_sims}/~{est} | "
                 f"{el:.0f}/{self.args.budget_min:.0f} min | cands r0/r1/r2 "
                 f"{'/'.join(map(str, nr))} | {best} | {line}")

    # ----------------------------------------------------------------- main
    def search(self):
        self.import_baselines()
        self.log(f"SEARCH start: budget {self.args.budget_min} min, {self.args.jobs} parallel, "
                 f"rungs {RUNGS}, eta {self.args.eta}")
        inflight = {}
        with ThreadPoolExecutor(max_workers=self.args.jobs) as ex:
            while True:
                searching = (time.time() - self.t0) / 60 < self.args.budget_min
                while searching and len(inflight) < self.args.jobs:
                    if mem_available_gb() < self.args.min_avail_gb:
                        self.log(f"   memory gate: {mem_available_gb():.1f} GB available, waiting")
                        break
                    job = self.next_job()
                    if job is None:
                        break
                    c, wl = job
                    c.pending.add(wl)
                    fut = ex.submit(run_sim, wl, c.policy, c.expr if c.policy == "CUSTOM" else None,
                                    self.csv_for(c, wl), self.args)
                    inflight[fut] = (c, wl)
                if not inflight:
                    break
                done, _ = wait(inflight, timeout=20, return_when=FIRST_COMPLETED)
                for fut in done:
                    c, wl = inflight.pop(fut)
                    c.pending.discard(wl)
                    rc, wall, gb = fut.result()
                    self.n_sims += wall > 0
                    res = self.score(wl, self.csv_for(c, wl)) if rc == 0 else None
                    if res is None:
                        self.n_failed += 1
                        res = {"slo_pct": 0.0, "failed": {-9999: "timeout", -9998: "rss-cap"}.get(rc, f"rc={rc}")}
                    c.results[wl] = res
                    r = c.rung_done()
                    self.history.write(json.dumps(
                        {"t_min": round((time.time() - self.t0) / 60, 2), "id": c.id, "wl": wl,
                         "slo": res["slo_pct"], "rung": r,
                         "fit": round(c.fitness(r), 3) if r >= 0 else None,
                         "ref": c.label if c.ref else None, "expr": c.expr}) + "\n")
                    tag = res.get("failed") or f"{res['slo_pct']:.1f}%"
                    self.status(f"#{c.id} {wl} {tag} ({wall:.0f}s, {gb:.2f} GB) {c.expr}")
        self.log(f"SEARCH done: {self.n_sims} sims, {len(self.cands)} candidates, "
                 f"{self.n_failed} failed sims, {self.n_rejected} invalid expressions rejected, "
                 f"{self.n_dup} duplicates skipped, {self.n_oversize} over the size limit")
        (self.run_dir / "search_stats.json").write_text(json.dumps(
            {"sims": self.n_sims, "candidates": len(self.cands), "failed_sims": self.n_failed,
             "invalid": self.n_rejected, "duplicates_skipped": self.n_dup,
             "oversize": self.n_oversize, "wall_min": round((time.time() - self.t0) / 60, 1),
             "jobs": self.args.jobs}, indent=1))

    def write_winner(self):
        """winner.txt = best searched expression other than srtier (the one
        already deployed); winner.json records where srtier itself ranked."""
        rows = [c for c in self.leaderboard() if not c.origin.startswith(("import", "ref"))]
        # with hand-written seeds, srtier (already deployed) is not a new result
        srt = to_str(parse(SRTIER_EXPR)) if self.args.seed_set == "human" else None
        new = [c for c in rows if c.expr != srt]
        if not new:
            self.log("no searched candidate finished rung 0; no winner")
            return rows
        w = new[0]
        r = w.rung_done()
        rank_srtier = next((i for i, c in enumerate(rows) if c.expr == srt), None)
        info = {"expr": w.expr, "id": w.id, "origin": w.origin, "rung": r,
                "fitness": w.fitness(r), "lmetric_fitness": self.lm(r),
                "winner_rank": rows.index(w), "srtier_rank": rank_srtier,
                "rungs": RUNGS, "seed_set": self.args.seed_set,
                "calibration": os.environ.get("SIM_CALIBRATION") or None,
                "cluster_config": self.args.cluster_config}
        (self.run_dir / "winner.txt").write_text(w.expr + "\n")
        (self.run_dir / "winner.json").write_text(json.dumps(info, indent=1))
        # GPU validation (deploy/sim/submit_paper.sh): the top --finalists by TRAINING fitness
        # go to the real cluster on a validation seed; scripts/select_validated.py picks
        # SymRoute among them. Ranked on training workloads only, never on held-out ones.
        top = (distinct(new, self.args.finalists) if self.args.distinct_finalists
               else new[: self.args.finalists])
        for k, c in enumerate(top, 1):
            (self.run_dir / f"top{k}.txt").write_text(c.expr + "\n")
        (self.run_dir / "top.json").write_text(json.dumps(
            [{"rank": k, "id": c.id, "expr": c.expr, "size": c.size, "rung": c.rung_done(),
              "fitness": c.fitness(c.rung_done()), "lmetric_fitness": self.lm(c.rung_done())}
             for k, c in enumerate(top, 1)], indent=1))
        self.log(f"WINNER #{w.id} {w.expr}: rung {r} fitness {w.fitness(r):.1f} "
                 f"(LMETRIC {self.lm(r):.1f}); srtier rank {rank_srtier}")
        return rows

    def holdout(self):
        rows = self.write_winner()
        srt = to_str(parse(SRTIER_EXPR)) if self.args.seed_set == "human" else None
        rows = [c for c in rows if c.expr != srt]
        finalists = (distinct(rows, self.args.finalists) if self.args.distinct_finalists
                     else rows[: self.args.finalists])
        pols = [("LMETRIC", "LMETRIC", None), ("LOAD", "LOAD", None),
                ("srtier", "CUSTOM", SRTIER_EXPR)]
        pols += [(IMPORTS[e], "CUSTOM", e) for e in IMPORTS if e != LMETRIC_EXPR
                 and IMPORTS[e] in ("mixsym", "avoid", "pplusbs")]
        for ref in self.args.holdout_ref:
            label, _, expr = ref.partition("=")
            parse(expr)   # fail early on a bad expression
            pols.append((label, "CUSTOM", expr))
        pols += [(f"sr#{c.id}", "CUSTOM", c.expr) for c in finalists]
        wls = [w for w in self.args.holdout if (REPO / WL_DIR / f"{w}.jsonl").exists()]
        hdir = self.run_dir / "holdout"
        hdir.mkdir(exist_ok=True)
        jobs = [(w, p) for w in wls for p in pols]
        self.log(f"HOLDOUT start: {len(jobs)} sims ({len(pols)} policies x {len(wls)} workloads)")
        res: dict[tuple, dict] = {}
        n = 0
        with ThreadPoolExecutor(max_workers=self.args.jobs) as ex:
            futs = {}
            for w, (label, pol, expr) in jobs:
                csv = hdir / f"{w}__{label.replace('#', '')}.csv"
                if not label.startswith("sr#"):   # baseline run may already exist
                    self.import_csv(w, label.lower(), csv)
                futs[ex.submit(run_sim, w, pol, expr, csv, self.args)] = (w, label, csv)
            pending = set(futs)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    w, label, csv = futs[fut]
                    rc, wall, gb = fut.result()
                    n += 1
                    r = self.score(w, csv) if rc == 0 else None
                    res[(w, label)] = r or {"slo_pct": 0.0, "failed": True}
                    tag = f"{r['slo_pct']:.1f}%" if r else f"FAILED rc={rc}"
                    self.log(f"{self.bar(n / len(jobs))} holdout {n}/{len(jobs)} | "
                             f"{w} / {label} {tag} ({wall:.0f}s)")
        self.write_final(wls, pols, res, finalists)

    def write_final(self, wls, pols, res, finalists):
        out = ["Held-out evaluation (seeds never seen by the search)", ""]
        tiers = sorted({t for r in res.values() for t in r.get("tiers", {})}, key=int)
        out.append(f"{'policy':<10} {'SLO%':>6} {'dLM pp':>12} " + " ".join(f"{w:>11}" for w in wls)
                   + "".join(f" {'T' + t + '%':>6}" for t in tiers)
                   + f" {'TTFTms':>7} {'TPOTms':>7} {'gput/s':>7} {'L@90%':>7} {'L@95%':>7}")
        base = {w: res[(w, "LMETRIC")]["slo_pct"] for w in wls}
        for label, _, expr in pols:
            rs = [res[(w, label)] for w in wls]
            slo = [r["slo_pct"] for r in rs]
            d = [s - base[w] for s, w in zip(slo, wls)]
            dm = sum(d) / len(d)
            ds = (sum((x - dm) ** 2 for x in d) / max(1, len(d) - 1)) ** 0.5
            ok = [r for r in rs if "tiers" in r]

            def avg(f):
                return sum(f(r) for r in ok) / len(ok) if ok else float("nan")
            out.append(f"{label:<10} {sum(slo) / len(slo):>6.1f} {dm:>+6.1f}±{ds:<4.1f} "
                       + " ".join(f"{s:>11.1f}" for s in slo)
                       + "".join(f" {avg(lambda r, t=t: r['tiers'].get(t, 0)):>6.1f}" for t in tiers)
                       + f" {avg(lambda r: r['mean_ttft']):>7.0f} {avg(lambda r: r['mean_tpot']):>7.1f}"
                         f" {avg(lambda r: r['goodput_rps']):>7.3f}"
                         f" {max_load_at(wls, slo, 90):>7} {max_load_at(wls, slo, 95):>7}")
        out += ["", "L@90% / L@95% = DistServe goodput: highest load multiplier with >= 90% / 95% "
                "SLO attainment (mean over seeds), linearly interpolated between tested loads."]
        out += ["", "Expressions:"] + [f"  {label}: {expr or ('P*BS' if pol == 'LMETRIC' else pol) + ' (builtin)'}"
                                     for label, pol, expr in pols]
        (self.run_dir / "final.txt").write_text("\n".join(out) + "\n")
        (self.run_dir / "holdout.json").write_text(json.dumps(
            {f"{w}__{label}": r for (w, label), r in res.items()}, indent=1))
        self.log("HOLDOUT done, table in final.txt")


def max_load_at(wls, slo, thr) -> str:
    """Highest load with mean SLO% >= thr, interpolated; wls named mix*-L<x>-s<seed>."""
    by = {}
    for w, s in zip(wls, slo):
        try:
            load = float(w.split("-L")[1].split("-s")[0])
        except (IndexError, ValueError):
            return "-"
        by.setdefault(load, []).append(s)
    pts = sorted((x, sum(v) / len(v)) for x, v in by.items())
    if not pts:
        return "-"
    if pts[0][1] < thr:
        return f"<{pts[0][0]:g}"
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y1 < thr:
            return f"{x0 + (x1 - x0) * (y0 - thr) / (y0 - y1):.2f}"
    return f">={pts[-1][0]:g}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default="outputs/slo/sr/run1")
    p.add_argument("--import-dir", nargs="+", default=["outputs/slo/knee"],
                   help="dirs with existing <workload>__<label>.csv baseline runs")
    p.add_argument("--rungs", default=None,
                   help="override RUNGS: workloads of a rung comma-separated, rungs "
                        "separated by '|', e.g. 'mix-L1.25-s0|mix-L1-s0,mix-L0.75-s0'")
    p.add_argument("--holdout", default=",".join(HOLDOUT),
                   help="comma-separated held-out workloads")
    p.add_argument("--cluster-config", default="configs/cluster/A40_4_instances.json")
    p.add_argument("--budget-min", type=float, default=40.0, help="search phase wall time")
    # ~0.3-0.5 GB peak RSS per sim on these workloads; the memory gate keeps
    # MemAvailable above --min-avail-gb before each launch.
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--min-avail-gb", type=float, default=1.5)
    p.add_argument("--timeout", type=float, default=600.0, help="per-sim kill (s)")
    p.add_argument("--max-rss-gb", type=float, default=1.2, help="per-sim kill (normal: <=0.5)")
    p.add_argument("--stagger-s", type=float, default=4.0, help="min gap between sim launches")
    p.add_argument("--eta", type=float, default=3.0, help="ASHA: top 1/eta promoted")
    p.add_argument("--finalists", type=int, default=3)
    p.add_argument("--no-distinct-finalists", dest="distinct_finalists", action="store_false",
                   help="finalists = plain top N (default: top N distinct structures, one "
                        "constant each)")
    p.add_argument("--holdout-ref", action="append", default=[], metavar="LABEL=EXPR",
                   help="extra reference expression in the held-out table (e.g. an earlier "
                        "winner); its CSVs are imported from --import-dir as <wl>__<label>.csv "
                        "when they exist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-holdout", action="store_true")
    p.add_argument("--seed-set", choices=["none", "human", "lmetric", "tierfree", "hints"],
                   default="human",
                   help="none = random trees only (LMETRIC/LOAD only as references); "
                        "human = hand-written tier-aware seeds; "
                        "lmetric = P*BS + random trees, generic operators; "
                        "tierfree = same, but the search may only use P and BS; "
                        "hints = lmetric + the structural operators template "
                        "(P*(BS + f(tier counts))) and augment (insert c*N_tier)")
    p.add_argument("--no-dedup", action="store_true",
                   help="ablation: no semantic deduplication (only identical expressions skipped)")
    p.add_argument("--no-halving", action="store_true",
                   help="ablation: no successive halving, every candidate runs every rung")
    p.add_argument("--random-search", action="store_true",
                   help="ablation: new candidates are random trees instead of offspring")
    p.add_argument("--n-random", type=int, default=None,
                   help="random initial trees (none/lmetric/tierfree); default: --jobs for "
                        "none (one per worker), 10 otherwise")
    args = p.parse_args()
    if args.n_random is None:
        args.n_random = max(10, args.jobs) if args.seed_set in ("none", "hints") else 10
    args.holdout = [w for w in args.holdout.split(",") if w]
    if args.seed_set == "tierfree":
        VARS[:] = ["P", "BS"]          # in place: rand_leaf/rand_tree defaults alias VARS
    if args.rungs:
        RUNGS[:] = [[w for w in r.split(",") if w] for r in args.rungs.split("|")]
    s = Search(args)
    s.search()
    if args.skip_holdout:
        s.write_winner()
    else:
        s.holdout()


if __name__ == "__main__":
    main()
