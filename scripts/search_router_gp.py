#!/usr/bin/env python3
"""
Genetic-programming search for multi-SLO goodput-optimal LLMServingSim routing.

Default feature set (non-oracle, tier-count agnostic):
    P, BS, N_stricter, N_same, N_looser

Example:
    python scripts/search_router_gp.py \
      --cluster-config configs/cluster/A40_4_instances.json \
      --dataset workloads/qwen_coder_slo.jsonl \
      --num-reqs 1200 \
      --warmup-reqs 200 \
      --population 16 \
      --generations 10 \
      --workers 8 \
      --objective smooth_goodput
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from deap import algorithms, base, creator, gp, tools


EPS = 1e-12


def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def mul(a, b):
    return a * b


def pdiv(a, b):
    return a / b if abs(b) > EPS else 1.0


def sqrtabs(x):
    return math.sqrt(abs(x))


def logabs(x):
    return math.log1p(abs(x))


def square(x):
    return x * x


def absval(x):
    return abs(x)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class SimulatorEvaluator:
    def __init__(self, args):
        self.args = args
        self.repo_root = Path(args.repo_root).resolve()
        self.workdir = (self.repo_root / args.workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.cluster_config_path = (self.repo_root / args.cluster_config).resolve()
        self.dataset_path = (self.repo_root / args.dataset).resolve()
        self.cluster_config_sha256 = self._file_fingerprint(self.cluster_config_path)
        self.dataset_sha256 = self._file_fingerprint(self.dataset_path)

        self.router_path = self.repo_root / "serving" / "core" / "router.py"
        self.router_sha256 = (
            self._file_fingerprint(self.router_path)
            if self.router_path.exists()
            else "missing"
        )

        # Load per-request SLO targets once from dataset JSONL
        self.req_slos = self._load_dataset_slos(self.dataset_path, args.num_reqs)

        self.cache_path = self.workdir / "evaluations.jsonl"
        self.cache = {}
        self._cache_lock = threading.Lock()
        self._print_lock = threading.Lock()
        self._load_cache()

    @staticmethod
    def _load_dataset_slos(path: Path, num_reqs: int) -> dict[int, dict]:
        slos: dict[int, dict] = {}
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if num_reqs > 0 and idx >= num_reqs:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rid = int(row.get("request_id", idx))
                slos[rid] = {
                    "slo_tier": int(row.get("slo_tier", 2)),
                    "ttft_slo_ms": float(row.get("ttft_slo_ms", 2000.0)),
                    "tpot_slo_ms": float(row.get("tpot_slo_ms", 100.0)),
                    "arrival_time_ns": int(row.get("arrival_time_ns", 0)),
                }
        return slos

    @staticmethod
    def _file_fingerprint(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _signature(self, expr: str) -> str:
        payload = {
            "expr": expr,
            "cluster_config": str(self.cluster_config_path),
            "cluster_config_sha256": self.cluster_config_sha256,
            "dataset": str(self.dataset_path),
            "dataset_sha256": self.dataset_sha256,
            "dtype": self.args.dtype,
            "block_size": self.args.block_size,
            "num_reqs": self.args.num_reqs,
            "warmup_reqs": self.args.warmup_reqs,
            "slo_sigmoid_k": self.args.slo_sigmoid_k,
            "xp_alpha": self.args.xp_alpha,
            "xp_prefix_tokens": self.args.xp_prefix_tokens,
            "router_sha256": self.router_sha256,
        }
        return json.dumps(payload, sort_keys=True)

    def _load_cache(self):
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    self.cache[record["signature"]] = record
                except (json.JSONDecodeError, KeyError):
                    continue

    def _append_cache(self, record):
        with self._cache_lock:
            self.cache[record["signature"]] = record
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")

    def _print(self, *args, **kwargs):
        kwargs.setdefault("flush", True)
        with self._print_lock:
            print(*args, **kwargs)

    @staticmethod
    def _stop_process_group(proc: subprocess.Popen, grace_s: float = 5.0):
        if proc.poll() is not None:
            return
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
        else:
            proc.terminate()
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            pass
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
        else:
            proc.kill()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass

    def _penalty_metrics(self, expr: str, wall_s: float, status: str, error: str):
        return {
            "status": status,
            "expression": expr,
            "sim_wall_s": wall_s,
            "requests": 0,
            "scored_requests": 0,
            "slo_attainment_pct": 0.0,
            "ttft_attainment_pct": 0.0,
            "tpot_attainment_pct": 0.0,
            "smooth_goodput": 0.0,
            "mean_log_violation": 100.0,
            "goodput_rps": 0.0,
            "tier_attainment_pct": {},
            "mean_ttft_ms": self.args.failure_penalty,
            "median_ttft_ms": self.args.failure_penalty,
            "p99_ttft_ms": self.args.failure_penalty,
            "mean_tpot_ms": self.args.failure_penalty,
            "median_tpot_ms": self.args.failure_penalty,
            "p99_tpot_ms": self.args.failure_penalty,
            "mean_request_latency_ms": self.args.failure_penalty,
            "total_latency_s": self.args.failure_penalty,
            "prefix_hit_ratio_pct": 0.0,
            "error": error,
        }

    @staticmethod
    def _parse_csv_req_id(row: dict, fallback_idx: int) -> int:
        for key in ("request_id", "req_id", "id", "index", "Request ID"):
            if key in row and row[key] != "":
                raw = str(row[key]).strip()
                try:
                    return int(raw)
                except ValueError:
                    digits = re.findall(r"\d+", raw)
                    if digits:
                        return int(digits[-1])
        return fallback_idx

    def _read_request_csv(self, path: Path):
        ttft_ms_all = []
        tpot_ms_all = []
        latency_ms_all = []

        scored_ttft_ok = []
        scored_tpot_ok = []
        scored_both_ok = []
        scored_smooth = []
        scored_log_viol = []
        tier_hits: dict[str, list[int]] = {}
        scored_arrivals_ns = []
        scored_completions_ns = []

        k = float(self.args.slo_sigmoid_k)
        warmup = int(self.args.warmup_reqs)

        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader):
                ttft_ns = float(row["TTFT"])
                tpot_ns = float(row["TPOT"])
                latency_ns = float(row["latency"])

                if ttft_ns < 0 or tpot_ns < 0:
                    continue

                ttft_ms = ttft_ns / 1_000_000.0
                tpot_ms = tpot_ns / 1_000_000.0
                lat_ms = latency_ns / 1_000_000.0

                rid = self._parse_csv_req_id(row, row_idx)
                if rid < warmup:
                    continue

                ttft_ms_all.append(ttft_ms)
                tpot_ms_all.append(tpot_ms)
                if latency_ns >= 0:
                    latency_ms_all.append(lat_ms)

                slo = self.req_slos.get(
                    rid,
                    {"slo_tier": 2, "ttft_slo_ms": 2000.0, "tpot_slo_ms": 100.0, "arrival_time_ns": 0},
                )
                ttft_slo = max(1e-6, slo["ttft_slo_ms"])
                tpot_slo = max(1e-6, slo["tpot_slo_ms"])

                t_ok = int(ttft_ms <= ttft_slo)
                d_ok = int(tpot_ms <= tpot_slo)
                b_ok = int(t_ok and d_ok)

                scored_ttft_ok.append(t_ok)
                scored_tpot_ok.append(d_ok)
                scored_both_ok.append(b_ok)

                tier_key = str(slo["slo_tier"])
                tier_hits.setdefault(tier_key, []).append(b_ok)

                # Normalized signed SLO margins (>0 means met, <0 means violated)
                m_ttft = (ttft_slo - ttft_ms) / ttft_slo
                m_tpot = (tpot_slo - tpot_ms) / tpot_slo
                scored_smooth.append(_sigmoid(k * m_ttft) * _sigmoid(k * m_tpot))

                excess = max(0.0, -m_ttft) + max(0.0, -m_tpot)
                scored_log_viol.append(math.log1p(excess))

                arr_ns = slo.get("arrival_time_ns", 0)
                scored_arrivals_ns.append(arr_ns)
                if latency_ns >= 0:
                    scored_completions_ns.append(arr_ns + latency_ns)

        if not ttft_ms_all or not tpot_ms_all:
            raise RuntimeError(
                f"No valid post-warmup TTFT/TPOT rows found in {path} (warmup={warmup})"
            )

        if scored_arrivals_ns and scored_completions_ns:
            window_s = max(
                1e-6,
                (max(scored_completions_ns) - min(scored_arrivals_ns)) / 1e9,
            )
            goodput_rps = float(sum(scored_both_ok)) / window_s
        else:
            goodput_rps = 0.0

        tier_attainment_pct = {
            t: round(100.0 * float(np.mean(vals)), 2)
            for t, vals in sorted(tier_hits.items())
        }

        return {
            "requests": len(ttft_ms_all) + warmup,
            "scored_requests": len(scored_both_ok),
            "slo_attainment_pct": 100.0 * float(np.mean(scored_both_ok)),
            "ttft_attainment_pct": 100.0 * float(np.mean(scored_ttft_ok)),
            "tpot_attainment_pct": 100.0 * float(np.mean(scored_tpot_ok)),
            "smooth_goodput": float(np.mean(scored_smooth)),
            "mean_log_violation": float(np.mean(scored_log_viol)),
            "goodput_rps": goodput_rps,
            "tier_attainment_pct": tier_attainment_pct,
            "mean_ttft_ms": float(np.mean(ttft_ms_all)),
            "median_ttft_ms": float(np.median(ttft_ms_all)),
            "p99_ttft_ms": float(np.percentile(ttft_ms_all, 99)),
            "mean_tpot_ms": float(np.mean(tpot_ms_all)),
            "median_tpot_ms": float(np.median(tpot_ms_all)),
            "p99_tpot_ms": float(np.percentile(tpot_ms_all, 99)),
            "mean_request_latency_ms": float(np.mean(latency_ms_all)) if latency_ms_all else math.nan,
        }

    def run_expression(self, expr: str):
        signature = self._signature(expr)
        with self._cache_lock:
            cached = self.cache.get(signature)
        if cached is not None:
            return cached

        digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
        output_csv = self.workdir / f"candidate_{digest}.csv"
        fail_log = self.workdir / f"candidate_{digest}.failed.log"

        if output_csv.exists():
            output_csv.unlink()

        env = os.environ.copy()
        env["ROUTING_EXPR"] = expr
        env["XP_ALPHA"] = str(self.args.xp_alpha)
        env["XP_PREFIX_TOKENS"] = str(self.args.xp_prefix_tokens)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"

        run_id = f"gp_{digest}_{os.getpid()}_{int(time.time() * 1000)}"
        cmd = [
            sys.executable,
            "-m",
            "serving",
            "--cluster-config",
            self.args.cluster_config,
            "--dtype",
            self.args.dtype,
            "--block-size",
            str(self.args.block_size),
            "--request-routing-policy",
            "CUSTOM",
            "--dataset",
            self.args.dataset,
            "--output",
            str(output_csv),
            "--run-id",
            run_id,
            "--log-level",
            "WARNING",
            "--log-interval",
            "1000000",
        ]
        if self.args.num_reqs > 0:
            cmd.extend(["--num-reqs", str(self.args.num_reqs)])

        start = time.monotonic()
        proc = None

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=self.repo_root,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=(os.name == "posix"),
            )
            self._print(f"[START] pid={proc.pid:<7} expr={expr}")

            try:
                stdout, stderr = proc.communicate(timeout=self.args.timeout)
            except subprocess.TimeoutExpired:
                wall_s = time.monotonic() - start
                self._stop_process_group(proc)
                try:
                    stdout, stderr = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", ""

                error = (
                    f"Timed out after {self.args.timeout}s.\n"
                    f"STDOUT:\n{stdout or ''}\nSTDERR:\n{stderr or ''}"
                )
                fail_log.write_text(error, encoding="utf-8")
                metrics = self._penalty_metrics(expr, wall_s, "timeout", error)
                self._print(
                    f"[TIMEOUT] pid={proc.pid:<7} wall={wall_s:8.2f}s expr={expr}"
                )
            else:
                wall_s = time.monotonic() - start
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Simulator returned {proc.returncode}\n"
                        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
                    )

                metrics = self._read_request_csv(output_csv)

                total_latency_match = re.search(
                    r"Total latency \(s\):\s+([0-9.]+)", stdout
                )
                prefix_match = re.search(
                    r"Total prefix hit ratio \(%\):\s+([0-9.]+)", stdout
                )
                telemetry_match = re.search(
                    r"^HOTSPOT_TELEMETRY\s+(\{.*\})$",
                    stdout,
                    re.MULTILINE,
                )
                hotspot_telemetry = (
                    json.loads(telemetry_match.group(1))
                    if telemetry_match
                    else {}
                )

                metrics.update({
                    "status": "ok",
                    "expression": expr,
                    "sim_wall_s": wall_s,
                    "total_latency_s": (
                        float(total_latency_match.group(1))
                        if total_latency_match
                        else math.nan
                    ),
                    "prefix_hit_ratio_pct": (
                        float(prefix_match.group(1))
                        if prefix_match
                        else math.nan
                    ),
                    "hotspot_telemetry": hotspot_telemetry,
                })

                tiers_str = " ".join(
                    f"T{k}={v:.1f}%" for k, v in metrics["tier_attainment_pct"].items()
                )
                self._print(
                    f"[DONE ] pid={proc.pid:<7} wall={wall_s:7.2f}s expr={expr}\n"
                    f"       SLO={metrics['slo_attainment_pct']:.2f}% "
                    f"(TTFT={metrics['ttft_attainment_pct']:.1f}%, "
                    f"TPOT={metrics['tpot_attainment_pct']:.1f}%, {tiers_str}) "
                    f"smooth={metrics['smooth_goodput']:.4f} "
                    f"goodput={metrics['goodput_rps']:.2f} req/s\n"
                    f"       meanTTFT={metrics['mean_ttft_ms']:.1f}ms, "
                    f"P99TTFT={metrics['p99_ttft_ms']:.1f}ms, "
                    f"meanTPOT={metrics['mean_tpot_ms']:.1f}ms, "
                    f"prefix={metrics['prefix_hit_ratio_pct']:.2f}%"
                )

                if not self.args.keep_csv:
                    output_csv.unlink(missing_ok=True)

        except Exception as exc:
            wall_s = time.monotonic() - start
            if proc is not None and proc.poll() is None:
                self._stop_process_group(proc)
            error = str(exc)
            fail_log.write_text(error, encoding="utf-8")
            metrics = self._penalty_metrics(expr, wall_s, "failed", error)
            pid_text = str(proc.pid) if proc is not None else "n/a"
            self._print(
                f"[FAIL ] pid={pid_text:<7} wall={wall_s:7.2f}s expr={expr}\n"
                f"        details={fail_log.name}"
            )

        if metrics["status"] != "ok" and not self.args.keep_csv:
            output_csv.unlink(missing_ok=True)

        record = {"signature": signature, **metrics}
        self._append_cache(record)
        return record


def make_pset(feature_set: str):
    if feature_set == "slo":
        pset = gp.PrimitiveSet("ROUTER_SCORE", 5)
        pset.renameArguments(
            ARG0="P",
            ARG1="BS",
            ARG2="N_stricter",
            ARG3="N_same",
            ARG4="N_looser",
        )
    elif feature_set == "slo_kv":
        pset = gp.PrimitiveSet("ROUTER_SCORE", 6)
        pset.renameArguments(
            ARG0="P",
            ARG1="BS",
            ARG2="N_stricter",
            ARG3="N_same",
            ARG4="N_looser",
            ARG5="M",
        )
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    pset.addPrimitive(add, 2, name="add")
    pset.addPrimitive(sub, 2, name="sub")
    pset.addPrimitive(mul, 2, name="mul")
    pset.addPrimitive(pdiv, 2, name="pdiv")

    pset.addPrimitive(sqrtabs, 1, name="sqrtabs")
    pset.addPrimitive(logabs, 1, name="logabs")
    pset.addPrimitive(square, 1, name="square")
    pset.addPrimitive(absval, 1, name="absval")

    pset.addEphemeralConstant(
        "c",
        functools.partial(random.uniform, 0.0, 4.0),
    )
    return pset


def metric_to_fitness(metrics, baseline, args, num_nodes: int = 0) -> float:
    if metrics["status"] != "ok":
        return float(args.failure_penalty)

    parsimony = args.parsimony_alpha * float(num_nodes)

    if args.objective == "smooth_goodput":
        # Lower is better: minimize (1 - smooth_goodput) + violation penalty + tree size
        return (
            (1.0 - metrics["smooth_goodput"])
            + args.violation_beta * metrics["mean_log_violation"]
            + parsimony
        )

    if args.objective == "goodput":
        # Exact binary SLO miss rate + small violation tie-breaker + parsimony
        miss_rate = 1.0 - (metrics["slo_attainment_pct"] / 100.0)
        return (
            miss_rate
            + 0.01 * metrics["mean_log_violation"]
            + parsimony
        )

    if args.objective == "ttft":
        return metrics["mean_ttft_ms"] + parsimony

    if args.objective == "p99_ttft":
        return metrics["p99_ttft_ms"] + parsimony

    if args.objective == "balanced":
        ttft_ratio = metrics["mean_ttft_ms"] / baseline["mean_ttft_ms"]
        tpot_ratio = metrics["mean_tpot_ms"] / baseline["mean_tpot_ms"]
        return ttft_ratio * tpot_ratio + parsimony

    raise ValueError(f"Unknown objective: {args.objective}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--cluster-config",
        default="configs/cluster/A40_4_instances.json",
    )
    parser.add_argument(
        "--dataset",
        default="workloads/qwen_coder_slo.jsonl",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-reqs", type=int, default=1200)
    parser.add_argument(
        "--warmup-reqs",
        type=int,
        default=200,
        help="Initial requests excluded from goodput/SLO fitness (default: 200)",
    )
    parser.add_argument(
        "--feature-set",
        choices=["slo", "slo_kv"],
        default="slo",
        help="slo=(P,BS,N_stricter,N_same,N_looser); slo_kv adds KV pressure M",
    )
    parser.add_argument("--xp-alpha", type=float, default=0.05)
    parser.add_argument("--xp-prefix-tokens", type=int, default=256)

    # SLO fitness shaping hyperparameters
    parser.add_argument(
        "--objective",
        choices=["smooth_goodput", "goodput", "balanced", "ttft", "p99_ttft"],
        default="smooth_goodput",
    )
    parser.add_argument(
        "--slo-sigmoid-k",
        type=float,
        default=5.0,
        help="Sharpness of smooth goodput sigmoid around SLO boundary",
    )
    parser.add_argument(
        "--violation-beta",
        type=float,
        default=0.05,
        help="Weight on mean log(1 + excess_SLO_violation) to avoid flat zero plateaus",
    )
    parser.add_argument(
        "--parsimony-alpha",
        type=float,
        default=0.0005,
        help="Small complexity penalty per AST node",
    )

    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--elite", type=int, default=2)
    parser.add_argument("--cxpb", type=float, default=0.6)
    parser.add_argument("--mutpb", type=float, default=0.4)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--max-height", type=int, default=5)
    parser.add_argument("--max-nodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--failure-penalty", type=float, default=1e9)
    parser.add_argument("--workdir", default="outputs/gp_slo_router_search")
    parser.add_argument("--keep-csv", action="store_true")
    args = parser.parse_args()

    if args.elite < 0 or args.elite >= args.population:
        parser.error("--elite must be >= 0 and < --population")
    if args.num_reqs > 0 and args.warmup_reqs >= args.num_reqs:
        parser.error("--warmup-reqs must be < --num-reqs")

    random.seed(args.seed)
    np.random.seed(args.seed)

    evaluator = SimulatorEvaluator(args)

    lmetric_expr = "mul(P, BS)"
    baseline = evaluator.run_expression(lmetric_expr)
    if baseline["status"] != "ok":
        raise RuntimeError("LMETRIC baseline failed; inspect the .failed.log file")

    print(
        "\nLMETRIC-via-CUSTOM baseline:\n"
        f"  SLO attainment: {baseline['slo_attainment_pct']:.2f}% "
        f"(tiers={baseline['tier_attainment_pct']})\n"
        f"  smooth goodput: {baseline['smooth_goodput']:.4f}, "
        f"goodput={baseline['goodput_rps']:.2f} req/s\n"
        f"  mean TTFT={baseline['mean_ttft_ms']:.2f} ms, "
        f"mean TPOT={baseline['mean_tpot_ms']:.2f} ms"
    )

    pset = make_pset(args.feature_set)

    if not hasattr(creator, "RoutingFitnessMin"):
        creator.create("RoutingFitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "RoutingIndividual"):
        creator.create(
            "RoutingIndividual",
            gp.PrimitiveTree,
            fitness=creator.RoutingFitnessMin,
        )

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register(
        "individual",
        tools.initIterate,
        creator.RoutingIndividual,
        toolbox.expr,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate_individual(individual):
        metrics = evaluator.run_expression(str(individual))
        return (metric_to_fitness(metrics, baseline, args, len(individual)),)

    def evaluate_invalid(individuals):
        invalid = [ind for ind in individuals if not ind.fitness.valid]
        if not invalid:
            return

        groups: dict[str, list] = {}
        for ind in invalid:
            groups.setdefault(str(ind), []).append(ind)

        expressions = list(groups)
        max_workers = min(args.workers, len(expressions))
        batch_start = time.monotonic()
        print(
            f"\n[BATCH] {len(expressions)} unique candidate(s), "
            f"up to {max_workers} parallel simulator(s)",
            flush=True,
        )

        if args.workers == 1 or len(expressions) == 1:
            results = [(expr, evaluator.run_expression(expr)) for expr in expressions]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(evaluator.run_expression, expr): expr
                    for expr in expressions
                }
                for future in as_completed(futures):
                    expr = futures[future]
                    results.append((expr, future.result()))

        for expr, metrics in results:
            for ind in groups[expr]:
                fit = metric_to_fitness(metrics, baseline, args, len(ind))
                ind.fitness.values = (fit,)

        print(
            f"[BATCH DONE] {len(expressions)} unique candidate(s) "
            f"in {time.monotonic() - batch_start:.2f}s",
            flush=True,
        )

    toolbox.register("evaluate", evaluate_individual)
    toolbox.register("select", tools.selTournament, tournsize=args.tournament_size)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    for op in ("mate", "mutate"):
        toolbox.decorate(
            op, gp.staticLimit(key=operator.attrgetter("height"), max_value=args.max_height)
        )
        toolbox.decorate(op, gp.staticLimit(key=len, max_value=args.max_nodes))

    # Warm-start with LMetric + interpretable multi-SLO hypotheses
    seed_exprs = [
        # Exact LMetric baseline
        "mul(P, BS)",
        # Protect stricter active tenants on candidate replica
        "mul(P, add(BS, N_stricter))",
        "mul(P, add(BS, mul(2.0, N_stricter)))",
        "mul(P, add(BS, mul(4.0, N_stricter)))",
        # Soft lane isolation: avoid stricter & looser, pack same-tier
        "mul(P, add(add(mul(3.0, N_stricter), N_same), mul(2.0, N_looser)))",
        "mul(P, add(BS, mul(2.0, add(N_stricter, N_looser))))",
        # Multiplicative strict-tenant shield
        "mul(mul(P, BS), add(1.0, N_stricter))",
        # Log-damped isolation
        "mul(mul(P, BS), add(1.0, logabs(add(mul(2.0, N_stricter), N_looser))))",
    ]

    population = []
    for expr in seed_exprs[: args.population]:
        tree = gp.PrimitiveTree.from_string(expr, pset)
        population.append(creator.RoutingIndividual(tree))

    if len(population) < args.population:
        population.extend(toolbox.population(n=args.population - len(population)))

    hall = tools.HallOfFame(maxsize=20)
    evaluate_invalid(population)
    hall.update(population)

    def print_generation(gen, pop):
        best = tools.selBest(pop, 1)[0]
        m = evaluator.run_expression(str(best))
        delta_slo = m["slo_attainment_pct"] - baseline["slo_attainment_pct"]
        print(
            f"\n=== Generation {gen} ===\n"
            f"best expr:  {best}\n"
            f"fitness:    {best.fitness.values[0]:.6f}\n"
            f"SLO attain: {m['slo_attainment_pct']:.2f}% ({delta_slo:+.2f} pp vs LMetric)\n"
            f"per-tier:   {m['tier_attainment_pct']}\n"
            f"goodput:    {m['goodput_rps']:.2f} req/s (smooth={m['smooth_goodput']:.4f})\n"
            f"TTFT/TPOT:  {m['mean_ttft_ms']:.1f} ms / {m['mean_tpot_ms']:.1f} ms\n"
            f"nodes:      {len(best)}, height={best.height}"
        )

    print_generation(0, population)

    for gen in range(1, args.generations + 1):
        elites = list(map(toolbox.clone, tools.selBest(population, args.elite)))
        parents = list(map(toolbox.clone, toolbox.select(population, args.population - args.elite)))
        offspring = algorithms.varAnd(parents, toolbox, cxpb=args.cxpb, mutpb=args.mutpb)

        evaluate_invalid(offspring)
        population = elites + offspring
        hall.update(population)
        print_generation(gen, population)

    ranked = sorted(hall, key=lambda ind: ind.fitness.values[0])
    summary = []
    print("\n\n================ FINAL HALL OF FAME ================")
    for rank, ind in enumerate(ranked[:10], start=1):
        m = evaluator.run_expression(str(ind))
        record = {
            "rank": rank,
            "expression": str(ind),
            "fitness": ind.fitness.values[0],
            "nodes": len(ind),
            "height": ind.height,
            "slo_attainment_pct": m["slo_attainment_pct"],
            "ttft_attainment_pct": m["ttft_attainment_pct"],
            "tpot_attainment_pct": m["tpot_attainment_pct"],
            "tier_attainment_pct": m["tier_attainment_pct"],
            "smooth_goodput": m["smooth_goodput"],
            "goodput_rps": m["goodput_rps"],
            "mean_ttft_ms": m["mean_ttft_ms"],
            "p99_ttft_ms": m["p99_ttft_ms"],
            "mean_tpot_ms": m["mean_tpot_ms"],
            "p99_tpot_ms": m["p99_tpot_ms"],
            "prefix_hit_ratio_pct": m["prefix_hit_ratio_pct"],
            "total_latency_s": m["total_latency_s"],
        }
        summary.append(record)
        print(
            f"{rank:2d}. SLO={record['slo_attainment_pct']:5.2f}% "
            f"goodput={record['goodput_rps']:5.2f} "
            f"fit={record['fitness']:.5f} "
            f"nodes={record['nodes']:2d} :: {record['expression']}"
        )

    (evaluator.workdir / "hall_of_fame.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (evaluator.workdir / "best_expression.txt").write_text(
        str(ranked[0]) + "\n", encoding="utf-8"
    )
    print(f"\nSaved hall of fame: {evaluator.workdir / 'hall_of_fame.json'}")


if __name__ == "__main__":
    main()