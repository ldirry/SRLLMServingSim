#!/usr/bin/env python3
"""When do the tier features pay off? A simulator grid over workload regimes.

Two-tier Qwen-trace workloads: chat (traceA, tier 0, 3x / 1.75x, 250 ms) plus one
loose app (tier 1, always 6x / 4x, 500 ms, so only the token shape changes):

  code  coder trace: long prompts AND long outputs (prefill/decode like chat)
  api   traceB (to-B API): short outputs (prefill-heavy, like the old SWE-bench agents)

  codecap  the coder trace with outputs capped at --cap-output (default 150) tokens:
           same prompts, arrivals and think times, but prefill-heavy like the old
           SWE-bench agents (mean output 158). code vs codecap isolates the effect
           of the loose tier's decode share.

crossed with the strict tier's share of the requests (--shares, e.g. 0.25 0.5 0.62).

--family mix: the ShareGPT + SWE-bench mix of the earlier experiments instead
(scripts/make_mixed_workload.py: chat = ShareGPT, tier 1, 3x / 1.75x, 250 ms; agents =
SWE-bench sessions, tier 2, 6x / 4x, 500 ms), crossed with the arrival window
(--windows, seconds) instead of the loose app. A share s of the requests is chat:
chat s * base-rate req/s, agent sessions (1 - s) * base-rate / --calls-per-session per s
(base-rate 8, calls 15: 2 req/s + 0.4 sessions/s, the old x1 at s = 0.25).
Regime names: w<window>c<chat %>, e.g. w120c25.
Each regime gets its own load scale, so all are compared at the same point
relative to their own capacity:

  1. knee   LMETRIC on --knee-seed at x0.5 / x1 / x2 of --base-rate (total req/s),
            extended by x2 / /2 steps until the 90 % crossing is bracketed, then bisected
            (log load) until the bracket is within --knee-tol (x1.1);
            knee = crossing, interpolated in log(load).
  2. grid   every policy on --seeds at knee x --rel-loads.

Report (<out-dir>/report.txt, regime.json): per regime the SLO % by relative load,
chat (T0) SLO %, L@90 / L@95 relative to the knee, and the gains
  P+BS over LMETRIC       (tier-unaware part)
  tier rules over P+BS    (what N_stricter / N_same / N_looser add)
next to the regime's token shape (prompt/output ratio per tier, strict share).

Runs inside the simulator image from the repo root; simulations go through
scripts/slo_sweep.py (CSV cache: a rerun resumes).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_goodput import evaluate_csv, load_slos  # noqa: E402
from sweep_knee import max_load_at  # noqa: E402

STRICT = "chat=qwen_traceA_blksz_16.jsonl@0:3:1.75:250:0@{rate}"
LOOSE = {"code": "code=qwen_coder_blksz_16.jsonl@1:6:4:500:0@{rate}",
         "codecap": "code=qwen_coder_blksz_16.jsonl@1:6:4:500:0@{rate}@{cap}",
         "api": "api=qwen_traceB_blksz_16.jsonl@1:6:4:500:0@{rate}"}
APP = {"code": "code", "codecap": "code", "api": "api"}   # app name inside the workload
TIER_FREE = "pbs"           # tier-unaware reference for the tier rules
MIX_SRC = {"chat": "sharegpt-llama-3.1-8b-300-sps10.jsonl",
           "agent": "swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl"}
MIX_CHAT_TIER = "1:3:1.75:250:0"   # = deploy/sim/run_sim_sr.sh / deploy/real/run_real_eval.sh


def fmt(x: float) -> str:
    return f"{float(f'{x:.3g}'):g}"


class Grid:
    def __init__(self, a):
        self.a = a
        self.out = REPO / a.out_dir
        self.wl_dir = self.out / "workloads"
        self.sim_dir = Path(a.out_dir) / "sims"
        self.wl_dir.mkdir(parents=True, exist_ok=True)
        self.res = {}                       # workload stem -> label -> result
        rj = self.out / "results.json"
        if rj.exists():
            self.res = json.loads(rj.read_text())
        self.mix = a.family == "mix"
        self.chat_tier = "1" if self.mix else "0"     # tier key of the chat app in the results
        if self.mix:
            # a resumed dir must keep its chat pool: cached workloads would mix two pools
            pf, pool = self.out / "chat_pool.txt", a.chat_pool or MIX_SRC["chat"]
            if pf.exists() and pf.read_text().strip() != pool:
                raise SystemExit(f"{self.out} was built with chat pool {pf.read_text().strip()}, "
                                 f"not {pool} (CHAT_POOL=...)")
            pf.write_text(pool + "\n")
        if self.mix:
            self.regimes = [(f"w{fmt(w)}", s) for w in a.windows for s in a.shares]
        else:
            self.regimes = [(lo, s) for lo in a.loose for s in a.shares]
        self.log = (self.out / "progress.log").open("a", buffering=1)

    def say(self, msg):
        print(msg, flush=True)
        self.log.write(msg + "\n")

    @staticmethod
    def name(lo, s):
        return f"{lo}{'c' if lo[-1].isdigit() else ''}{round(100 * s)}"

    def loose_app(self, lo):
        return "agent" if self.mix else APP[lo]

    def stem(self, lo, s, load, seed):
        return f"{self.name(lo, s)}-L{fmt(load)}-s{seed}"

    # ------------------------------------------------------------ workloads
    def make(self, lo, s, load, seed) -> Path | None:
        """Workload file, or None if the load exceeds what the trace window holds."""
        stem = self.stem(lo, s, load, seed)
        path = self.wl_dir / f"{stem}.jsonl"
        if path.exists():
            return path
        bad = self.wl_dir / f"{stem}.infeasible"
        if bad.exists():
            return None
        r = self.a.base_rate
        if self.mix:
            src = Path(self.a.src_dir)
            cmd = [sys.executable, "scripts/make_mixed_workload.py",
                   "--chat", str(src / (self.a.chat_pool or MIX_SRC["chat"])),
                   "--agent", str(src / MIX_SRC["agent"]),
                   "--iso-model", self.a.iso_model, "--duration", lo[1:],
                   "--chat-rps", f"{s * r:.6g}",
                   "--agent-sps", f"{(1 - s) * r / self.a.calls_per_session:.6g}",
                   "--load", fmt(load), "--seed", str(seed), "--chat-tier", MIX_CHAT_TIER,
                   "--output", str(path)]
        else:
            cmd = [sys.executable, "scripts/make_trace_workload.py", "--traces-dir", self.a.traces_dir,
                   "--iso-model", self.a.iso_model, "--load", fmt(load), "--seed", str(seed),
                   "--app", STRICT.format(rate=f"{s * r:.6g}"),
                   "--app", LOOSE[lo].format(rate=f"{(1 - s) * r:.6g}", cap=self.a.cap_output),
                   "--output", str(path)]
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if p.returncode != 0:
            msg = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["?"]
            bad.write_text(msg[0] + "\n")
            self.say(f"   {stem}: not generated ({msg[0]})")
            return None
        return path

    # ------------------------------------------------------------ simulations
    def simulate(self, wls: list[Path], policies: list[str]):
        todo = [w for w in wls if any(lbl not in self.res.get(w.stem, {}) for lbl in
                                      (p.split("=", 1)[0] for p in policies))]
        if not todo:
            return
        self.say(f"   simulating {len(todo)} workloads x {len(policies)} policies, {self.a.jobs} parallel")
        cmd = [sys.executable, "scripts/slo_sweep.py", "--out-dir", str(self.sim_dir),
               "--cluster-config", self.a.cluster_config, "--jobs", str(self.a.jobs),
               "--workloads", *[str(w.relative_to(REPO)) for w in todo]]
        for p in policies:
            cmd += ["--policy", p]
        rc = subprocess.run(cmd, cwd=REPO, stdout=(self.out / "sims.txt").open("a"),
                            stderr=subprocess.STDOUT).returncode
        if rc != 0:
            self.say(f"   some simulations failed (rc {rc}, see sims/*.log); they count as missing")
        # score the CSVs here (slo_sweep's summary.json would be stale if its own scoring failed)
        for w in todo:
            slos = load_slos(w, 0)
            for lbl in (p.split("=", 1)[0] for p in policies):
                csv = REPO / self.sim_dir / f"{w.stem}__{lbl}.csv"
                if not csv.exists():
                    continue
                try:
                    r = evaluate_csv(csv, slos)
                except (SystemExit, Exception) as e:   # incomplete CSV
                    self.say(f"   {csv.name}: not scored ({e})")
                    continue
                self.res.setdefault(w.stem, {})[lbl] = {
                    "slo_pct": r["slo_pct"], "n": r["n"], "mean_ttft": r["mean_ttft"],
                    "mean_tpot": r["mean_tpot"],
                    "tiers": {str(t): v["slo_pct"] for t, v in r["tiers"].items()}}
        (self.out / "results.json").write_text(json.dumps(self.res, indent=1))

    def slo(self, lo, s, load, seed, label):
        r = self.res.get(self.stem(lo, s, load, seed), {}).get(label)
        return None if r is None else r["slo_pct"]

    # ------------------------------------------------------------ phase 1
    def find_knees(self) -> dict:
        kf = self.out / "knees.json"
        knees = json.loads(kf.read_text()) if kf.exists() else {}
        if knees.get("_tol") != self.a.knee_tol:
            # older knees (one interpolation over a x2 bracket, too low where the curve is a
            # cliff) are recomputed; their simulations are reused from results.json
            knees = {"_tol": self.a.knee_tol}
        prov = {}                            # regime -> interpolated knee of the current bracket
        ref, seed = self.a.reference, self.a.knee_seed
        pol = [p for p in self.a.policy if p.startswith(ref + "=")]
        loads = {rg: [0.5, 1.0, 2.0] for rg in self.regimes if self.name(*rg) not in knees}
        for rnd in range(self.a.knee_rounds):
            if not loads:
                break
            self.say(f"knee round {rnd + 1}: " + ", ".join(
                f"{self.name(*rg)} {'/'.join(fmt(x) for x in ls)}" for rg, ls in loads.items()))
            wls = [w for rg, ls in loads.items() for x in ls if (w := self.make(*rg, x, seed))]
            self.simulate(wls, pol)
            nxt = {}
            for rg, ls in loads.items():
                pts = sorted((x, y) for x in ls if (y := self.slo(*rg, x, seed, ref)) is not None)
                gen = [x for x in ls if (self.wl_dir / f"{self.stem(*rg, x, seed)}.jsonl").exists()]
                miss = [x for x in gen if self.slo(*rg, x, seed, ref) is None]
                # an overloaded run that failed counts as below 90 %
                pts = sorted(pts + [(x, 0.0) for x in miss])
                if not pts:
                    self.say(f"   {self.name(*rg)}: no feasible load; regime dropped")
                    continue
                if pts[0][1] < 90:
                    nxt[rg] = ls + [pts[0][0] / 2]
                elif pts[-1][1] >= 90:
                    if len(gen) < len(ls) and max(ls) not in gen:
                        self.say(f"   {self.name(*rg)}: >= 90 % up to the trace's maximum rate; regime dropped")
                        continue
                    nxt[rg] = ls + [pts[-1][0] * 2]
                else:
                    lg = [(math.log(x), y) for x, y in pts]
                    k, _ = max_load_at(lg, 90)
                    kx = prov[rg] = math.exp(k)
                    # bisect (in log load) until the bracket around the crossing is tight:
                    # the SLO curve is flat, then a cliff, so a wide bracket puts the knee early
                    lo = max(x for x, _ in pts if x <= kx * (1 + 1e-9))
                    hi = min((x for x, _ in pts if x > kx * (1 + 1e-9)), default=lo)
                    if hi / lo > self.a.knee_tol:
                        nxt[rg] = ls + [math.sqrt(lo * hi)]
                        continue
                    self.set_knee(knees, rg, kx)
            loads = nxt
            kf.write_text(json.dumps(knees, indent=1))
        for rg in loads:
            if rg in prov:
                self.say(f"   {self.name(*rg)}: bracket still wider than x{self.a.knee_tol} after "
                         f"{self.a.knee_rounds} rounds; using the interpolation")
                self.set_knee(knees, rg, prov[rg])
            else:
                self.say(f"   {self.name(*rg)}: knee not bracketed after {self.a.knee_rounds} rounds; dropped")
        kf.write_text(json.dumps(knees, indent=1))
        return knees

    def set_knee(self, knees, rg, kx):
        knees[self.name(*rg)] = kx
        self.say(f"   {self.name(*rg)}: LMETRIC 90 % knee at x{kx:.3g} = {kx * self.a.base_rate:.2f} req/s")

    # ------------------------------------------------------------ phase 2
    def run_grid(self, knees):
        wls = []
        for rg in self.regimes:
            k = knees.get(self.name(*rg))
            if k is None:
                continue
            for seed in self.a.seeds:
                for rl in self.a.rel_loads:
                    if (w := self.make(*rg, k * rl, seed)):
                        wls.append(w)
        self.say(f"grid: {len(wls)} workloads x {len(self.a.policy)} policies")
        self.simulate(wls, self.a.policy)

    # ------------------------------------------------------------ report
    def shape(self, lo, s, load, seed):
        """Token shape of one workload: per app requests, prompt and output tokens."""
        path = self.wl_dir / f"{self.stem(lo, s, load, seed)}.jsonl"
        st = {}
        if not path.exists():
            return st
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                a = st.setdefault(r["app"], [0, 0, 0])
                for q in r.get("sub_requests") or [r]:
                    a[0] += 1
                    a[1] += q["input_toks"]
                    a[2] += q["output_toks"]
        return st

    def report(self, knees):
        labels = [p.split("=", 1)[0] for p in self.a.policy]
        ref = self.a.reference
        tier_rules = [lbl for lbl in labels if lbl not in (ref, TIER_FREE)]
        lines, summary, data = [], [], {}
        mean = lambda v: sum(v) / len(v) if v else None
        for lo, s in self.regimes:
            nm, k = self.name(lo, s), knees.get(self.name(lo, s))
            if k is None:
                continue
            st = self.shape(lo, s, k, self.a.seeds[0])
            n_all = sum(v[0] for v in st.values()) or 1
            ratio = {a: v[1] / max(v[2], 1) for a, v in st.items()}
            share = st.get("chat", [0])[0] / n_all
            asym = ratio.get(self.loose_app(lo), float("nan")) / ratio.get("chat", float("nan"))
            what = f"chat + agents, {lo[1:]} s arrival window" if self.mix else f"chat + {lo}"
            lines.append(f"\n=== {nm}: {what}, chat share {100 * share:.0f} % of requests; "
                         f"LMETRIC knee x{k:.3g} = {k * self.a.base_rate:.2f} req/s")
            for a, v in st.items():
                lines.append(f"    {a:5} {v[0]:5d} req, mean prompt {v[1] / max(v[0], 1):6.0f}, "
                             f"output {v[2] / max(v[0], 1):5.0f}, prompt/output {ratio[a]:5.1f}")
            lines.append(f"    asymmetry (loose prompt/output over chat's): {asym:.1f}x")
            rls = self.a.rel_loads
            chat_at = [r for r in rls if r >= 1.0][:3]      # chat (strict tier) SLO % at these loads
            lines.append(f"    {'policy':8} " + " ".join(f"{'x%g' % rl:>7}" for rl in rls)
                         + "   L@90    L@95   mean>=1  chat % @"
                         + " / ".join("x%g" % r for r in chat_at))
            row = {}
            for lbl in labels:
                pts, t0 = [], {}
                for rl in rls:
                    ys = [y for sd in self.a.seeds if (y := self.slo(lo, s, k * rl, sd, lbl)) is not None]
                    cs = [r["tiers"].get(self.chat_tier) for sd in self.a.seeds
                          if (r := self.res.get(self.stem(lo, s, k * rl, sd), {}).get(lbl))]
                    cs = [c for c in cs if c is not None]
                    if ys:
                        pts.append((rl, mean(ys)))
                    t0[rl] = mean(cs)
                l90, s90 = max_load_at(pts, 90)
                l95, s95 = max_load_at(pts, 95)
                hi = mean([y for rl, y in pts if rl >= 1.0])
                row[lbl] = {"pts": pts, "l90": l90, "l95": l95, "s90": s90, "s95": s95, "hi": hi,
                            "chat": {str(r): v for r, v in t0.items()}}
                cells = {rl: y for rl, y in pts}
                ch = " / ".join("  -" if t0.get(r) is None else f"{t0[r]:3.0f}" for r in chat_at)
                lines.append(f"    {lbl:8} " + " ".join(f"{cells[rl]:7.1f}" if rl in cells else f"{'-':>7}"
                                                        for rl in rls)
                             + f" {s90:>7} {s95:>7} {'-' if hi is None else f'{hi:7.1f}':>8}  {ch}")
            data[nm] = {"loose": lo, "share": share, "knee": k, "asym": asym, "shape": st, "rows": row}

            def gain(a, b, key):
                x, y = row.get(a, {}).get(key), row.get(b, {}).get(key)
                if x is None or y is None:
                    return "-"
                return f"{100 * (x / y - 1):+.0f}%" if key.startswith("l") else f"{x - y:+.1f}"
            best = max(tier_rules, key=lambda t: row.get(t, {}).get("hi") or -1, default=None)
            summary.append(f"{nm:10} {lo:7} {100 * share:5.0f}% {asym:6.1f}x {k * self.a.base_rate:6.2f}  "
                           f"{gain(TIER_FREE, ref, 'l90'):>7} {gain(TIER_FREE, ref, 'hi'):>7}   "
                           f"{best or '-':8} {gain(best, TIER_FREE, 'l90'):>7} {gain(best, TIER_FREE, 'hi'):>7}"
                           f" {gain(best, ref, 'l90'):>7} {gain(best, ref, 'hi'):>7}")
        head = [("Regime grid: ShareGPT chat (tier 1) + SWE-bench agents (tier 2) x arrival window"
                 if self.mix else "Regime grid: chat (tier 0) + one loose app (tier 1)")
                + ", each regime at its own LMETRIC knee.",
                f"Loads are relative to that knee; SLO % mean over seeds {self.a.seeds}."
                + (f" Chat pool: {self.a.chat_pool or MIX_SRC['chat']}." if self.mix else ""),
                "L@90 / L@95: highest relative load with mean SLO >= 90 / 95 % (interpolated);",
                "'mean>=1': mean SLO % over relative loads >= 1 (the region where routing matters).",
                "",
                f"{'regime':10} {'window' if self.mix else 'loose':7}{'chat%':>6} {'asym':>7} {'knee':>6}  "
                f"{'P+BS vs LMETRIC':>15}   {'best tier rule vs P+BS':>24} {'vs LMETRIC':>15}",
                f"{'':10} {'':7} {'':>6} {'':>7} {'req/s':>6}  {'L@90':>7} {'pp>=1':>7}   {'rule':8} "
                f"{'L@90':>7} {'pp>=1':>7} {'L@90':>7} {'pp>=1':>7}"]
        text = "\n".join(head + summary + lines) + "\n"
        (self.out / "report.txt").write_text(text)
        (self.out / "regime.json").write_text(json.dumps(data, indent=1))
        print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["trace", "mix"], default="trace",
                   help="trace: Qwen chat + --loose app; mix: ShareGPT + SWE-bench x --windows")
    p.add_argument("--traces-dir", help="Qwen traces (family trace)")
    p.add_argument("--src-dir", help="dir with the ShareGPT and SWE-bench pools (family mix)")
    p.add_argument("--chat-pool", help="ShareGPT pool file in --src-dir (family mix; default: the "
                   "300-request pool; larger ones from scripts/make_sharegpt_pool.py)")
    p.add_argument("--windows", nargs="+", type=float, default=[120, 300, 600],
                   help="arrival windows in s (family mix)")
    p.add_argument("--calls-per-session", type=float, default=15.0,
                   help="nominal LLM calls per agent session, for the chat share (family mix)")
    p.add_argument("--iso-model", default="configs/slo/A40_llama3.1-8b_iso.json")
    p.add_argument("--out-dir", required=True, help="repo-relative")
    p.add_argument("--cluster-config", default="configs/cluster/A40_4_instances_realkv.json")
    p.add_argument("--loose", nargs="+", default=["code", "api"], choices=sorted(LOOSE))
    p.add_argument("--shares", nargs="+", type=float, default=[0.25, 0.5, 0.62])
    p.add_argument("--base-rate", type=float, default=None,
                   help="total req/s at load 1 (default 1.25 trace, 8 mix)")
    p.add_argument("--cap-output", type=int, default=150, help="output cap of the 'codecap' app")
    p.add_argument("--policy", action="append", required=True, help="LABEL=POLICY or LABEL=CUSTOM:EXPR")
    p.add_argument("--reference", default="lmetric")
    p.add_argument("--knee-seed", type=int, default=0)
    p.add_argument("--knee-rounds", type=int, default=8)
    p.add_argument("--knee-tol", type=float, default=1.1,
                   help="bisect until the loads around the 90 %% crossing are within this ratio")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--rel-loads", nargs="+", type=float, default=[0.6, 0.8, 1.0, 1.2, 1.4, 1.7])
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if a.base_rate is None:
        a.base_rate = 8.0 if a.family == "mix" else 1.25
    need = "src_dir" if a.family == "mix" else "traces_dir"
    if not getattr(a, need):
        raise SystemExit(f"--{need.replace('_', '-')} is required for --family {a.family}")
    labels = [x.split("=", 1)[0] for x in a.policy]
    if a.reference not in labels:
        raise SystemExit(f"--reference {a.reference} is not among the policies")
    g = Grid(a)
    if a.report_only:
        knees = json.loads((g.out / "knees.json").read_text())
    else:
        knees = g.find_knees()
        g.run_grid(knees)
    g.report(knees)


if __name__ == "__main__":
    main()
