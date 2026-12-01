import ast
import bisect
import json
import math
import os
import random
from . import calibration
from .logger import get_logger
from .request import Request

_SR_EPS = 1e-12


def _sr_add(a, b):
    return a + b


def _sr_sub(a, b):
    return a - b


def _sr_mul(a, b):
    return a * b


def _sr_pdiv(a, b):
    """Protected division."""
    return a / b if abs(b) > _SR_EPS else 1.0


def _sr_sqrtabs(x):
    """Protected sqrt."""
    return math.sqrt(abs(x))


def _sr_logabs(x):
    """Protected log."""
    return math.log1p(abs(x))


def _sr_square(x):
    return x * x


def _sr_absval(x):
    return abs(x)


_SR_FUNCS = {
    "add": _sr_add,
    "sub": _sr_sub,
    "mul": _sr_mul,
    "pdiv": _sr_pdiv,
    "sqrtabs": _sr_sqrtabs,
    "logabs": _sr_logabs,
    "square": _sr_square,
    "absval": _sr_absval,

    # Convenience aliases for hand-written equations:
    "sqrt": _sr_sqrtabs,
    "log": _sr_logabs,
    "abs": _sr_absval,
}


class Router:
    def __init__(
            self,
            num_instances,
            schedulers, req_num,
            routing_policy="RR",
            seed=42
    ):
        self.schedulers = schedulers
        self.num_instances = num_instances
        self.prefill_schedulers = [s for s in schedulers if s.pd_type != "decode"]
        self.prefill_instances = len(self.prefill_schedulers)
        self.decode_schedulers = [s for s in schedulers if s.pd_type == "decode"]
        self.decode_instances = len(self.decode_schedulers)
        self.req_num = req_num
        self.routing_policy = routing_policy.upper()
        self.seed = seed
        self._rnd = random.Random(seed) if seed is not None else random
        self.prefill_rr_counter = 0
        self.decode_rr_counter = 0

        # Pending requests (loaded but not yet routed)
        self._pending_requests = []
        self._pending_idx = 0
        self._enable_prefix_caching = False
        self._is_init = True

        # Agentic session dependency tracking
        self._deferred_sessions = {}     # session_id -> session state dict
        self._request_to_session = {}    # request_id -> (session_id, sub_request_index)
        self._next_request_id = 0        # monotonic counter for unique request IDs

        # Multi-SLO tier registry: request_id -> int slo_tier (smaller = stricter)
        self._request_slo_tier = {}

        if self.routing_policy == "RR":
            self._select_instance = self._rr_select
        elif self.routing_policy == "RAND":
            self._select_instance = self._rand_select
        elif self.routing_policy == "LOAD":
            self._select_instance = self._least_load_select
        elif self.routing_policy == "LMETRIC":
            self._select_instance = self._lmetric
        elif self.routing_policy == "CUSTOM":
            self._select_instance = self._custom_select
        else:
            raise ValueError(f"Unknown routing_policy '{routing_policy}'. "
                             "Supported: RR, RAND, LOAD, LMETRIC, CUSTOM")
        self.logger = get_logger(self.__class__)

        self._custom_expr_text = None
        self._custom_expr_code = None

        if self.routing_policy == "CUSTOM":
            self._init_custom_expression()

        # ------------------------------------------------------------------
        # Prefix popularity x_p
        # ------------------------------------------------------------------
        self._xp_alpha = float(os.environ.get("XP_ALPHA", "0.05"))
        if not (0.0 < self._xp_alpha <= 1.0):
            raise ValueError("XP_ALPHA must be in (0, 1]")

        self._xp_prefix_tokens = int(
            os.environ.get("XP_PREFIX_TOKENS", "256")
        )
        if self._xp_prefix_tokens <= 0:
            raise ValueError("XP_PREFIX_TOKENS must be > 0")

        self._xp_mass = {}
        self._xp_total_mass = 0.0
        self._xp_num_observations = 0

        # ------------------------------------------------------------------
        # Hotspot telemetry
        # ------------------------------------------------------------------
        self._hotspot_stats = {
            "routed": 0,
            "warm_any": 0,
            "partial_replication": 0,
            "hotspot_pressure": 0,
            "different_from_lmetric": 0,
            "hotspot_different_from_lmetric": 0,
            "selected_warm": 0,
        }

        self._warm_replica_hist = {
            i: 0 for i in range(self.prefill_instances + 1)
        }

        self._hotspot_phase_stats = {}
        self._whale_trace = []

    # -----------------------------------------------------------------------
    # Instance selection policies
    # -----------------------------------------------------------------------

    def _get_counter(self, role):
        return self.decode_rr_counter if role == "decode" else self.prefill_rr_counter

    def _set_counter(self, role, value):
        if role == "decode":
            self.decode_rr_counter = value
        else:
            self.prefill_rr_counter = value

    def _rr_select(self, schedulers, role, req_data=None):
        num_instances = len(schedulers)
        idx = self._get_counter(role) % num_instances
        self._set_counter(role, idx + 1)
        return idx

    def _rand_select(self, schedulers, role, req_data=None):
        return self._rnd.randrange(len(schedulers))

    def _least_load_select(self, schedulers, role, req_data=None):
        """vLLM-style least-loaded routing, normalized by instance capacity."""
        best_idx = 0
        best_score = float("inf")
        num_instances = len(schedulers)
        start = self._get_counter(role) % num_instances
        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            sched = schedulers[idx]
            waiting = len(sched.waiting)
            running = len(sched.running)
            raw_score = waiting * 4 + running
            capacity = getattr(sched, "max_num_seqs", 0)
            score = raw_score
            if capacity not in (0, float("inf")):
                score = raw_score / capacity
            if score < best_score:
                best_score = score
                best_idx = idx
        self._set_counter(role, (best_idx + 1) % num_instances)
        return best_idx

    def _custom_select(self, schedulers, role, req_data=None):
        """
        Symbolic routing: evaluate ROUTING_EXPR for each candidate replica
        and route to argmin_i score_i.
        """
        if role == "decode" or req_data is None:
            return self._least_load_select(schedulers, role, req_data)

        num_instances = len(schedulers)
        if num_instances == 0:
            raise RuntimeError("CUSTOM called with no candidate instances")

        best_idx = None
        best_score = float("inf")

        start = self._get_counter(role) % num_instances
        features = []

        for idx, sched in enumerate(schedulers):
            feat = self._routing_features(sched, req_data)
            features.append(feat)

        rp = sum(feat["WARM"] for feat in features)
        rpn = rp / float(num_instances)
        for feat in features:
            feat["RPN"] = rpn

        # Telemetry: vanilla LMETRIC choice from this exact state
        lmetric_idx = None
        lmetric_score = float("inf")
        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            feat = features[idx]
            score = feat["P"] * feat["BS"]
            if score < lmetric_score:
                lmetric_score = score
                lmetric_idx = idx

        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            sched = schedulers[idx]
            feat = features[idx]

            score = self._eval_custom_expression(
                feat["P"],
                feat["BS"],
                feat["N_stricter"],
                feat["N_same"],
                feat["N_looser"],
                feat["TPOT_req"],
                feat["XP"],
                feat["RPN"],
                feat["WARM"],
                feat["M"],
                feat["D"],
            )

            self.logger.debug(
                "CUSTOM expr=%s req=%d inst=%d "
                "P=%d BS=%d Ns=%d Nm=%d Nl=%d TPOT_req=%.1f XP=%.4f RPN=%.4f WARM=%.0f "
                "M=%.3f D=%.0f hit=%d queued_P=%d incoming_P=%d score=%g",
                self._custom_expr_text,
                req_data["index"],
                sched.instance_id,
                feat["P"],
                feat["BS"],
                feat["N_stricter"],
                feat["N_same"],
                feat["N_looser"],
                feat["TPOT_req"],
                feat["XP"],
                feat["RPN"],
                feat["WARM"],
                feat["M"],
                feat["D"],
                feat["prefix_hit"],
                feat["queued_p"],
                feat["incoming_p"],
                score,
            )

            if score < best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            self.logger.warning(
                "CUSTOM expression produced no valid score; falling back to LOAD"
            )
            return self._least_load_select(schedulers, role, req_data)

        self._set_counter(role, (best_idx + 1) % num_instances)

        # Hotspot telemetry
        xp = float(features[0]["XP"])
        warm_replicas = int(round(rp))
        partial_replication = 0 < warm_replicas < num_instances
        hotspot_pressure = partial_replication and xp > rpn
        different = lmetric_idx is not None and best_idx != lmetric_idx
        prefix_id = req_data.get("prefix_id", "unknown")
        phase = req_data.get("phase", "unknown")

        phase_stats = self._hotspot_phase_stats.setdefault(
            phase,
            {
                "requests": 0,
                "whale_requests": 0,
                "hotspot_pressure": 0,
                "different_from_lmetric": 0,
                "hotspot_different_from_lmetric": 0,
                "xp_sum": 0.0,
                "xp_max": 0.0,
                "rpn_sum": 0.0,
                "rpn_min": 1.0,
                "rpn_max": 0.0,
            },
        )

        phase_stats["requests"] += 1
        phase_stats["xp_sum"] += xp
        phase_stats["xp_max"] = max(phase_stats["xp_max"], xp)
        phase_stats["rpn_sum"] += rpn
        phase_stats["rpn_min"] = min(phase_stats["rpn_min"], rpn)
        phase_stats["rpn_max"] = max(phase_stats["rpn_max"], rpn)

        if prefix_id == "whale_0":
            phase_stats["whale_requests"] += 1
        if hotspot_pressure:
            phase_stats["hotspot_pressure"] += 1
        if different:
            phase_stats["different_from_lmetric"] += 1
        if hotspot_pressure and different:
            phase_stats["hotspot_different_from_lmetric"] += 1
        self._hotspot_stats["routed"] += 1

        if prefix_id == "whale_0":
            self._whale_trace.append({
                "req": int(req_data["index"]),
                "phase": phase,
                "XP": round(xp, 6),
                "RPN": round(rpn, 6),
                "warm_replicas": warm_replicas,
                "hotspot": bool(hotspot_pressure),
                "lmetric_idx": int(lmetric_idx) if lmetric_idx is not None else None,
                "custom_idx": int(best_idx),
                "different": bool(different),
                "M_all": [round(float(f["M"]), 6) for f in features],
                "D_all": [int(f["D"]) for f in features],
            })

        if warm_replicas > 0:
            self._hotspot_stats["warm_any"] += 1
        if partial_replication:
            self._hotspot_stats["partial_replication"] += 1
        if hotspot_pressure:
            self._hotspot_stats["hotspot_pressure"] += 1
        if different:
            self._hotspot_stats["different_from_lmetric"] += 1
        if hotspot_pressure and different:
            self._hotspot_stats["hotspot_different_from_lmetric"] += 1
        if features[best_idx]["WARM"] > 0:
            self._hotspot_stats["selected_warm"] += 1

        self._warm_replica_hist[warm_replicas] = (
            self._warm_replica_hist.get(warm_replicas, 0) + 1
        )

        return best_idx

    def _lmetric(self, schedulers, role, req_data=None):
        """LMETRIC: minimize P * BS."""
        if role == "decode" or req_data is None:
            return self._least_load_select(schedulers, role, req_data)

        num_instances = len(schedulers)
        if num_instances == 0:
            raise RuntimeError("LMETRIC called with no candidate instances")

        best_idx = None
        best_score = float("inf")
        start = self._get_counter(role) % num_instances

        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            sched = schedulers[idx]
            feat = self._routing_features(sched, req_data)
            score = feat["P"] * feat["BS"]

            self.logger.debug(
                "LMETRIC req=%d inst=%d "
                "P=%d BS=%d hit=%d queued_P=%d incoming_P=%d score=%g",
                req_data["index"],
                sched.instance_id,
                feat["P"],
                feat["BS"],
                feat["prefix_hit"],
                feat["queued_p"],
                feat["incoming_p"],
                score,
            )

            if score < best_score:
                best_score = score
                best_idx = idx

        self._set_counter(role, (best_idx + 1) % num_instances)
        return best_idx

    # -----------------------------------------------------------------------
    # Feature extraction
    # -----------------------------------------------------------------------

    @staticmethod
    def _extract_req_id(req):
        """Read request ID from a simulator Request object without modifying Request."""
        for attr in ("id", "req_id", "request_id", "index"):
            val = getattr(req, attr, None)
            if val is not None:
                return int(val)
        raise AttributeError(
            f"Cannot extract request ID from {type(req).__name__}; "
            f"available attrs: {dir(req)}"
        )

    def _relative_slo_counts(self, sched, incoming_tier):
        """
        Decompose current replica occupancy (waiting + running) relative to
        the incoming request's SLO tier (smaller integer = stricter SLO):
          - N_stricter: existing tenants with tier < incoming_tier
          - N_same:     existing tenants with tier == incoming_tier
          - N_looser:   existing tenants with tier > incoming_tier
        Note: N_stricter + N_same + N_looser + 1 == BS.
        """
        n_stricter = 0
        n_same = 0
        n_looser = 0

        for queue in (sched.waiting, sched.running):
            for req in queue:
                rid = self._extract_req_id(req)
                other_tier = self._request_slo_tier.get(rid, incoming_tier)
                if other_tier < incoming_tier:
                    n_stricter += 1
                elif other_tier > incoming_tier:
                    n_looser += 1
                else:
                    n_same += 1

        return n_stricter, n_same, n_looser

    def _xp_prefix_key(self, req_data):
        explicit = req_data.get("prefix_id")
        if explicit is not None:
            return ("prefix_id", str(explicit))

        token_ids = req_data.get("input_hash_ids", [])
        if not token_ids:
            return None

        n = min(len(token_ids), self._xp_prefix_tokens)
        return ("tokens", tuple(token_ids[:n]))

    def _get_prefix_popularity(self, req_data):
        key = self._xp_prefix_key(req_data)
        if key is None or self._xp_total_mass <= 0.0:
            return 0.0
        xp = self._xp_mass.get(key, 0.0) / self._xp_total_mass
        return min(1.0, max(0.0, xp))

    def _observe_prefix_popularity(self, req_data):
        key = self._xp_prefix_key(req_data)
        if key is None:
            return

        alpha = self._xp_alpha
        decay = 1.0 - alpha
        dead_keys = []

        for old_key, mass in self._xp_mass.items():
            new_mass = mass * decay
            if new_mass < 1e-12:
                dead_keys.append(old_key)
            else:
                self._xp_mass[old_key] = new_mass

        for old_key in dead_keys:
            del self._xp_mass[old_key]

        self._xp_total_mass *= decay
        self._xp_mass[key] = self._xp_mass.get(key, 0.0) + alpha
        self._xp_total_mass += alpha
        self._xp_num_observations += 1

    def _kv_pressure(self, sched):
        try:
            usage = float(sched.kv.usage())
        except (AttributeError, TypeError, ValueError):
            pool = sched.kv.npu_pool
            total_blocks = float(pool.num_blocks)
            if total_blocks <= 0:
                return 0.0
            free_blocks = float(pool.get_num_free_blocks())
            usage = 1.0 - free_blocks / total_blocks

        if not math.isfinite(usage):
            return 1.0
        return min(1.0, max(0.0, usage))

    def _oracle_decode_work(self, sched, req_data=None):
        total = 0
        for queue in (sched.waiting, sched.running):
            for req in queue:
                original_input = int(req.original_input)
                final_length = int(req.output)
                reached = int(req.num_tokens_reached)
                decode_start = max(original_input, reached)
                total += max(0, final_length - decode_start)

        if req_data is not None:
            incoming_output = max(
                0,
                int(req_data["output_toks"]) - int(req_data["input_toks"]),
            )
            total += incoming_output

        return total

    def _routing_features(self, sched, req_data):
        """Return observable routing features for one candidate instance."""
        input_toks = int(req_data["input_toks"])
        input_hash_ids = req_data.get("input_hash_ids", [])

        prefix_hit = self._lmetric_prefix_hit(
            sched,
            input_toks,
            input_hash_ids,
        )

        if input_hash_ids:
            prefix_class_len = min(
                input_toks,
                len(input_hash_ids),
                self._xp_prefix_tokens,
            )
        else:
            prefix_class_len = 0

        warm = (
            1.0
            if prefix_class_len > 0 and prefix_hit >= prefix_class_len
            else 0.0
        )

        incoming_p = max(0, input_toks - prefix_hit)
        queued_p = self._lmetric_queued_prefill_tokens(sched)
        p_tokens = queued_p + incoming_p

        batch_size = len(sched.waiting) + len(sched.running) + 1

        incoming_tier = int(req_data.get("slo_tier", 2))
        n_stricter, n_same, n_looser = self._relative_slo_counts(
            sched,
            incoming_tier,
        )

        m_pressure = self._kv_pressure(sched)
        d_tokens = self._oracle_decode_work(sched, req_data)

        return {
            "P": p_tokens,
            "BS": batch_size,
            "N_stricter": n_stricter,
            "N_same": n_same,
            "N_looser": n_looser,
            "TPOT_req": float(req_data.get("tpot_slo_ms", 100.0)),
            "XP": float(req_data.get("XP", 0.0)),
            "WARM": warm,
            "M": float(m_pressure),
            "D": float(d_tokens),
            # Debug / telemetry values
            "prefix_hit": prefix_hit,
            "prefix_class_len": prefix_class_len,
            "incoming_p": incoming_p,
            "queued_p": queued_p,
        }

    def _init_custom_expression(self):
        expr = os.environ.get("ROUTING_EXPR", "mul(P, BS)")

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid ROUTING_EXPR {expr!r}: {exc}") from exc

        allowed_names = {
            "P",
            "BS",
            "N_stricter",
            "N_same",
            "N_looser",
            "TPOT_req",
            "XP",
            "RPN",
            "WARM",
            "M",
            "D",
        } | set(_SR_FUNCS)

        allowed_nodes = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Call,
            ast.Name,
            ast.Load,
            ast.Constant,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.UAdd,
            ast.USub,
        )

        for node in ast.walk(tree):
            if not isinstance(node, allowed_nodes):
                raise ValueError(
                    "ROUTING_EXPR uses unsupported syntax "
                    f"{type(node).__name__}: {expr}"
                )

            if isinstance(node, ast.Name):
                if node.id not in allowed_names:
                    raise ValueError(
                        f"Unknown symbol {node.id!r}. "
                        "Allowed variables: P, BS, N_stricter, N_same, N_looser, "
                        "XP, RPN, WARM, M, D. "
                        f"Functions: {sorted(_SR_FUNCS)}"
                    )

            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise ValueError("Only direct function calls are allowed")
                if node.func.id not in _SR_FUNCS:
                    raise ValueError(f"Unsupported function: {node.func.id}")
                if node.keywords:
                    raise ValueError("Keyword arguments are not allowed")

            if isinstance(node, ast.Constant):
                if type(node.value) not in (int, float):
                    raise ValueError("Only numeric constants are allowed")

        self._custom_expr_text = expr
        self._custom_expr_code = compile(tree, "<ROUTING_EXPR>", "eval")
        self.logger.info("CUSTOM routing expression: %s", expr)

    def _eval_custom_expression(
        self, P, BS, N_stricter, N_same, N_looser, TPOT_req, XP, RPN, WARM, M, D
    ):
        scope = {
            **_SR_FUNCS,
            "P": float(P),
            "BS": float(BS),
            "N_stricter": float(N_stricter),
            "N_same": float(N_same),
            "N_looser": float(N_looser),
            "TPOT_req": float(TPOT_req),
            "XP": float(XP),
            "RPN": float(RPN),
            "WARM": float(WARM),
            "M": float(M),
            "D": float(D),
        }

        try:
            score = float(eval(self._custom_expr_code, {"__builtins__": {}}, scope))
        except (ArithmeticError, OverflowError, ValueError, TypeError):
            return float("inf")

        if not math.isfinite(score):
            return float("inf")

        return score

    # -----------------------------------------------------------------------
    # Request loading and real-time routing
    # -----------------------------------------------------------------------

    def load_requests(self, path, enable_prefix_caching=False, is_init=True):
        path = f"../{path}"
        self._enable_prefix_caching = enable_prefix_caching
        self._is_init = is_init
        loaded_lines = 0

        with open(path) as f:
            for line in f:
                if self.req_num > 0 and loaded_lines >= self.req_num:
                    break
                row = json.loads(line)
                if "sub_requests" in row:
                    self._load_agentic_session(row, enable_prefix_caching)
                else:
                    self._load_flat_request(row, enable_prefix_caching)
                loaded_lines += 1

        self._pending_requests.sort(key=lambda r: r["route_time_ns"])

        self.logger.info(
            "Loaded %d requests into pending queue (%d agentic sessions deferred)",
            len(self._pending_requests),
            len(self._deferred_sessions),
        )

    def _load_flat_request(self, row, enable_prefix_caching):
        req_id = self._next_request_id
        self._next_request_id += 1
        slo_tier = int(row.get("slo_tier", 2))
        self._request_slo_tier[req_id] = slo_tier

        req_data = {
            "index": req_id,
            "input_toks": int(row["input_toks"]),
            "output_toks": int(row["input_toks"] + row["output_toks"]),
            "arrival_time_ns": int(row["arrival_time_ns"]),
            "slo_tier": slo_tier,
            "tpot_slo_ms": float(row.get("tpot_slo_ms", 100.0)),
        }
        if "prefix_id" in row:
            req_data["prefix_id"] = row["prefix_id"]
        if "phase" in row:
            req_data["phase"] = row["phase"]
        if enable_prefix_caching:
            req_data["input_hash_ids"] = row.get("input_tok_ids", [])
            req_data["output_hash_ids"] = row.get("output_tok_ids", [])
        self._calibrate(req_data)
        self._pending_requests.append(req_data)

    def _load_agentic_session(self, row, enable_prefix_caching):
        sub_reqs = row["sub_requests"]
        if not sub_reqs:
            return 0
        session_id = row.get("session_id", f"session_{self._next_request_id}")
        base_id = self._next_request_id
        self._next_request_id += len(sub_reqs)
        arrival_ns = int(row["arrival_time_ns"])
        session_tier = int(row.get("slo_tier", 2))
        session_tpot_slo = float(row.get("tpot_slo_ms", 100.0))

        self._deferred_sessions[session_id] = {
            "sub_requests": sub_reqs,
            "next_index": 1,
            "id_base": base_id,
            "slo_tier": session_tier,
            "tpot_slo_ms": session_tpot_slo,
        }

        first = sub_reqs[0]
        first_tier = int(first.get("slo_tier", session_tier))
        first_tpot_slo = float(first.get("tpot_slo_ms", session_tpot_slo))
        self._request_slo_tier[base_id] = first_tier

        req_data = {
            "index": base_id,
            "input_toks": int(first["input_toks"]),
            "output_toks": int(first["input_toks"] + first["output_toks"]),
            "arrival_time_ns": arrival_ns,
            "session_id": session_id,
            "sub_request_index": 0,
            "slo_tier": first_tier,
            "tpot_slo_ms": first_tpot_slo,
        }
        if enable_prefix_caching:
            req_data["input_hash_ids"] = first.get("input_tok_ids", [])
            req_data["output_hash_ids"] = first.get("output_tok_ids", [])
        self._calibrate(req_data)
        self._pending_requests.append(req_data)
        self._request_to_session[base_id] = (session_id, 0)

        return len(sub_reqs)

    def route_arrived_requests(self, current_time_ns):
        routed = 0
        while self._pending_idx < len(self._pending_requests):
            req_data = self._pending_requests[self._pending_idx]
            if req_data["route_time_ns"] > current_time_ns:
                break

            req_data["XP"] = self._get_prefix_popularity(req_data)
            instance_id = self._select_instance(
                self.prefill_schedulers, "prefill", req_data
            )
            self._observe_prefix_popularity(req_data)
            sched = self.prefill_schedulers[instance_id]

            if sched.enable_prefix_caching:
                sched.add_request([
                    req_data["index"], sched.model,
                    req_data["input_toks"], req_data["output_toks"],
                    req_data["arrival_time_ns"], sched.instance_id,
                    req_data.get("input_hash_ids", []),
                    req_data.get("output_hash_ids", []),
                ], is_init=self._is_init)
            else:
                sched.add_request([
                    req_data["index"], sched.model,
                    req_data["input_toks"], req_data["output_toks"],
                    req_data["arrival_time_ns"], sched.instance_id,
                ], is_init=self._is_init)

            self._pending_idx += 1
            routed += 1

        return routed

    def has_pending_requests(self):
        return self._pending_idx < len(self._pending_requests)

    def get_first_arrival_time(self):
        if self._pending_requests:
            return max(1, self._pending_requests[0]["route_time_ns"])
        return 1

    # -----------------------------------------------------------------------
    # Agentic dependency chain management
    # -----------------------------------------------------------------------

    def notify_request_completed(self, request_id, completion_time_ns):
        self._request_slo_tier.pop(request_id, None)

        session_info = self._request_to_session.pop(request_id, None)
        if session_info is None:
            return
        session_id, completed_idx = session_info
        session = self._deferred_sessions.get(session_id)
        if session is None:
            return

        sub_reqs = session["sub_requests"]
        next_idx = session["next_index"]
        base_id = session["id_base"]
        session_tier = session.get("slo_tier", 2)
        session_tpot_slo = float(session.get("tpot_slo_ms", 100.0))

        tool_duration_ns = int(sub_reqs[completed_idx].get("tool_duration_ns", 0))
        release_time_ns = completion_time_ns + tool_duration_ns

        if next_idx < len(sub_reqs):
            next_sub = sub_reqs[next_idx]
            next_id = base_id + next_idx
            next_tier = int(next_sub.get("slo_tier", session_tier))
            next_tpot_slo = float(next_sub.get("tpot_slo_ms", session_tpot_slo))
            self._request_slo_tier[next_id] = next_tier

            req_data = {
                "index": next_id,
                "input_toks": int(next_sub["input_toks"]),
                "output_toks": int(next_sub["input_toks"] + next_sub["output_toks"]),
                "arrival_time_ns": release_time_ns,
                "session_id": session_id,
                "sub_request_index": next_idx,
                "slo_tier": next_tier,
                "tpot_slo_ms": next_tpot_slo,
            }
            if self._enable_prefix_caching:
                req_data["input_hash_ids"] = next_sub.get("input_tok_ids", [])
                req_data["output_hash_ids"] = next_sub.get("output_tok_ids", [])
            self._calibrate(req_data)
            self._insert_pending_sorted(req_data)
            self._request_to_session[next_id] = (session_id, next_idx)
            session["next_index"] = next_idx + 1
        else:
            del self._deferred_sessions[session_id]

    def _insert_pending_sorted(self, req_data):
        arrival = req_data["route_time_ns"]
        lo = self._pending_idx
        hi = len(self._pending_requests)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._pending_requests[mid]["route_time_ns"] <= arrival:
                lo = mid + 1
            else:
                hi = mid
        self._pending_requests.insert(lo, req_data)

    def has_deferred_sessions(self):
        return bool(self._deferred_sessions)

    def get_next_pending_arrival(self):
        if self._pending_idx < len(self._pending_requests):
            return self._pending_requests[self._pending_idx]["route_time_ns"]
        return None

    @staticmethod
    def _calibrate(req_data):
        """Apply the sim-to-real knobs of serving/core/calibration.py.

        ``route_time_ns`` is when the router sees the request (after the
        front-end delay); ``arrival_time_ns`` stays the TTFT reference.
        """
        req_data["route_time_ns"] = (req_data["arrival_time_ns"]
                                     + calibration.frontend_delay_ns(req_data["input_toks"]))
        if calibration.uncached_outputs() and "output_hash_ids" in req_data:
            req_data["output_hash_ids"] = []

    def _lmetric_prefix_hit(self, sched, input_toks, input_hash_ids):
        input_toks = int(input_toks)
        if input_toks <= 0 or not sched.enable_prefix_caching or not input_hash_ids:
            return 0

        probe = Request(
            -1,
            sched.model,
            input_toks,
            input_toks + 1,
            0,
            sched.instance_id,
            list(input_hash_ids),
            [],
        )
        _, npu_hit, lower_hit = sched.kv.get_computed_blocks(probe)
        return npu_hit + lower_hit

    def _lmetric_queued_prefill_tokens(self, sched):
        total = 0
        for req in sched.waiting:
            target = req.original_input if req.is_init else req.num_tokens_reached
            if req.is_init:
                hit = self._lmetric_prefix_hit(
                    sched, req.original_input, req.input_hash_ids
                )
                available = max(req.num_computed_tokens, hit)
            else:
                available = req.num_computed_tokens
            total += max(0, target - available)
        return total

    def get_hotspot_telemetry(self):
        stats = dict(self._hotspot_stats)
        stats["warm_replica_hist"] = dict(self._warm_replica_hist)

        phase_stats = {}
        for phase, raw in self._hotspot_phase_stats.items():
            p = dict(raw)
            n = p["requests"]
            p["mean_xp"] = p["xp_sum"] / n if n > 0 else 0.0
            p["mean_rpn"] = p["rpn_sum"] / n if n > 0 else 0.0
            phase_stats[phase] = p
        stats["phase_stats"] = phase_stats

        routed = stats["routed"]
        if routed > 0:
            stats["warm_any_pct"] = 100.0 * stats["warm_any"] / routed
            stats["partial_replication_pct"] = (
                100.0 * stats["partial_replication"] / routed
            )
            stats["hotspot_pressure_pct"] = (
                100.0 * stats["hotspot_pressure"] / routed
            )
            stats["different_from_lmetric_pct"] = (
                100.0 * stats["different_from_lmetric"] / routed
            )
        else:
            stats["warm_any_pct"] = 0.0
            stats["partial_replication_pct"] = 0.0
            stats["hotspot_pressure_pct"] = 0.0
            stats["different_from_lmetric_pct"] = 0.0

        return stats

    def get_whale_trace(self):
        return list(self._whale_trace)

    # -----------------------------------------------------------------------
    # Legacy: upfront routing (kept for backward compat)
    # -----------------------------------------------------------------------

    def generate(self, path, enable_prefix_caching=False, is_init=True):
        self.load_requests(path, enable_prefix_caching, is_init)
        self.route_arrived_requests(float("inf"))
        for scheduler in self.schedulers:
            self.logger.info(
                "Added %d requests to scheduler[%d] (%s type)",
                len(scheduler.waiting),
                scheduler.instance_id,
                scheduler.pd_type,
            )

    def transfer_prefill_request(self, requests):
        for req in requests:
            instance_id = self._select_instance(self.decode_schedulers, "decode")
            self.decode_schedulers[instance_id].add_decode(req)