"""Sim-to-real calibration knobs (all off by default).

Loaded once from the JSON file named by the env var ``SIM_CALIBRATION`` (or the
``--calibration`` CLI flag, which sets that variable). The env var reaches every
simulator a sweep or SR script starts, with no change to those scripts.

Knobs, fitted against a real deployment (see scripts/fit_calibration.py):

  frontend_ms, frontend_ms_per_ktok
      A request reaches the router only after
      ``frontend_ms + frontend_ms_per_ktok * prompt_tokens / 1000``. This models
      HTTP, the router's tokenisation and vLLM's API-server processing, which
      happen before the engine queue and do not block other requests' steps.
      TTFT is still measured from the original arrival.
  step_ms, step_ms_per_seq
      Added to every forward step: ``step_ms + step_ms_per_seq * num_seqs``.
      This models the per-step CPU work (scheduling, input preparation,
      sampling, detokenisation) that the GPU kernel profiles do not include.
  step_ms_per_prefill_kctx
      Also added to a step: this many ms per 1k tokens of KV context of the
      requests prefilling in it. This is the engine-side alternative to
      ``frontend_ms_per_ktok`` for the extra long-context TTFT seen on the real
      GPUs. Unlike the front-end delay, it also stalls the decodes that share
      the step, so the loaded runs can tell the two explanations apart.
  step_ms_per_decode_kctx
      Also added to a step: this many ms per 1k tokens of KV context of the
      requests decoding in it (n_decode x mean decode KV length). On the real
      A40s the TPOT grows with the KV in flight (PolyServe's fit in job 10632:
      0.23 ms per in-flight ktok, R^2 0.994). This covers whatever part of that
      growth the profiled attention kernels miss, which matters on a replica
      that holds most of the cluster's long sessions.
  uncached_outputs
      The KV of a request's generated tokens is not reusable by the next turn of
      its session. In a trace replay the model's real output differs from the
      recorded output ids that the next turn's prompt contains, so the real
      engine re-prefills them.

Example file:
  {"frontend_ms": 15, "frontend_ms_per_ktok": 4.0,
   "step_ms": 1.0, "step_ms_per_seq": 0.12, "uncached_outputs": true}
"""

from __future__ import annotations

import json
import os

KNOBS = {
    "frontend_ms": 0.0,
    "frontend_ms_per_ktok": 0.0,
    "step_ms": 0.0,
    "step_ms_per_seq": 0.0,
    "step_ms_per_prefill_kctx": 0.0,
    "step_ms_per_decode_kctx": 0.0,
    "uncached_outputs": False,
}

_cal = None


def get():
    """The active calibration as a dict (defaults when none is configured)."""
    global _cal
    if _cal is None:
        cal = dict(KNOBS)
        path = os.environ.get("SIM_CALIBRATION", "").strip()
        if path:
            with open(path) as f:
                data = json.load(f)
            unknown = set(data) - set(KNOBS) - {"comment", "source", "fit"}
            if unknown:
                raise ValueError(f"{path}: unknown calibration keys {sorted(unknown)}")
            cal.update({k: data[k] for k in KNOBS if k in data})
        _cal = cal
    return _cal


def active():
    c = get()
    return any(c[k] for k in KNOBS)


def frontend_delay_ns(prompt_tokens):
    c = get()
    return int(round((c["frontend_ms"] + c["frontend_ms_per_ktok"] * prompt_tokens / 1000.0) * 1e6))


def step_overhead_ns(num_seqs, prefill_kv_tokens=0, decode_kv_tokens=0):
    c = get()
    return int(round((c["step_ms"] + c["step_ms_per_seq"] * num_seqs
                      + c["step_ms_per_prefill_kctx"] * prefill_kv_tokens / 1000.0
                      + c["step_ms_per_decode_kctx"] * decode_kv_tokens / 1000.0) * 1e6))


def uncached_outputs():
    return bool(get()["uncached_outputs"])
