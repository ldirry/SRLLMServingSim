#!/usr/bin/env python3
"""Cluster config for another model with the real engines' KV capacity.

The simulator sizes an instance's KV cache as
    (npu_mem.mem_size GiB x npu_mem.mem_util - weights) / KV bytes per token
(serving/core/memory_model.py). This script picks mem_util so that the capacity equals
the KV tokens vLLM reported on the real A40s ("GPU KV cache size: N tokens"), like
configs/cluster/A40_4_instances_realkv.json for Llama-3.1-8B (202,752 tokens, 0.8273).

Weights are counted like MemoryModel.get_weight for a dense decoder at TP 1 and bf16:
embedding + per layer (q, k, v, o, q/k norms for qwen3, gated MLP, two norms) + final norm
+ LM head. The simulator counts the LM head also when it is tied to the embedding (Llama-3.2-3B),
so it is counted here too: mem_util is only a way to reach vLLM's KV capacity in the simulator.

  python scripts/make_cluster_config.py --model Qwen/Qwen3-8B --kv-tokens 170000 \\
      --out configs/cluster/A40_4_instances_qwen3-8b_realkv.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3


def weight_bytes(cfg: dict, fp: int = 2) -> int:
    h, inter, L, v = (cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"],
                      cfg["vocab_size"])
    nh = cfg["num_attention_heads"]
    hd = cfg.get("head_dim", h // nh)
    kvh = cfg.get("num_key_value_heads", nh)
    attn = h * nh * hd + 2 * h * kvh * hd + nh * hd * h
    if cfg.get("model_type", "").startswith("qwen3"):
        attn += 2 * hd                      # q_norm, k_norm
    per_layer = attn + 3 * h * inter + 2 * h
    return fp * (v * h + L * per_layer + h + v * h)


def kv_bytes_per_token(cfg: dict, fp: int = 2) -> int:
    nh = cfg["num_attention_heads"]
    hd = cfg.get("head_dim", cfg["hidden_size"] // nh)
    return 2 * cfg.get("num_key_value_heads", nh) * hd * cfg["num_hidden_layers"] * fp


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="id with a config in configs/model/<id>.json")
    p.add_argument("--kv-tokens", type=int, required=True, help="vLLM's KV cache size per GPU")
    p.add_argument("--template", default="configs/cluster/A40_4_instances_realkv.json")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cfg = json.loads((REPO / "configs" / "model" / f"{a.model}.json").read_text())
    tpl = json.loads((REPO / a.template).read_text())
    w, kv = weight_bytes(cfg), kv_bytes_per_token(cfg)
    out = copy.deepcopy(tpl)
    utils, sizes = [], []
    for node in out["nodes"]:
        for inst in node["instances"]:
            need = a.kv_tokens * kv + w
            if need > inst["npu_mem"]["mem_size"] * GIB:
                # does not fit (e.g. Qwen3-14B with Llama-3.1-8B's KV): a hypothetical GPU with
                # more memory. mem_size only sizes the KV cache in the simulator; mem_bw and the
                # step latencies stay the template's, so only the capacity changes.
                inst["npu_mem"]["mem_size"] = -(-need // GIB) + 1
            mem = inst["npu_mem"]["mem_size"] * GIB
            u = round(need / mem + 5e-5, 4)     # round up: never fewer blocks than vLLM
            inst["model_name"] = a.model
            inst["npu_mem"]["mem_util"] = u
            utils.append(u)
            sizes.append(inst["npu_mem"]["mem_size"])
    (REPO / a.out).write_text(json.dumps(out, indent=2) + "\n")
    tokens = int((utils[0] * sizes[0] * GIB - w) // kv)
    grown = sizes[0] != tpl["nodes"][0]["instances"][0]["npu_mem"]["mem_size"]
    print(f"{a.model}: weights {w / GIB:.2f} GiB, KV {kv} B/token, mem_util {utils[0]}"
          f"{f' of {sizes[0]} GiB (enlarged)' if grown else ''} "
          f"-> {tokens} KV tokens per GPU (target {a.kv_tokens}); wrote {a.out}")


if __name__ == "__main__":
    main()
