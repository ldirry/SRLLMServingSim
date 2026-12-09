#!/usr/bin/env python3
"""Top N distinct structures of a finished SR search, for its GPU validation.

sr_search.py ranks fully trained candidates by training fitness - 0.02 * size. Its top 3
can differ only in a constant (job 10703: 1.31 / 1.51 / 1.74 * N_stricter, identical on
every 75 % workload), which leaves the GPU validation nothing to choose between. This
keeps the best constant of each structure (sr_search.struct_key) and writes

  <sr-dir>/val{1..N}.txt   one expression each (run_validation.sh VAL_TOP=val)
  <sr-dir>/val.json        id, expression, size, training fitness, rank in the leaderboard

New searches do this themselves (top*.txt, --no-distinct-finalists to turn it off).

  python scripts/distinct_top.py --sr-dir outputs/cluster/10703/sr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sr_search import struct_key  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sr-dir", type=Path, required=True)
    p.add_argument("-n", type=int, default=3)
    p.add_argument("--prefix", default="val")
    a = p.parse_args()

    cands = json.loads((a.sr_dir / "candidates.json").read_text())
    full = max(c["rung"] for c in cands if not c["ref"])
    rows = []
    for c in cands:
        if c["ref"] or c["rung"] != full or c["origin"].startswith(("import", "ref")):
            continue
        fit = sum(r["slo_pct"] for r in c["results"].values()) / len(c["results"])
        rows.append({"id": c["id"], "expr": c["expr"], "size": c["size"], "fitness": fit,
                     "score": fit - 0.02 * c["size"]})   # = Cand.best() at the full rung
    rows.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["leaderboard_rank"] = i

    out, seen = [], set()
    for r in rows:
        k = struct_key(r["expr"])
        if k not in seen:
            seen.add(k)
            out.append(r)
        if len(out) == a.n:
            break
    if len(out) < a.n:
        sys.exit(f"only {len(out)} distinct structures at rung {full}")
    for k, r in enumerate(out, 1):
        (a.sr_dir / f"{a.prefix}{k}.txt").write_text(r["expr"] + "\n")
        print(f"{a.prefix}{k}: #{r['id']} (rank {r['leaderboard_rank']}, size {r['size']}, "
              f"fitness {r['fitness']:.2f}) {r['expr']}")
    (a.sr_dir / f"{a.prefix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
