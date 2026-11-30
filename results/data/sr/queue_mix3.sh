#!/bin/bash
# Queued 3-tier (code/chat/agent) runs; executed inside the sim container.
cd /app/LLMServingSim
WL=""; for L in 0.75 1 1.25; do WL="$WL workloads/slo/mix3-L$L-s2.jsonl"; done
python3 scripts/slo_sweep.py --out-dir outputs/slo/mix3 --workloads $WL \
  --policy lmetric=LMETRIC --policy 'pplusbs=CUSTOM:add(P, BS)' \
  --policy 'avoid=CUSTOM:mul(P, add(BS, mul(4, N_looser)))' \
  --policy 'mixsym=CUSTOM:mul(P, add(BS, mul(4, add(N_stricter, N_looser))))' \
  --policy 'protect=CUSTOM:mul(P, add(BS, mul(4, N_stricter)))' --jobs 6
RUNGS="mix3-L1-s0|mix3-L0.75-s0,mix3-L1.25-s0|mix3-L0.75-s1,mix3-L1-s1,mix3-L1.25-s1,mix3-L0.75-s2,mix3-L1-s2,mix3-L1.25-s2"
HOLD="mix3-L0.5-s3,mix3-L0.75-s3,mix3-L1-s3,mix3-L1.25-s3,mix3-L0.5-s4,mix3-L0.75-s4,mix3-L1-s4,mix3-L1.25-s4"
COMMON="--jobs 6 --import-dir outputs/slo/mix3 --rungs $RUNGS --holdout $HOLD"
for spec in "run4_mix3_seeded human 50" "run5_mix3_tierfree tierfree 40" "run6_mix3_unseeded lmetric 50"; do
  set -- $spec
  mkdir -p outputs/slo/sr/$1
  echo "$(date +%H:%M:%S) QUEUE start $1" >> outputs/slo/sr/queue.log
  python3 scripts/sr_search.py --run-dir outputs/slo/sr/$1 --seed-set $2 --budget-min $3 $COMMON \
    > outputs/slo/sr/$1/stdout.txt 2>&1
  echo "$(date +%H:%M:%S) QUEUE done $1 rc=$?" >> outputs/slo/sr/queue.log
done
echo "$(date +%H:%M:%S) QUEUE all done" >> outputs/slo/sr/queue.log
