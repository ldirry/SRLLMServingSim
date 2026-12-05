# Hand-picked routing expressions for the trace workloads (chat T0 / api T1 / code T2),
# sourced by deploy/real/run_real_eval.sh and deploy/sim/run_sim_sr.sh (labels c1-c4).
# Each one tests one part of the SR winner sr#136 (job 10654), which gained +5.7 pp
# over LMETRIC at x1.25 on the GPUs but lost 1-2 pp at x0.5 / x0.75:
#   sr#136 = add(sub(P, N_same), mul(BS, add(pdiv(P, N_same), mul(BS, BS))))
#          = P - N_same + BS*P/N_same + BS^3          (pdiv(a, 0) = 1)
# P = uncached prefill tokens queued on the instance incl. the new request's,
# BS = requests on the instance + 1, N_same = those of the new request's tier.
SR136_EXPR="add(sub(P, N_same), mul(BS, add(pdiv(P, N_same), mul(BS, BS))))"
# c1: LMETRIC + cubic batch penalty. Is BS^3 alone the gain? At low load BS^3 is
#     small, so routing stays LMETRIC-like (prefix affinity, low TTFT).
C1_EXPR=${C1_EXPR:-"add(mul(P, BS), mul(BS, mul(BS, BS)))"}
# c2: c1 + smooth tier affinity: P*BS discounted by same-tier requests, without
#     sr#136's jump at N_same = 0.
C2_EXPR=${C2_EXPR:-"add(pdiv(mul(P, BS), add(1, N_same)), mul(BS, mul(BS, BS)))"}
# c3: additive, no P*BS product: shortest prefill queue at low load, batch
#     balance at high load.
C3_EXPR=${C3_EXPR:-"add(P, mul(BS, mul(BS, BS)))"}
# c4: SR's 7-node find #58 (training +4.2 pp vs +4.9 for sr#136); ignores P on
#     instances without the request's tier.
C4_EXPR=${C4_EXPR:-"add(pdiv(P, N_same), mul(BS, BS))"}
