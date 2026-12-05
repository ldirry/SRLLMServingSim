# Hand-picked routing expressions for the trace workloads (chat T0 / api T1 / code T2),
# sourced by deploy/real/run_real_eval.sh and deploy/sim/run_sim_sr.sh (labels c1-c6).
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
# N_stricter + N_same + N_looser + 1 = BS, so given BS and N_same the tier-relative
# counts add only the stricter/looser split. Their use is asymmetry: a chat request
# (tier 0) always sees N_stricter = 0, a code request (tier 2) always N_looser = 0.
# c5: looser requests yield to stricter ones: api/code requests avoid instances with
#     many chat requests (keeps those batches small = chat TPOT); chat requests see
#     N_stricter = 0 and are routed by plain LMETRIC (prefix affinity).
C5_EXPR=${C5_EXPR:-"add(mul(P, BS), mul(N_stricter, mul(BS, BS)))"}
# c6: c1 + c5
C6_EXPR=${C6_EXPR:-"add(mul(P, BS), mul(add(BS, N_stricter), mul(BS, BS)))"}
# sr#180: SR winner on trace2 (job 10659) = 2P + BS + N_looser + 2*N_stricter:
#     the looser tier gives way (code requests avoid chat-heavy instances).
SR180_EXPR="add(add(add(N_stricter, P), add(add(N_looser, BS), N_stricter)), P)"
