# Four independent Nano requests at 4K

## Follow-up checks, 25 December

At `59faeff79b35bdc416f3f1cf295498689574fcf6`, job 12291 passed
965 CPU, 520 draft CPU and 334 runtime CPU tests. The CPU wheel SHA-256
was `48283f3d52ed02ab001f5a75f44b558126e9d1c2b244969d3a9a2081cee286b5`.
Two independent single-MI210 checks use this revision:

- 12292 tests four concurrent 3968+128 histories against solo controls
  in both request orders, followed by short refill. Forced length applies
  only to this capacity check.
- 12297 compares eager and graph execution in both launch orders at
  concurrency 1, 2 and 4 with three measured bursts each. Require
  63 graph replays at 1 and 4, eager fallback at 2 and a final two-slot
  eager rollback. Report speed only after parity and dispatch checks.

25 December 2026 · [#60](https://github.com/n1024829/vllm-mi250/issues/60) · n1024829

## Capacity diagnostic · 25 December UTC

Job 12292 exited 1 after 16m23s on one MI210. Pinned image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `79b9fe29e77a767628672d4073f795e41740672052c2a0429f53f52d8729c401`.
All four forward solo controls reached 3968+128 tokens. The first
control also matched the sealed sustained reference. The forward burst
passed joint progress, input IDs, output tokens, scores and length stops
against those controls. The subsequent assertion required both a final
graph width of four and a positive replay count. Neither value was logged.
The run stopped before refill or reverse order. No capacity qualification
or timing claim follows from this partial result.

Job 12312 repeats both orders at `59faeff` with per-width counters in
the private launcher. The graph can change width as requests drain.
Require actual four-row body and vocabulary replay, matching counts,
the original parity checks and post-drain refill. The counters add host
overhead; use 12297 for matched performance. Keep the two-slot rollback.

## Starting point

Use the [M2.53 handoff from #55](https://github.com/n1024829/vllm-mi250/pull/55#issuecomment-8066900462).
Job 12226 was queued against `4e4f20946f9dc1f56a54d238b20a896becfeaa73`.
Check its receipts before repeating any work. Keep those results on #55.
Bring the required slot changes into this branch from the integrated revision
and record the exact commit before qualification. Leave MTP changes on #55.

## Test matrix

Use the same Nano checkpoint, wheel, MI210 image and kernels across controls.
Start with one MI210 through Slurm, TP1 eager, target-only and fusion off.
Use distinct prompts and serial references for every surviving request.

| Stage | Workload | Check before advancing |
|---|---|---|
| M2.19 controls | One request, then two, with fixed seeds and token budgets | Capture per-request decisions, stops, route and state fingerprints, cache and scratch headroom. |
| M2.29 and M2.53 admission | Four overlapping requests in both orders, including 4,088 input plus eight output tokens alongside shorter prompts | Check actual overlap, exact agreement with each solo reference and independent cache ownership. Include a separate 64-token overlap case. |
| M2.33 reuse | Cancel three requests, refill freed slots with different prompts, permute and drain | Check the uninterrupted request and replacements against solo results. Rule out stale state and measure memory after drain. |
| M2.4 replay | After eager parity, repeat length transitions, evictions and slot permutations with graphs | Verify replay dispatch, state parity and steady memory over repeated cycles. |

Stop on a mismatch. Record the first divergent layer, slot and step without
logging private inputs. Unset both C4 flags and `VLLM_CDNA2_NANO_GRAPH_4K`,
restart with two sequences and verify the eager control.

## Decision

Time correct configurations without tracing in both launch orders. Report
per-user time to first token, decode latency, total output tokens/s, median,
spread and peak memory. Include short single-request performance. Publish
the tested commit, wheel, image, job IDs and rollback result for Mobocop.
Keep serving defaults unchanged. [#62](https://github.com/n1024829/vllm-mi250/issues/62)
owns expansion beyond 4K.

## Verified eager control

On one MI210, stock 0.35.0, Nano revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`,
image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Use ordered TP1, 512-token chunking, maximum length 4096, greedy scored output,
fusion, prefix reuse, speculation and graphs off. Set `VLLM_CDNA2_NANO_4K=1`.
Request four slots only with `VLLM_CDNA2_NANO_C4_EAGER=1`.

12226 stopped on a stale observer before C4. 12233 missed the CPU dependency
mount. 12235 passed 74 checks then aborted importing the runtime. 12238
passed all 87 with Torch imported first. 12239 completed both orders in
15m55s at `c8bf9e2a3d6276f8c0f6d2634fb766bfe623a8d3`, wheel
`09e2bff53957d9a594a1fb222feeaad7a98d84f66fe5e08dc131604404b72a03`.
All seven short decode steps matched the four solo fingerprint sets across
40 cache layers, including routes where present. Exact tokens, finishes and
the existing score tolerance passed, including three live cancellations,
survivor progress, reversed refill, four 64-token requests and 4088+8
alongside English, code and passage. The 53.08 GiB load left room for 700
committed blocks (4.85 GiB), with 4.39/4.26 GiB device free after drain.
Do not sum virtual views to estimate physical allocation.

12242 completed 0:0 in 23m52s at `c33980df6496f04b2ca262813cf1613eac1bf101`,
wheel `84ef9be47cec8876659d50a85da17e14da7b267049c3f9e628d6fddcab5d4147`.
Each arm ran short and full warm checks before three untraced scored
64-output bursts. C1 is English, C2 adds code, C4 adds French and maths.
Medians with min–max follow. TTFT starts before the first admission and
decode excludes the first token. Aggregate throughput includes prefill.
The reverse two-slot worker had C4 disabled, confirming rollback.

| Order | Users | TTFT s | Per-user decode t/s | Aggregate output t/s | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| forward | 1 | 0.8369 (0.8359–0.8377) | 6.4307 (6.4303–6.4324) | 6.0183 (6.0182–6.0207) | 54.161 |
| forward | 2 | 1.6948 (1.6944–1.6972) | 3.6624 (3.6546–3.6632) | 6.7736 (6.7597–6.7752) | 54.161 |
| forward | 4 | 2.4862 (2.4779–2.4863) | 1.8021 (1.8001–1.8042) | 6.8367 (6.8295–6.8457) | 54.165 |
| reverse | 4 | 2.4625 (2.4595–2.4629) | 1.8131 (1.8112–1.8132) | 6.8798 (6.8732–6.8810) | 54.165 |
| reverse | 2 | 1.8968 (1.8922–1.9143) | 3.3103 (3.2837–3.3200) | 6.1175 (6.0664–6.1324) | 54.161 |
| reverse | 1 | 0.9448 (0.9435–0.9493) | 5.6980 (5.6873–5.7385) | 5.3333 (5.3215–5.3677) | 54.161 |

C4 increased aggregate throughput only 0.9% over C2 forward and 12.5% reverse. C1 and C2 slowed in the final worker. The prompt mix also changes with concurrency. Use these as capacity controls, not evidence of linear scaling. Disable the C4 flags and restart with two slots for rollback.

## Four-request graph replay

Job 12272 completed 0:0 in 17m13s on one MI210 at
9498a5d776d3b89b389087da8391eb460aedf4bc after 12271 passed 964 CPU,
520 draft CPU and 334 runtime CPU tests. GPU wheel SHA256
7c9bb7d29ede31643ff9d2fb041a44ca963fafee54526169be99e8261a13e3e0.
Same pinned image, checkpoint and four scored requests as the eager
control. Use the ordered target, four sequences, C4 eager admission,
`VLLM_CDNA2_NANO_GRAPH_4K=1` and `VLLM_CDNA2_NANO_C4_GRAPH=1`.
Speculation and prefix caching stayed disabled.

Both fresh workers passed solo and joint checks, reversing request order
in the second. Seven decode steps matched solo KV and recurrent fingerprints
across 40 layers with one consistent request permutation per step. Job 12272 sampled
cache state and the final hidden row after the graph call, including six
replays. The wrapper passed no routes to the observer. Job 12239 separately
checked routes where present in eager mode. Three live
requests were cancelled while the survivor progressed. All four completed
after refill. The mixed batch included one 4,088 + 8 history. Four simultaneous
full-length histories are a separate check.

Each worker ran one warm-up burst and three measured bursts of four
64-output requests. Every measured burst replayed all 63 decode steps.
Median (minimum–maximum) across warm bursts follows.

| Order | Host TTFT s | Per-user decode t/s | Aggregate output t/s including prefill |
|---|---:|---:|---:|
| Forward | 2.0099 (2.0084–2.0119) | 3.8548 (3.8545–3.8551) | 13.9494 (13.9462–13.9498) |
| Reverse | 2.1610 (2.1589–2.1616) | 3.8883 (3.8880–3.8884) | 13.9409 (13.9403–13.9413) |

Peak allocated 54.321 GiB, mapped cache 4.598 GiB, 4.676 GiB free after
drain in both orders. Aggregate was 2.04× and 2.03× the respective eager
C4 medians from 12242. These are separate jobs, without interleaved
eager/graph launch orders. For four-slot eager rollback keep
`VLLM_CDNA2_NANO_C4_EAGER=1`, clear both `VLLM_CDNA2_NANO_C4_GRAPH`
and `VLLM_CDNA2_NANO_GRAPH_4K`, then restart. For two-slot eager also
clear `VLLM_CDNA2_NANO_C4_EAGER` and restart with two sequences.

The [preemption study](2026-12-27-nano-preemption.md) later verified
four-slot graph transitions across 128/129 and 2,048/2,049 positions
in both orders with forced scheduler reset. Spontaneous preemption
under memory pressure remains unverified.
