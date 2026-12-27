# Nano verification cost and draft depth, 25 December 2026

**Use depth one selectively.** It helped code and library in both orders,
but weather was slower. Depth two committed more tokens per step and lost
to target-only on all four prompts. Direct snapshot writes reduced logical
traffic without a reproducible decode win. The direct write path was retired.

## Follow-up checks

Job 12277 at `2a6ef6bb3da9ceae0d72a0c5da506b2243b83467` passed
963 CPU, 573 draft CPU and 352 runtime CPU tests. CPU wheel SHA-256:
`a7021a80d345e35d9e11524912457eee22f97008aaa645e86bbe2e3bac28ba3d`.
[Job 12296](#capture-stream-slot-expansion) verified sharing across all
32 recurrent layers and serial state parity in both orders on one MI210.
The benefit did not repeat and the capture-stream path was retired.

TP2 job 12261 at `9bf1adc269ff6cbd23fc152f35a0c05338336e38`
passed its first target control and released both MI210s. SIGKILL
interrupted the first MTP startup two seconds after a colocated CPU
job ended. The cause is unknown. Retry 12294 at the same revision
repeated target / batched depth one / batched depth one / target.
All four arms passed in 36m44s. See the [held-out TP2 results](2026-12-25-nano-tp2.md#held-out-code-and-edit).

## Zero-proposal replay on the depth-one worker

Job 12268 completed 0:0 in 26m11s on one MI210 at
`4cfaa9e895b8b9e9dcd3df5c5d62e753f93ba069`. Image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `d97ad23fa2cbbba2589c52c0e02acde2eb793c97264c40cd7fe2bcc298ff85f4`.
Stock dynamic scheduling selected K=0 for a single request on the
depth-one worker. The only treatment was `VLLM_CDNA2_NANO_MTP_ZERO_GRAPH=1`.
Each 64-output replay trial executed 63 graph calls; controls executed
zero. Separate traces reached zero proposals. Both replay arms matched
serial state at all 40 layers for seven steps on each of five short
cases, including incoming offset one at all 32 recurrent layers.
All arms passed scored comparisons and stopped after one token on prose.

Three warm trials per cell, median (minimum–maximum). Forward runs code
then edit; reverse runs edit then code. Peak allocated memory rose from
55.012 to 55.091 GiB.

| Order | Mode | Case | Decode (tokens/s) | TTFT (s) | Elapsed (s) |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | Stock | Code | 5.485 (5.469–5.486) | 0.706 (0.704–0.706) | 12.193 (12.189–12.223) |
| Forward | Stock | Edit | 5.465 (5.448–5.467) | 1.270 (1.270–1.273) | 12.798 (12.793–12.836) |
| Forward | Replay | Code | 12.774 (12.773–12.775) | 0.524 (0.523–0.525) | 5.456 (5.455–5.456) |
| Forward | Replay | Edit | 12.769 (12.768–12.774) | 1.092 (1.092–1.095) | 6.026 (6.024–6.029) |
| Reverse | Replay | Edit | 12.813 (12.812–12.817) | 1.027 (1.027–1.030) | 5.944 (5.943–5.947) |
| Reverse | Replay | Code | 12.818 (12.815–12.822) | 0.493 (0.492–0.493) | 5.407 (5.406–5.409) |
| Reverse | Stock | Edit | 5.685 (5.685–5.694) | 1.245 (1.245–1.246) | 12.327 (12.309–12.327) |
| Reverse | Stock | Code | 5.671 (5.671–5.672) | 0.691 (0.691–0.692) | 11.800 (11.799–11.800) |

The 2.25–2.34× decode gain applies only to the K=0 fallback on this
worker. The final stock arm verified rollback with the flag disabled.
[Jobs 12304 and 12335](2026-12-26-nano-switching.md) stopped without
covering the required scored switch after rejection. [Job 12343](2026-12-26-nano-adaptive-depth.md)
covered both offsets. Adaptive selection took longer than target-only in
nine of ten comparisons. The wrapper was removed. The separately tested
zero-proposal replay above remains opt-in.

## Sparse page offset comparison

Job 12264 at `d8718cfbc82861393cb2ace05a5af68652fe5a74` stopped after
short parity in the first candidate arm. The private launcher compared
input and position tuples to JSON arrays decoded as lists. This failed
even for identical values on all five saved control histories. [Job 12299](2026-12-26-nano-page-offsets.md)
normalised list pairs and passed short parity and state checks in all four
arms. TTFT and elapsed time increased in every pair. Page offset caching
was retired.

## Current qualification limits

The runtime rejects any value other than `0` for these retired switches.
Leave them unset. Historical settings below identify earlier builds only.

- `VLLM_CDNA2_NANO_MTP_DIRECT`
- `VLLM_CDNA2_NANO_MTP_GROUP_SLOTS`
- `VLLM_CDNA2_NANO_MTP_CAPTURE_SLOTS`
- `VLLM_CDNA2_NANO_MTP_PAGE_OFFSETS`
- `VLLM_CDNA2_NANO_MTP_CACHE_METADATA` (unmeasured, deferred under M2.65)

Depth two has TP1 evidence from 12216 and 12220. TP1 depth three and
TP2 depths two and three had only CPU or synthetic coverage. Job 12177
produced no TP2 device result. These depths are now blocked on the
respective paths. Synthetic four-snapshot tests remain useful for rollback.
[Jobs 12215 and 12223](2026-12-25-nano-timings.md#transfer-and-admission-follow-up)
tested `VLLM_CDNA2_NANO_BATCH_READS` only on the target graph. Combining
it with `VLLM_CDNA2_NANO_MTP_GRAPH`, including at depth two, lacks GPU
qualification and is now rejected.

## Controls and receipts

Same one-MI210 ordered graph, publisher checkpoint, image and scoring as
[M2.43](2026-12-25-nano-timings.md), without prefix reuse or optional
fusions. Fresh worker per arm. Three timed warm requests per prompt after
separate diagnostics. Each delivered 64 outputs except route, which passed
immediate EOS and has no decode rate. Reuse the target-only settings for
zero. For one use the [depth-one settings](2026-12-25-nano-timings.md#depth-one-at-the-context-limit).
For two set `VLLM_CDNA2_NANO_MTP_DEPTH=2` and two speculative tokens.
Historical direct runs added `VLLM_CDNA2_NANO_MTP_DIRECT=1` to depth one.
Current builds reject this flag. Unset the extra
switches and restart at depth zero for rollback.

- 12210 at `e95c05431c0049619b4444cbc7a3f448eb7bf294` stopped after
  counting asynchronous results at consumption rather than submission.
  Exclude its rates. Later traces retain the submitted count arrays
  until synchronization. Do not count extra lookahead or terminal rows.
- 12216 at `6d8af71a9edb98928a1ce4e8057fe222fca4c445` completed zero,
  one and direct in that order. Wheel SHA-256
  `2e1fc0bfb5b2bed39dd56a0b827645571156963196115a01c3b343d7e4819c10`.
  It stopped on a terminal position check in the first depth-two audit.
- 12220 at `6079531ab560057b3f8cd7eca2bcaf6931f96073` completed two
  then the reverse sequence two, direct, one, zero. Wheel SHA-256
  `87ddc61ad237ecedad21c39ea7e2347812a7b77f2561952d2bc3f19e72a0887b`.
  The final frame started at nine on code and JSON after eight scored
  outputs. The audit checked that single lookahead against the preceding
  frame and gave it zero credit. No change to active TP1 kernels.
  Orders span jobs and wheels, so small rate differences are inconclusive.

Every arm checked short and extended tokens, scores and stops. Graph
verification additionally compared seven committed rows per short prompt
with the 12167 serial states. It checked the eight sparse KV histories,
index keys and scales, and 32 recurrent offsets, convolution and FP32 GDP
states. Both direct launches used direct publication in all 32 layers during capture.
The [CPU checks](../../tests/draft_cpu/test_nano_decode_graph.py) also
poison discarded slots before reuse.

## Warm scored results

Acceptance gives accepted/reached by position for complete nonterminal
windows. Commit is tokens per such step. Draft and target forward times are
median device milliseconds from a separate request, excluding prefill and
terminal work. They omit sampling. Decode is uninstrumented median
(min–max) excluding token one. Elapsed is median request time.

| Arm | Prompt | Acceptance | Commit | Draft ms | Target ms | Decode tok/s | Elapsed s | Peak GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| zero-1 | english | — | 1.000 | 0.00 | 66.71 | 13.112 (13.108–13.116) | 5.583 | 53.363 |
| zero-1 | code | — | 1.000 | 0.00 | 66.70 | 13.113 (13.110–13.115) | 5.701 | 53.363 |
| zero-1 | weather | — | 1.000 | 0.00 | 66.73 | 13.108 (13.107–13.110) | 5.223 | 53.363 |
| zero-1 | library | — | 1.000 | 0.00 | 66.72 | 13.105 (13.105–13.110) | 5.239 | 53.363 |
| zero-2 | english | — | 1.000 | 0.00 | 66.68 | 13.144 (13.143–13.147) | 5.475 | 53.363 |
| zero-2 | code | — | 1.000 | 0.00 | 66.68 | 13.144 (13.141–13.145) | 5.577 | 53.363 |
| zero-2 | weather | — | 1.000 | 0.00 | 66.69 | 13.143 (13.143–13.145) | 5.177 | 53.363 |
| zero-2 | library | — | 1.000 | 0.00 | 66.68 | 13.145 (13.144–13.145) | 5.189 | 53.363 |
| one-1 | english | 24/38 | 1.632 | 9.48 | 103.57 | 13.253 (13.250–13.253) | 5.645 | 54.967 |
| one-1 | code | 25/36 | 1.694 | 9.49 | 103.55 | 13.919 (13.916–13.921) | 5.550 | 54.967 |
| one-1 | weather | 21/40 | 1.525 | 9.48 | 103.51 | 12.559 (12.557–12.562) | 5.486 | 54.967 |
| one-1 | library | 25/36 | 1.694 | 9.49 | 103.58 | 13.918 (13.918–13.923) | 5.009 | 54.967 |
| one-2 | english | 24/38 | 1.632 | 10.07 | 103.58 | 13.184 (13.181–13.185) | 5.660 | 54.967 |
| one-2 | code | 25/36 | 1.694 | 10.07 | 103.55 | 13.842 (13.841–13.843) | 5.562 | 54.967 |
| one-2 | weather | 21/40 | 1.525 | 10.07 | 103.16 | 12.491 (12.490–12.493) | 5.507 | 54.967 |
| one-2 | library | 25/36 | 1.694 | 10.07 | 103.07 | 13.889 (13.888–13.890) | 4.978 | 54.967 |
| direct-1 | english | 24/38 | 1.632 | 10.09 | 103.33 | 13.189 (13.185–13.189) | 5.489 | 54.967 |
| direct-1 | code | 25/36 | 1.694 | 10.10 | 103.33 | 13.854 (13.853–13.856) | 5.365 | 54.967 |
| direct-1 | weather | 21/40 | 1.525 | 10.09 | 103.32 | 12.501 (12.501–12.504) | 5.447 | 54.967 |
| direct-1 | library | 25/36 | 1.694 | 10.09 | 103.34 | 13.853 (13.853–13.854) | 4.969 | 54.967 |
| direct-2 | english | 24/38 | 1.632 | 9.96 | 103.69 | 13.183 (13.181–13.183) | 5.570 | 54.967 |
| direct-2 | code | 25/36 | 1.694 | 9.97 | 103.65 | 13.850 (13.843–13.851) | 5.456 | 54.967 |
| direct-2 | weather | 21/40 | 1.525 | 9.97 | 103.67 | 12.494 (12.494–12.494) | 5.474 | 54.967 |
| direct-2 | library | 25/36 | 1.694 | 9.97 | 103.68 | 13.847 (13.846–13.848) | 4.995 | 54.967 |
| two-1 | english | 20/30 12/20 | 2.067 | 19.07 | 138.09 | 12.283 (12.279–12.283) | 5.852 | 54.972 |
| two-1 | code | 19/29 13/19 | 2.103 | 19.08 | 138.10 | 12.630 (12.630–12.631) | 5.814 | 54.972 |
| two-1 | weather | 18/37 7/18 | 1.676 | 19.07 | 138.09 | 10.009 (10.007–10.009) | 6.715 | 54.972 |
| two-1 | library | 19/29 13/19 | 2.103 | 19.08 | 138.02 | 12.631 (12.630–12.631) | 5.422 | 54.972 |
| two-2 | english | 20/30 12/20 | 2.067 | 20.07 | 138.15 | 12.201 (12.200–12.202) | 5.884 | 54.972 |
| two-2 | code | 19/29 13/19 | 2.103 | 20.07 | 138.17 | 12.543 (12.541–12.547) | 5.845 | 54.972 |
| two-2 | weather | 18/37 7/18 | 1.676 | 20.08 | 138.19 | 9.939 (9.938–9.939) | 6.759 | 54.972 |
| two-2 | library | 19/29 13/19 | 2.103 | 20.07 | 138.26 | 12.542 (12.542–12.543) | 5.457 | 54.972 |

## Rollback and publication

The [isolated slot test](../../src/vllm_cdna2/models/mistral5_nano/step_cost.py)
uses full-size cache geometry for 32 layers and synthetic replacement
states. It checks every incoming offset and replays ten times per sample,
seven samples per offset. Time includes selection and publication, excluding
GDP arithmetic. Logical bytes count tensor reads and writes, not HBM
counters. Each cell gives median ms (min–max).

| Arm | Bytes | Offset 0 | Offset 1 | Offset 2 |
|---|---:|---:|---:|---:|
| one-1 | 275447808 | 1.0327 (1.0318–1.0364) | 1.0330 (1.0323–1.0612) | — |
| one-2 | 275447808 | 1.0377 (1.0361–1.0681) | 1.0374 (1.0363–1.0395) | — |
| direct-1 | 166133760 | 1.1074 (1.1068–1.1105) | 1.1046 (1.1031–1.1327) | — |
| direct-2 | 166133760 | 1.0835 (1.0788–1.0961) | 1.0828 (1.0810–1.1091) | — |
| two-1 | 380436480 | 1.1300 (1.1294–1.1557) | 1.1293 (1.1292–1.1582) | 1.1298 (1.1284–1.1574) |
| two-2 | 380436480 | 1.1323 (1.1320–1.1469) | 1.1330 (1.1320–1.1600) | 1.1334 (1.1327–1.1601) |

Direct did not reduce peak allocation. English CUDA scalar/list/CPU tensor
reads per 64 delivered outputs were 631 at zero, 883 at one or direct and
715 at two in both orders. Output consumption can include a pending prior
lookahead, so use submitted count arrays to measure acceptance.

## Held-out depth comparison

Job 12248 on one MI210 used 1f8dbf4703340be61d02f42ccb2abfd16dead398,
wheel SHA256 1e9d093030b62a2251350d06df5fb0bae7ede4a685d4f084334feb4a85f7236b,
pinned image e8557794 and the same ordered target kernels. Scored TP1,
one request, prefix reuse disabled. Each fresh launch checked the short
controls. New completions were compared with target-only tokens, scores
and stops from the first launch, not an independent reference. The prose
prompt stopped immediately in all arms and supplies no decode timing.

Three warm repetitions per row, median (range). The first pair launched
target then MTP, the second MTP then target with reversed prompt order.
Depth one used the official head with batched GDP verification. Each code
and editing run accepted 26 of 35 nonterminal proposals.

| Input + output | Depth | Decode tokens/s | TTFT s | Elapsed s |
|---|---|---|---|---|
| code 26 + 64 | zero-1 | 13.115 (13.114–13.117) | 0.545 (0.544–0.545) | 5.347 (5.347–5.349) |
| edit 63 + 64 | zero-1 | 13.109 (13.106–13.113) | 1.134 (1.133–1.137) | 5.940 (5.940–5.942) |
| code 26 + 64 | one-1 | 14.209 (14.207–14.211) | 0.566 (0.566–0.567) | 5.000 (4.999–5.001) |
| edit 63 + 64 | one-1 | 14.204 (14.202–14.205) | 1.158 (1.158–1.162) | 5.594 (5.593–5.598) |
| code 26 + 64 | one-2 | 14.228 (14.224–14.229) | 0.574 (0.573–0.574) | 5.002 (5.001–5.003) |
| edit 63 + 64 | one-2 | 14.227 (14.227–14.231) | 1.167 (1.166–1.169) | 5.595 (5.594–5.597) |
| code 26 + 64 | zero-2 | 13.133 (13.133–13.134) | 0.518 (0.518–0.518) | 5.315 (5.315–5.315) |
| edit 63 + 64 | zero-2 | 13.134 (13.133–13.134) | 1.085 (1.081–1.085) | 5.881 (5.878–5.882) |
| code 26 + 64 | dynamic-1 | 5.582 (5.552–5.593) | 0.697 (0.696–0.699) | 11.984 (11.959–12.047) |
| edit 63 + 64 | dynamic-1 | 5.535 (5.527–5.540) | 1.268 (1.266–1.273) | 12.648 (12.639–12.671) |

Depth one improved decode by about 8.3% on both workloads but increased
TTFT. Peak allocated memory reached 55.01 GiB versus 53.41 GiB. The final
dynamic probe scheduled zero proposals on the loaded MTP engine. It had
zero decode replays and ran at less than half the target-only rate. This
single probe cannot qualify dynamic fallback. Use a fresh target-only
engine to roll back.

## Grouped verification offsets

12263 completed 0:0 in 27m36s on one MI210 at
5d29b14122655199da0c04150d4c2e9cf6d72f04 with wheel
ba50a77a4c5bd2645c73250ed6611135fd8fd15b03a7e5b679c847820f2a908a.
Same pinned target and depth-one graph as above. Expanding convolution
offsets and selected state slots once per metadata group **before** replay
added work outside capture. All four fresh workers passed five serial
state audits, including continuation after rejection. Route stopped early.

Three warm 64-output requests per row, median (range). Launch order
control, grouped, grouped, control. The second pair reversed the prompt order.

| Order | Prompt | Control decode t/s | Grouped decode t/s | Control elapsed s | Grouped elapsed s |
|---|---|---|---|---|---|
| 1 | code | 13.965 (13.962–13.966) | 13.887 (13.886–13.888) | 5.332 (5.326–5.334) | 5.347 (5.346–5.348) |
| 1 | english | 13.291 (13.291–13.292) | 13.223 (13.221–13.227) | 5.458 (5.457–5.459) | 5.473 (5.471–5.475) |
| 1 | library | 13.963 (13.963–13.963) | 13.889 (13.887–13.891) | 4.931 (4.930–4.932) | 4.952 (4.952–4.953) |
| 1 | weather | 12.600 (12.599–12.604) | 12.534 (12.534–12.536) | 5.405 (5.404–5.407) | 5.429 (5.428–5.431) |
| 2 | code | 13.902 (13.898–13.903) | 13.850 (13.849–13.851) | 5.448 (5.446–5.453) | 5.574 (5.572–5.575) |
| 2 | english | 13.232 (13.230–13.235) | 13.190 (13.186–13.196) | 5.557 (5.556–5.560) | 5.672 (5.666–5.672) |
| 2 | library | 13.899 (13.898–13.901) | 13.850 (13.848–13.851) | 4.980 (4.980–4.982) | 5.028 (5.027–5.030) |
| 2 | weather | 12.542 (12.542–12.544) | 12.498 (12.497–12.499) | 5.459 (5.456–5.459) | 5.509 (5.508–5.509) |

All eight decode medians regressed by 0.3–0.6%. Elapsed increased by
15–126 ms, including TTFT. Retire the pre-replay path and unset
`VLLM_CDNA2_NANO_MTP_GROUP_SLOTS`.

## Capture-stream slot expansion

Job 12296 completed 0:0 in 29m02s on one MI210 at
`2a6ef6bb3da9ceae0d72a0c5da506b2243b83467`. Image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `cf8272ab1a5bd9c180389a4c100918767e20ba52be26059cc76b8b4a3bf97d20`.
All arms used fixed depth one. Both candidates shared four groups across
32 recurrent layers during capture. Both controls observed no expansion.
All four arms passed short and warm parity, serial state checks and the
one-token route stop. Replay and head calls matched; code and library
used 38 calls each, English 39 and weather 42. Peak allocation was
54.967 GiB in both modes. Three warm trials per case; median (range).
The reverse pair ran candidate first and reversed prompt order.

| Order | Case | Control tokens/s | Candidate tokens/s | Change | TTFT (ms), control / candidate | Elapsed (s), control / candidate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| forward | code | 13.872 (13.872–13.873) | 13.919 (13.916–13.921) | +0.336% | 927.155 (925.796–929.644) / 915.355 (915.295–917.239) | 5.469 (5.467–5.471) / 5.443 (5.441–5.443) |
| forward | english | 13.209 (13.202–13.210) | 13.251 (13.249–13.251) | +0.318% | 807.241 (806.851–809.316) / 801.362 (800.846–802.185) | 5.578 (5.577–5.579) / 5.556 (5.555–5.557) |
| forward | library | 13.869 (13.866–13.875) | 13.915 (13.913–13.915) | +0.327% | 452.622 (451.893–452.976) / 447.331 (447.165–447.893) | 4.995 (4.993–4.996) / 4.975 (4.975–4.975) |
| forward | weather | 12.517 (12.516–12.518) | 12.554 (12.554–12.556) | +0.297% | 438.417 (438.075–439.072) / 434.240 (433.738–434.356) | 5.471 (5.471–5.473) / 5.452 (5.452–5.453) |
| reverse | code | 13.864 (13.860–13.865) | 13.850 (13.850–13.850) | -0.098% | 927.591 (927.317–928.390) / 1033.891 (1031.601–1034.794) | 5.472 (5.472–5.473) / 5.583 (5.580–5.584) |
| reverse | english | 13.198 (13.197–13.201) | 13.191 (13.189–13.192) | -0.054% | 807.222 (805.188–808.544) / 900.753 (900.027–900.806) | 5.581 (5.579–5.581) / 5.677 (5.676–5.678) |
| reverse | library | 13.865 (13.862–13.865) | 13.849 (13.848–13.852) | -0.116% | 454.767 (454.491–454.920) / 485.138 (484.283–485.220) | 4.999 (4.999–4.999) / 5.034 (5.032–5.034) |
| reverse | weather | 12.512 (12.509–12.513) | 12.499 (12.499–12.500) | -0.099% | 441.685 (441.427–442.657) / 472.190 (471.930–473.307) | 5.477 (5.477–5.478) / 5.512 (5.512–5.514) |

Forward decode improved 0.30–0.34%, but reverse decode fell 0.05–0.12%
and TTFT increased by 30–106 ms in reverse. Retire the option because the
benefit did not repeat. Unset `VLLM_CDNA2_NANO_MTP_CAPTURE_SLOTS` for
the per-layer control used in the final arm. Keep rotating dirty-slot
checks on that retained path for both verification widths.
