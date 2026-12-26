# Matched Nano concurrency on MI210, 26 December

Job 12297 completed 0:0 in 34m34s on one MI210 at
`59faeff79b35bdc416f3f1cf295498689574fcf6` for [#60](https://github.com/n1024829/vllm-mi250/issues/60).
Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `3953c9facbc5e07494fb5285daba62a696c42d1a065b52b8efee456e712607e5`.
Nano revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`, ordered TP1
target only, 4096-token limit, 512-token chunk budget, prefix cache off.
These short requests measure throughput. [Full-context capacity](2026-12-25-nano-concurrency.md#capacity-diagnostic--25-december-utc)
remains a separate gate.

Four-slot workers set `VLLM_CDNA2_NANO_C4_EAGER=1`. Graph workers also
set `VLLM_CDNA2_NANO_GRAPH_4K=1` and `VLLM_CDNA2_NANO_C4_GRAPH=1`.
Fresh workers ran eager then graph, then graph then eager with reversed
request and concurrency order. Each level passed short and warm checks
before three scored bursts. Across 42 measured bursts, all 93 requests
matched the controls for tokens, scores and stop reason. Every graph burst
at one and four users replayed 63 decode steps. Two users always fell
back to eager. Eager workers had zero replays.

Median (minimum–maximum) over bursts for aggregate throughput including
prefill; individual TTFT and decode statistics pool all users at that
level. Peak is the maximum allocated GPU memory reported by the worker.

| Arm | Users | Aggregate output t/s | Per-user decode t/s | TTFT s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| forward-eager4 | 1 | 5.965 (5.944–5.966) | 6.373 (6.351–6.375) | 0.846 (0.845–0.848) | 54.165 |
| forward-eager4 | 2 | 6.710 (6.708–6.713) | 3.628 (3.627–3.630) | 1.712 (1.711–1.712) | 54.165 |
| forward-eager4 | 4 | 7.556 (7.555–7.558) | 1.991 (1.991–1.992) | 2.238 (2.237–2.240) | 54.165 |
| forward-graph4 | 1 | 11.623 (11.621–11.629) | 13.105 (13.104–13.107) | 0.699 (0.697–0.700) | 54.321 |
| forward-graph4 | 2 | 6.695 (6.682–6.697) | 3.620 (3.614–3.621) | 1.717 (1.715–1.721) | 54.321 |
| forward-graph4 | 4 | 14.145 (14.144–14.145) | 3.856 (3.856–3.857) | 1.762 (1.761–1.763) | 54.321 |
| reverse-graph4 | 1 | 11.620 (11.618–11.624) | 13.096 (13.094–13.097) | 0.697 (0.696–0.697) | 54.321 |
| reverse-graph4 | 2 | 6.699 (6.686–6.701) | 3.623 (3.616–3.623) | 1.719 (1.714–1.720) | 54.321 |
| reverse-graph4 | 4 | 14.119 (14.116–14.121) | 3.849 (3.849–3.849) | 1.764 (1.763–1.766) | 54.321 |
| reverse-eager4 | 1 | 5.990 (5.986–5.990) | 6.400 (6.395–6.401) | 0.841 (0.841–0.841) | 54.165 |
| reverse-eager4 | 2 | 6.751 (6.747–6.751) | 3.650 (3.648–3.651) | 1.702 (1.702–1.702) | 54.165 |
| reverse-eager4 | 4 | 7.600 (7.587–7.603) | 2.002 (1.999–2.003) | 2.224 (2.222–2.227) | 54.165 |
| rollback2 | 1 | 5.980 (5.977–5.989) | 6.390 (6.387–6.401) | 0.843 (0.843–0.844) | 54.161 |
| rollback2 | 2 | 6.738 (6.736–6.739) | 3.644 (3.643–3.644) | 1.708 (1.708–1.708) | 54.161 |

At four users graph replay increased aggregate throughput by 87.2% forward
and 85.8% reverse. At one user the corresponding gains were 94.9% and
94.0%. At two users throughput fell by 0.2% and 0.8% with the graph flags
set despite eager dispatch. Peak allocated memory increased by 0.156 GiB.
The final worker disabled both four-slot flags and graph replay, restored
two slots, and passed all six rollback bursts. Retain opt-in admission.

## Integrated comparison · 26 December

Job 12338 completed 0:0 in 00:36:34 at `10a8f76134aec349a26d37d2e4d93a0673c15ee9` on one MI210.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel `ecee60c60c2ac8728d21e0445dd42429a91d354d41a5eef351abba4a442622cb`.
The protocol and reference prompts match job 12297. All five workers
passed parity and dispatch checks, including two-slot eager rollback.
Use the same median, range and peak conventions as above.

| Arm | Users | Aggregate output t/s | Per-user decode t/s | TTFT s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| forward-eager4 | 1 | 4.833 (4.765–4.859) | 5.165 (5.095–5.195) | 1.045 (1.044–1.065) | 54.165 |
| forward-eager4 | 2 | 5.394 (5.392–5.398) | 2.921 (2.919–2.922) | 2.157 (2.150–2.158) | 54.165 |
| forward-eager4 | 4 | 6.106 (6.100–6.130) | 1.609 (1.607–1.615) | 2.763 (2.761–2.774) | 54.165 |
| forward-graph4 | 1 | 11.438 (11.429–11.440) | 13.078 (13.074–13.080) | 0.778 (0.778–0.781) | 54.321 |
| forward-graph4 | 2 | 5.456 (5.426–5.457) | 2.954 (2.937–2.955) | 2.136 (2.130–2.140) | 54.321 |
| forward-graph4 | 4 | 13.827 (13.823–13.827) | 3.852 (3.851–3.852) | 2.160 (2.160–2.162) | 54.321 |
| reverse-graph4 | 1 | 11.670 (11.667–11.671) | 13.198 (13.197–13.199) | 0.711 (0.710–0.712) | 54.321 |
| reverse-graph4 | 2 | 6.594 (6.582–6.594) | 3.565 (3.559–3.566) | 1.745 (1.740–1.745) | 54.321 |
| reverse-graph4 | 4 | 14.109 (14.107–14.109) | 3.850 (3.850–3.851) | 1.784 (1.783–1.785) | 54.321 |
| reverse-eager4 | 1 | 5.885 (5.881–5.885) | 6.287 (6.285–6.289) | 0.857 (0.854–0.858) | 54.165 |
| reverse-eager4 | 2 | 6.639 (6.628–6.641) | 3.588 (3.585–3.590) | 1.729 (1.715–1.735) | 54.165 |
| reverse-eager4 | 4 | 7.497 (7.479–7.507) | 1.974 (1.970–1.977) | 2.240 (2.236–2.242) | 54.165 |
| rollback2 | 1 | 5.257 (5.223–5.272) | 5.617 (5.581–5.636) | 0.960 (0.959–0.967) | 54.161 |
| rollback2 | 2 | 5.903 (5.900–6.207) | 3.194 (3.193–3.377) | 1.963 (1.963–1.967) | 54.161 |

Four-user graph throughput exceeded eager by 126.43% forward and 88.20%
reverse. Eager throughput increased 22.77% between launches, compared with
2.04% for graph replay. Relative to 12297 the four-user graph medians fell
2.25% forward and 0.07% reverse. The forward eager median fell 19.19%,
while the reverse eager median fell 1.36%. The larger forward gain reflects
a slower baseline. The cause of the launch variation remains unresolved.

At one user the graph gains were 136.67% and 98.29%. At two users both
modes ran eager (+1.15% and −0.68%). Graph workers replayed 63 steps per
burst at one and four users. All 93 scored requests across 42 bursts
passed, including six two-slot rollback bursts. Keep four slots opt-in.
See [full-context capacity](2026-12-26-nano-full-capacity.md) for the
separate long-prefill workload. Job 12350 repeats state, cancellation,
refill and mixed-length checks on this revision.

## Four-slot state and refill repeat

Job 12350 completed 0:0 in 16m28s on one MI210 at
`10a8f76134aec349a26d37d2e4d93a0673c15ee9`.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `b26cb736b62e587767206bd6f99315525eb1ab6858e7f03f0e97cdf8fe0209de`.

Use TP1 with speculation off, scalar index, ordered target and
`VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1`,
`VLLM_CDNA2_NANO_C4_EAGER=1`, `VLLM_CDNA2_NANO_C4_GRAPH=1`
and `VLLM_CDNA2_NANO_PREFILL_4K=0`. Both prompt orders matched solo
state and greedy controls. Each cancelled three requests and completed
all four after refill. Mixed lengths included a 4,088 + 8 boundary.
Each order recorded 62 warmup replays and 63 per measured burst.

Median (range) across three bursts of four 64-token outputs per order.
Per-user columns pool 12 requests per order.

| Order | Aggregate tokens/s | Per-user decode tokens/s | TTFT s |
| --- | ---: | ---: | ---: |
| Forward | 13.9438 (13.9381–13.9454) | 3.8597 (3.8585–3.8600) | 2.0367 (2.0359–2.0392) |
| Reverse | 13.9210 (13.9078–13.9223) | 3.8490 (3.8470–3.8496) | 2.0224 (2.0217–2.0306) |

Peak allocation was 54.321 GiB with 664 committed blocks in both orders.
For two-slot eager rollback clear both C4 flags and disable the 4K graph,
as tested in job 12338. The integration at `eddb451` added prefill
measurement tools and startup checks outside this execution path.

Job 12357 at `eddb4515c632ded73143d15ca6a3ae6a9ebb1c14` completed
0:0 in 11m33s with the pinned image above. Ruff, formatting, wheel build,
1,121 CPU, 548 draft CPU and 366 runtime CPU tests passed.
Wheel SHA-256 `7402bfdb7d0213bf437ad03ffae855af316834579415263523301b28b086a57e`.

## Four-slot repeat after vocabulary integration

Job 12390 completed in 16m26s with exit 0:0 on one MI210 at
`fd54d12e0b7c3c109028366ac733b22fbbbbc620`. The pinned image was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and the GPU wheel was
`68bc8b29f4562cd4f4d0bb8f774507ddc07b4e3832a947529df56a415a284ca5`.
Job 12387 passed Ruff, wheel build and 1,140 CPU, 566 draft CPU and
370 runtime CPU tests after job 12382 was killed.

The repeat used the TP1 flags and workload of 12350 with the vocabulary
cache off. Each order matched solo outputs and post-step cache state,
cancelled three requests and completed all four after refill. The state
check sampled the final hidden row and layer caches after the graph call
without route fingerprints. Both workers recorded 62 warmup replays
and 63 per measured burst, with 664 committed blocks and 54.321 GiB peak.

Medians (range) cover three measured bursts per order and 12 individual
requests per order for decode and TTFT.

| Order | Aggregate tokens/s | Per-user decode tokens/s | TTFT s |
| --- | ---: | ---: | ---: |
| Forward | 14.1516 (14.1501–14.1532) | 3.8581 (3.8575–3.8582) | 1.7600 (1.7587–1.7607) |
| Reverse | 14.0862 (14.0820–14.0891) | 3.8968 (3.8954–3.8983) | 2.0065 (2.0063–2.0090) |

Clear both C4 flags and the 4K graph flag and restart with two sequences
for eager rollback. This repeat predates #83 and covers neither finalist
kernels nor forced eviction or graph bucket boundary stress.
