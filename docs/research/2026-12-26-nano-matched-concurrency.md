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
