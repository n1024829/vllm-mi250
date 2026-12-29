# Nano ordered 4K prefill default on MI210 · 28 December 2026

**Job 12541 passed.** Leaving the kernel selector unset cut median time
to first token by 45.66–47.80% and whole-request time by 36.64–45.70%
across eight inputs and both launch orders. At 4,088 tokens the default
saved about 22 seconds in either order. The standard reviewer returned
`accept` with no warnings. An independent offline review of all four
arms reproduced the same report.

Decode medians changed by +0.036% to +0.443%. Treat this as effectively
flat. The [earlier explicit selection](2026-12-28-nano-prefill-comparison.md)
showed small changes in both directions and its original verdict stands.
Both orders here passed the [predeclared follow-up checks](2026-12-28-nano-prefill-comparison.md#follow-up-decision-and-validation-plan)
for latency, decode, memory and parity.

## Scope and rollback

Use the combined implementation by default on the eligible ordered 4K
path in this branch. Leave the kernel selector unset. To roll back, set
`VLLM_CDNA2_NANO_PREFILL_KERNEL=off` before starting a fresh process.
Both controls exercised this rollback. The model and graph settings
remain separately enabled. This test covers one request at TP1. Four
simultaneous requests, longer contexts and fusion combinations require
separate evidence. The [integrated follow-up](2026-12-28-nano-prefill-integrated.md)
checked recurrent state and register spills on the updated branch.

## Reproduction and verification

- Commit `5f62c4f507f5b0c0d7b3207d2ff140b33e53a0b7` on
  `dev/nano-prefill-tiles`. Job duration was 43 min 15 s. Each MI210
  (gfx90a) ran one matched order in fresh processes. Device one ran
  rollback then default, device two ran default then rollback. The two
  orders ran concurrently and shared host resources.
- Set `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1` and
  `VLLM_CDNA2_NANO_PREFILL_4K=1`. Use scalar indexing, 512-token
  chunks and the standard packed expert layout. Disable prefix reuse,
  speculation and both decode fusions.
- The private launcher used `scripts.nano_prefill_compare.run_arm` with
  the selector removed from the default arms after environment setup.
  During the 512-token parity check both defaults executed 224 tiled
  and 72 original projections plus 28 W1 and 28 W2 streamed launches.
  Both rollbacks executed 296 original projections and 56 original
  expert launches. The counters were removed before timing.
- The reviewer checked identities, routing, graph replay, token IDs,
  stop conditions and the 0.10 nat selected-score limit. The earlier
  study and this run used the same reference model revision
  `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
- PyTorch `2.13.0+rocm10.1.0`, HIP `7.16.26385`, Triton `3.8.0`,
  vLLM `0.35.0+rocm101`. Pinned SIF SHA-256
  `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Peak allocation was 58,238,894,592 bytes in every arm. Maximum selected-token error was 0.057492 nat. Wheel SHA-256 `67617fa88271f161bc5d6c8e1941691490ba1c294613a6f2fb68d40bc317e07c`, kit manifest `efa84bd7042bc232dfa604cc7fb4509e8fd409aaee5ecde43fbb262360895f82`.

## Measurements

Each cell gives the median and minimum–maximum over three warm trials,
excluding first use. Compare the two columns with the same order number.
Each order has its own matched control. Prompt lengths are in tokens.
The two 3,968-token inputs each generate 128 tokens. The shorter prompts
and the 4,088-token input each generate eight.

### Time to first token in seconds

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 5.799 (5.796–5.820) | 3.043 (3.039–3.046) | 3.051 (3.048–3.053) | 5.787 (5.781–5.788) |
| p512 | 5.821 (5.818–5.822) | 3.039 (3.036–3.046) | 3.057 (3.049–3.059) | 5.792 (5.791–5.792) |
| p513 | 5.899 (5.894–5.902) | 3.131 (3.131–3.133) | 3.141 (3.136–3.145) | 5.884 (5.883–5.884) |
| p2048 | 23.729 (23.729–23.730) | 12.599 (12.596–12.610) | 12.654 (12.651–12.666) | 23.764 (23.684–23.806) |
| p2049 | 23.841 (23.819–23.848) | 12.701 (12.700–12.711) | 12.747 (12.741–12.751) | 23.920 (23.809–24.001) |
| boundary-4088 | 47.882 (47.807–47.937) | 25.760 (25.755–25.797) | 25.879 (25.870–25.890) | 47.624 (47.609–47.630) |
| repeat-3968 | 46.312 (46.308–46.333) | 25.015 (25.013–25.020) | 25.110 (25.107–25.126) | 46.212 (46.198–46.227) |
| natural-3968 | 46.943 (46.942–46.951) | 25.029 (25.016–25.045) | 25.141 (25.127–25.148) | 46.645 (46.640–46.646) |

### Prompt tokens per second

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 88.113 (87.805–88.171) | 167.923 (167.788–168.153) | 167.500 (167.381–167.658) | 88.305 (88.285–88.400) |
| p512 | 87.957 (87.935–88.008) | 168.487 (168.096–168.627) | 167.490 (167.390–167.951) | 88.392 (88.390–88.412) |
| p513 | 86.957 (86.915–87.036) | 163.828 (163.735–163.867) | 163.301 (163.139–163.564) | 87.183 (87.181–87.196) |
| p2048 | 86.306 (86.304–86.308) | 162.547 (162.406–162.589) | 161.852 (161.695–161.890) | 86.182 (86.030–86.473) |
| p2049 | 85.944 (85.919–86.023) | 161.329 (161.201–161.339) | 160.742 (160.699–160.822) | 85.661 (85.373–86.059) |
| boundary-4088 | 85.377 (85.279–85.511) | 158.698 (158.469–158.728) | 157.963 (157.898–158.020) | 85.840 (85.828–85.866) |
| repeat-3968 | 85.679 (85.642–85.687) | 158.625 (158.596–158.637) | 158.023 (157.925–158.042) | 85.865 (85.838–85.891) |
| natural-3968 | 84.529 (84.513–84.529) | 158.538 (158.434–158.620) | 157.830 (157.784–157.916) | 85.068 (85.066–85.077) |

### Decode tokens per second

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 11.303 (11.295–11.307) | 11.342 (11.339–11.348) | 11.362 (11.362–11.364) | 11.342 (11.339–11.349) |
| p512 | 11.303 (11.299–11.305) | 11.347 (11.342–11.353) | 11.357 (11.353–11.359) | 11.343 (11.342–11.345) |
| p513 | 11.296 (11.295–11.306) | 11.342 (11.341–11.350) | 11.359 (11.354–11.362) | 11.336 (11.332–11.343) |
| p2048 | 11.147 (11.144–11.152) | 11.187 (11.187–11.193) | 11.197 (11.185–11.200) | 11.161 (11.115–11.177) |
| p2049 | 11.179 (11.154–11.186) | 11.199 (11.193–11.200) | 11.194 (11.192–11.194) | 11.144 (11.129–11.185) |
| boundary-4088 | 11.171 (11.165–11.175) | 11.189 (11.186–11.194) | 11.199 (11.188–11.206) | 11.173 (11.169–11.183) |
| repeat-3968 | 11.134 (11.133–11.137) | 11.149 (11.149–11.152) | 11.172 (11.165–11.174) | 11.168 (11.148–11.169) |
| natural-3968 | 11.129 (11.129–11.136) | 11.157 (11.155–11.158) | 11.168 (11.167–11.172) | 11.149 (11.148–11.152) |

### Request duration in seconds

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 6.419 (6.415–6.440) | 3.660 (3.656–3.662) | 3.667 (3.664–3.669) | 6.404 (6.398–6.405) |
| p512 | 6.440 (6.437–6.442) | 3.656 (3.654–3.663) | 3.673 (3.665–3.675) | 6.410 (6.408–6.410) |
| p513 | 6.519 (6.513–6.522) | 3.749 (3.747–3.750) | 3.758 (3.753–3.761) | 6.502 (6.500–6.502) |
| p2048 | 24.358 (24.357–24.358) | 13.225 (13.222–13.236) | 13.279 (13.277–13.291) | 24.391 (24.310–24.435) |
| p2049 | 24.467 (24.447–24.474) | 13.326 (13.325–13.336) | 13.373 (13.366–13.376) | 24.549 (24.435–24.629) |
| boundary-4088 | 48.509 (48.434–48.563) | 26.385 (26.380–26.422) | 26.504 (26.496–26.515) | 48.250 (48.235–48.257) |
| repeat-3968 | 57.716 (57.715–57.740) | 36.406 (36.402–36.411) | 36.485 (36.475–36.492) | 57.584 (57.569–57.618) |
| natural-3968 | 58.354 (58.347–58.363) | 36.412 (36.401–36.427) | 36.514 (36.499–36.516) | 58.036 (58.028–58.038) |
