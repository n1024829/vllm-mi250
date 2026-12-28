# Nano integrated prefill and rollback on MI210 · 28 December 2026

**Job 12563 passed in 50 min 1 s.** At 4,088 tokens the faster default
saved about 22 seconds to the first token in each order. With natural
3,968-token inputs and 128 generated tokens, total time fell from
58.24 to 36.31 seconds and from 58.52 to 36.41 seconds. Across eight
workloads in two orders, median first-token latency fell 45.96–47.75%
and total request time fell 37.02–45.75%. Median decode throughput
changed by +0.110% to +0.931%. Treat decode as effectively unchanged.

The standard reviewer returned `accept` with no warnings. Offline review
reproduced the report. The [prospective checks](2026-12-28-nano-prefill-comparison.md#follow-up-decision-and-validation-plan)
also passed. These results support the combined default on the eligible
single-request 4K path. They do not measure multiple users, longer
contexts, fusion or offload.

## State checks before timing

A private launcher extended the [default and rollback procedure](2026-12-28-nano-prefill-default.md)
with two extra short prompts and observations during boundary checks.
For 16 and 17 tokens, use the same repeated prompt builder with eight
generated tokens and clear the caches and graph before the normal
matrix. Compare the 512-token, 4,088-token and both 3,968-token cases
during their untimed boundary runs. The long inputs each use seven
512-row chunks followed by 504 or 384 rows.

During prefill, hash multi-row block outputs and expert IDs in order.
Also hash the trailing convolution history and final recurrent state
returned by each observed GDP window. Include layer, dtype and shape
in each stream of tensor bytes. Compare each pair before timing, then
recheck all four processes offline. The table counts observed tensors
per process. The 16-token case uses serial windows. The counts include
any observed one-row recurrent calls outside graph capture.

| Input | Residuals | Expert ID tensors | History tensors | State tensors |
| --- | ---: | ---: | ---: | ---: |
| 16 | 44 | 28 | 544 | 544 |
| 17 | 44 | 28 | 32 | 32 |
| 512 | 44 | 28 | 32 | 32 |
| 4,088 | 352 | 224 | 256 | 256 |
| 3,968 repeated | 352 | 224 | 256 | 256 |
| 3,968 natural | 352 | 224 | 256 | 256 |

All four processes produced identical digests, token IDs, stops and
selected scores on all six probes. The separate sealed reference
comparison retained its 0.10 nat limit. Measurements exclude these
probes and their device-to-host copies.

## Dispatch and resources

On the 512-row parity input each default process used 224 tiled
projections, 72 original projections and 28 streamed calls each for
W1 and W2. Each rollback used 296 original projections and 56 original
expert calls. Triton reported zero spills across all 13 observed
specializations per process. Reported register counts were 30 for
the original projection, 54 for the tiled projection, 42 for the
original expert kernel and 84 for the streamed expert kernel. These
are runtime compiler metadata from the launches. No hardware traffic
measurements were taken. All instrumentation was removed before timing.

## Run identity

- Tested `e2b8034e56840e38c814af173e7fde1abc33a34f` including main
  through `d630468`. The new offload flag was unset. Use an unset
  `VLLM_CDNA2_NANO_PREFILL_KERNEL` for the default and `off` for
  rollback in a fresh process. The offload path keeps its own control.
- Two MI210s (gfx90a), one TP1 order per device, running concurrently.
  Use the [same flags and software](2026-12-28-nano-prefill-default.md#reproduction-and-verification)
  as job 12541. Ordered 4K graph, scalar index, 512-token prompt chunks,
  prefix caching, speculation and both fusions disabled.
- Model revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
  Pinned SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Peak allocation was 58,238,894,592 bytes in every arm. Maximum selected-token error was 0.057492 nat. Wheel SHA-256 `39cae14f38bb9eec641deb1f6871738a9c7dc0adb49ad407081f3ce02d2b5f8b`, kit manifest `ef2422d8d7d455f22cff80bb4250ec14bea84324b8112248b68513b1a790b01e`.

## Measurements

Each cell gives the median and minimum–maximum over three warm trials.
Columns follow launch order on each device. Compare rollback 1 with
default 1 and default 2 with rollback 2. First use is excluded. Each
3,968-token case generates 128 tokens. Other cases generate eight.

### Time to first token in seconds

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 5.818 (5.810–5.828) | 3.047 (3.047–3.050) | 3.039 (3.039–3.042) | 5.804 (5.789–5.806) |
| p512 | 5.827 (5.822–5.828) | 3.045 (3.042–3.056) | 3.039 (3.036–3.040) | 5.799 (5.794–5.801) |
| p513 | 5.916 (5.909–5.935) | 3.135 (3.132–3.142) | 3.136 (3.124–3.137) | 5.899 (5.899–5.907) |
| p2048 | 23.733 (23.730–23.733) | 12.592 (12.588–12.605) | 12.615 (12.604–12.640) | 23.654 (23.647–23.659) |
| p2049 | 23.841 (23.811–23.842) | 12.703 (12.694–12.707) | 12.719 (12.704–12.728) | 23.754 (23.753–23.756) |
| boundary-4088 | 47.895 (47.888–47.914) | 25.784 (25.777–25.795) | 25.809 (25.798–25.821) | 47.790 (47.776–47.795) |
| repeat-3968 | 46.432 (46.409–46.481) | 25.022 (24.996–25.029) | 25.077 (25.058–25.091) | 46.407 (46.382–46.491) |
| natural-3968 | 46.883 (46.878–46.888) | 25.006 (24.991–25.019) | 25.068 (25.066–25.090) | 47.107 (47.096–47.123) |

### Prompt tokens per second

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 87.835 (87.678–87.948) | 167.703 (167.540–167.717) | 168.136 (167.977–168.175) | 88.040 (88.018–88.265) |
| p512 | 87.865 (87.859–87.942) | 168.151 (167.557–168.290) | 168.470 (168.399–168.633) | 88.297 (88.262–88.373) |
| p513 | 86.719 (86.435–86.819) | 163.617 (163.253–163.803) | 163.559 (163.549–164.234) | 86.965 (86.852–86.965) |
| p2048 | 86.294 (86.293–86.304) | 162.639 (162.481–162.690) | 162.341 (162.025–162.490) | 86.582 (86.564–86.606) |
| p2049 | 85.946 (85.939–86.054) | 161.306 (161.246–161.415) | 161.101 (160.982–161.291) | 86.258 (86.252–86.264) |
| boundary-4088 | 85.353 (85.319–85.366) | 158.551 (158.481–158.590) | 158.392 (158.319–158.463) | 85.540 (85.532–85.566) |
| repeat-3968 | 85.458 (85.368–85.501) | 158.580 (158.538–158.747) | 158.234 (158.147–158.351) | 85.504 (85.349–85.550) |
| natural-3968 | 84.637 (84.628–84.646) | 158.684 (158.599–158.774) | 158.291 (158.154–158.303) | 84.233 (84.205–84.253) |

### Decode tokens per second

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 11.345 (11.345–11.348) | 11.406 (11.404–11.411) | 11.462 (11.460–11.462) | 11.370 (11.369–11.370) |
| p512 | 11.354 (11.347–11.363) | 11.412 (11.409–11.420) | 11.456 (11.452–11.464) | 11.368 (11.367–11.372) |
| p513 | 11.348 (11.343–11.350) | 11.410 (11.407–11.412) | 11.457 (11.456–11.458) | 11.351 (11.348–11.354) |
| p2048 | 11.208 (11.196–11.211) | 11.256 (11.252–11.263) | 11.283 (11.271–11.287) | 11.191 (11.188–11.192) |
| p2049 | 11.205 (11.180–11.214) | 11.260 (11.259–11.264) | 11.275 (11.275–11.277) | 11.196 (11.188–11.200) |
| boundary-4088 | 11.206 (11.183–11.212) | 11.218 (11.217–11.222) | 11.221 (11.204–11.222) | 11.173 (11.170–11.181) |
| repeat-3968 | 11.179 (11.177–11.182) | 11.236 (11.234–11.237) | 11.195 (11.194–11.195) | 11.142 (11.115–11.147) |
| natural-3968 | 11.180 (11.179–11.181) | 11.232 (11.227–11.232) | 11.191 (11.190–11.194) | 11.139 (11.109–11.141) |

### Request duration in seconds

| Prompt | Rollback 1 | Default 1 | Default 2 | Rollback 2 |
| --- | --- | --- | --- | --- |
| p511 | 6.435 (6.427–6.445) | 3.661 (3.661–3.664) | 3.650 (3.649–3.653) | 6.420 (6.405–6.421) |
| p512 | 6.444 (6.439–6.444) | 3.658 (3.656–3.669) | 3.650 (3.647–3.652) | 6.415 (6.409–6.417) |
| p513 | 6.532 (6.526–6.552) | 3.749 (3.745–3.756) | 3.748 (3.735–3.748) | 6.516 (6.515–6.524) |
| p2048 | 24.357 (24.355–24.358) | 13.214 (13.210–13.227) | 13.236 (13.224–13.261) | 24.280 (24.273–24.284) |
| p2049 | 24.465 (24.435–24.469) | 13.324 (13.316–13.329) | 13.340 (13.325–13.349) | 24.380 (24.378–24.381) |
| boundary-4088 | 48.519 (48.513–48.540) | 26.407 (26.401–26.419) | 26.434 (26.422–26.445) | 48.417 (48.402–48.421) |
| repeat-3968 | 57.794 (57.770–57.838) | 36.327 (36.299–36.331) | 36.421 (36.403–36.435) | 57.833 (57.775–57.890) |
| natural-3968 | 58.243 (58.236–58.247) | 36.312 (36.304–36.326) | 36.414 (36.414–36.439) | 58.523 (58.497–58.539) |
