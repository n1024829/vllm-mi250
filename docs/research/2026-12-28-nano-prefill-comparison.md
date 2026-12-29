# Nano time to first token on MI210 · 28 December 2026

[Issue #112](https://github.com/n1024829/vllm-mi250/issues/112) under
[#97](https://github.com/n1024829/vllm-mi250/issues/97) covers the BF16
projection comparison. Job 12516 finished in 87 min 47 s with exit 0.
At 4,088 tokens, wide projections reduced time to first token from about
48 s to 34 s. Adding the packed expert stream reached 25.86 s in both
orders. The two comparisons ran on different MI210s. Each has its own
matched control. There was no expert-only full-model arm.

**Initial decision for job 12516** · Keep both configurations opt-in.
The [subsequent default test](2026-12-28-nano-prefill-default.md) passed
with the combined configuration. Both original offline reviews passed
correctness and returned `retain-default` because the reviewer flags any
decrease in median decode speed. Only the combined configuration had
lower decode medians in both orders on the same inputs (2,048 and 2,049).
Repeat with longer decode samples before making a serving decision.
The fusion settings differ from the fused comparison in
[the profiling study](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md).
The two effects cannot be added.

## What ran

- Tested `bd8a99c12b549d6ad42fa3ba69cefe0c6fe07af2` on
  `dev/nano-prefill-tiles`. TP1, one request, 4K ordered graph,
  512-token chunks, scalar index, prefix reuse, speculation and fusion
  disabled. Each arm used one MI210 gfx90a. PyTorch 2.13.0+rocm10.1.0,
  HIP 7.16.26385, Triton 3.8.0 and vLLM 0.35.0+rocm101.
- Model revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
  Pinned SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- A private launcher used the `scripts.nano_prefill_compare` runner and
  reviewer. It set `VLLM_CDNA2_NANO_PREFILL_KERNEL` separately in
  each fresh process. Controls and final rollback used `off`.
  `wide16` tiles 16 tokens for BF16 projections with at least 128 outputs
  when the input has more than 16 rows. `wide16_expert128` adds the
  128-column packed expert stream. Panels stayed unchanged.
- Launch counts during the 512-token parity check verified 224 tiled
  and 72 original projections in each candidate. Both controls used all
  296 original projections. The combined candidate streamed 28 W1 and
  28 W2 projections. The other arms used 56 original expert launches.
  The launcher removed the checks before timing.
- The reviewer checked repeated clean passes, routes on sealed inputs,
  token IDs, stop conditions, score bounds and graph dispatch. Each
  independent review reproduced the on-device review JSON. These
  comparisons do not verify every intermediate recurrent state or
  measure runtime spills. See the [isolated screens](2026-12-27-nano-tile-results.md)
  and [offline compilation](2026-12-27-nano-prefill-tiles.md).
- Each cell gives the median and minimum–maximum over three warm trials,
  excluding first use. Columns follow execution order.

## Measurements

### `wide16`

First-token latency fell by 27.95–29.53% across the 16 paired medians. Decode throughput changes ranged from -0.113% to +0.917%. The reviewer returned `retain-default`. The following prompts had lower decode medians in both orders.

None.

Peak allocation was 58,238,894,592 bytes in every arm. Maximum selected-token error was 0.057492 nat. Wheel SHA-256 `a715e776190c4c530d7185be619613264a2fb6976fe977ccc2e4ea0c8743922a`, kit manifest `0dfdaa280e6d7202842a14de1f86d1717dcb81bc5e64319d7796fa9320322b4c`.

#### Time to first token in seconds

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 5.823 (5.819–5.841) | 4.103 (4.101–4.116) | 4.112 (4.108–4.122) | 5.815 (5.804–5.818) |
| p512 | 5.833 (5.832–5.833) | 4.115 (4.114–4.117) | 4.127 (4.120–4.130) | 5.818 (5.814–5.819) |
| p513 | 5.925 (5.919–5.931) | 4.197 (4.192–4.209) | 4.208 (4.205–4.212) | 5.903 (5.900–5.908) |
| p2048 | 23.745 (23.744–23.759) | 16.849 (16.840–16.855) | 16.872 (16.866–16.872) | 23.702 (23.684–23.709) |
| p2049 | 23.883 (23.864–23.924) | 16.952 (16.952–16.964) | 16.961 (16.957–16.976) | 23.804 (23.799–23.820) |
| boundary-4088 | 48.119 (48.105–48.157) | 34.219 (34.202–34.219) | 34.286 (34.279–34.291) | 47.822 (47.788–47.851) |
| repeat-3968 | 46.510 (46.495–46.526) | 33.211 (33.198–33.234) | 33.248 (33.247–33.252) | 46.338 (46.318–46.405) |
| natural-3968 | 46.976 (46.954–46.993) | 33.650 (33.649–33.695) | 33.744 (33.732–33.758) | 46.834 (46.799–46.855) |

#### Prompt tokens per second

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 87.759 (87.478–87.821) | 124.541 (124.139–124.595) | 124.284 (123.981–124.403) | 87.872 (87.829–88.040) |
| p512 | 87.777 (87.776–87.788) | 124.419 (124.367–124.461) | 124.070 (123.968–124.280) | 88.005 (87.993–88.068) |
| p513 | 86.582 (86.490–86.667) | 122.236 (121.892–122.383) | 121.921 (121.793–121.990) | 86.909 (86.837–86.948) |
| p2048 | 86.249 (86.199–86.252) | 121.550 (121.510–121.617) | 121.385 (121.383–121.430) | 86.406 (86.380–86.471) |
| p2049 | 85.793 (85.645–85.861) | 120.869 (120.783–120.873) | 120.808 (120.701–120.836) | 86.079 (86.019–86.097) |
| boundary-4088 | 84.956 (84.888–84.980) | 119.467 (119.465–119.524) | 119.232 (119.216–119.256) | 85.485 (85.432–85.544) |
| repeat-3968 | 85.315 (85.285–85.343) | 119.477 (119.397–119.525) | 119.346 (119.331–119.348) | 85.631 (85.509–85.668) |
| natural-3968 | 84.468 (84.438–84.509) | 117.918 (117.763–117.925) | 117.591 (117.543–117.631) | 84.724 (84.687–84.788) |

#### Decode tokens per second

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 11.298 (11.293–11.301) | 11.324 (11.319–11.329) | 11.395 (11.389–11.397) | 11.323 (11.318–11.325) |
| p512 | 11.288 (11.282–11.294) | 11.317 (11.316–11.319) | 11.403 (11.402–11.403) | 11.341 (11.331–11.342) |
| p513 | 11.288 (11.285–11.293) | 11.322 (11.318–11.328) | 11.397 (11.392–11.398) | 11.328 (11.322–11.331) |
| p2048 | 11.168 (11.141–11.176) | 11.179 (11.179–11.180) | 11.253 (11.250–11.255) | 11.182 (11.173–11.187) |
| p2049 | 11.189 (11.158–11.206) | 11.177 (11.174–11.180) | 11.251 (11.248–11.258) | 11.179 (11.155–11.181) |
| boundary-4088 | 11.194 (11.189–11.196) | 11.183 (11.181–11.188) | 11.258 (11.253–11.260) | 11.176 (11.162–11.198) |
| repeat-3968 | 11.147 (11.146–11.150) | 11.164 (11.159–11.165) | 11.215 (11.212–11.218) | 11.113 (11.112–11.117) |
| natural-3968 | 11.144 (11.144–11.144) | 11.147 (11.141–11.148) | 11.214 (11.213–11.217) | 11.114 (11.110–11.116) |

### `wide16_expert128`

First-token latency fell by 45.63–47.44% across the 16 paired medians. Decode throughput changes ranged from -0.250% to +0.180%. The reviewer returned `retain-default`. The following prompts had lower decode medians in both orders.

p2048, p2049.

Peak allocation was 58,238,894,592 bytes in every arm. Maximum selected-token error was 0.057492 nat. Wheel SHA-256 `a715e776190c4c530d7185be619613264a2fb6976fe977ccc2e4ea0c8743922a`, kit manifest `0dfdaa280e6d7202842a14de1f86d1717dcb81bc5e64319d7796fa9320322b4c`.

#### Time to first token in seconds

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 5.787 (5.782–5.789) | 3.054 (3.049–3.057) | 3.054 (3.048–3.056) | 5.804 (5.793–5.804) |
| p512 | 5.800 (5.800–5.800) | 3.053 (3.051–3.058) | 3.056 (3.054–3.066) | 5.814 (5.812–5.818) |
| p513 | 5.889 (5.888–5.895) | 3.141 (3.140–3.145) | 3.141 (3.130–3.149) | 5.896 (5.890–5.897) |
| p2048 | 23.636 (23.628–23.639) | 12.637 (12.634–12.640) | 12.654 (12.652–12.670) | 23.761 (23.669–23.792) |
| p2049 | 23.873 (23.806–23.905) | 12.752 (12.741–12.753) | 12.737 (12.725–12.739) | 23.734 (23.734–23.740) |
| boundary-4088 | 48.084 (48.074–48.120) | 25.855 (25.850–25.899) | 25.856 (25.829–25.867) | 47.625 (47.618–47.627) |
| repeat-3968 | 46.181 (46.138–46.244) | 25.110 (25.110–25.121) | 25.097 (25.096–25.097) | 46.294 (46.275–46.310) |
| natural-3968 | 46.687 (46.681–46.713) | 25.117 (25.096–25.130) | 25.126 (25.117–25.143) | 46.769 (46.755–46.795) |

#### Prompt tokens per second

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 88.303 (88.274–88.379) | 167.337 (167.142–167.621) | 167.310 (167.203–167.639) | 88.044 (88.040–88.215) |
| p512 | 88.276 (88.269–88.280) | 167.706 (167.426–167.791) | 167.553 (166.976–167.641) | 88.064 (88.001–88.096) |
| p513 | 87.119 (87.016–87.121) | 163.340 (163.090–163.360) | 163.312 (162.904–163.895) | 87.001 (86.992–87.100) |
| p2048 | 86.646 (86.635–86.676) | 162.064 (162.025–162.100) | 161.851 (161.643–161.869) | 86.192 (86.078–86.525) |
| p2049 | 85.830 (85.715–86.070) | 160.685 (160.672–160.819) | 160.864 (160.843–161.023) | 86.332 (86.308–86.333) |
| boundary-4088 | 85.018 (84.954–85.035) | 158.115 (157.845–158.143) | 158.109 (158.040–158.272) | 85.838 (85.834–85.849) |
| repeat-3968 | 85.922 (85.805–86.003) | 158.026 (157.957–158.027) | 158.107 (158.106–158.114) | 85.712 (85.683–85.748) |
| natural-3968 | 84.992 (84.944–85.002) | 157.981 (157.897–158.115) | 157.924 (157.815–157.980) | 84.843 (84.796–84.868) |

#### Decode tokens per second

| Prompt | Control 1 | Candidate 1 | Candidate 2 | Control 2 |
| --- | --- | --- | --- | --- |
| p511 | 11.324 (11.319–11.325) | 11.329 (11.325–11.330) | 11.325 (11.323–11.334) | 11.321 (11.321–11.323) |
| p512 | 11.320 (11.316–11.325) | 11.327 (11.317–11.329) | 11.325 (11.325–11.329) | 11.321 (11.308–11.345) |
| p513 | 11.305 (11.303–11.309) | 11.324 (11.324–11.324) | 11.321 (11.317–11.322) | 11.350 (11.348–11.350) |
| p2048 | 11.173 (11.167–11.176) | 11.164 (11.162–11.167) | 11.187 (11.182–11.191) | 11.188 (11.166–11.189) |
| p2049 | 11.183 (11.169–11.195) | 11.171 (11.164–11.172) | 11.189 (11.186–11.189) | 11.200 (11.197–11.206) |
| boundary-4088 | 11.138 (11.136–11.162) | 11.158 (11.145–11.163) | 11.170 (11.167–11.175) | 11.170 (11.161–11.174) |
| repeat-3968 | 11.147 (11.145–11.155) | 11.131 (11.128–11.132) | 11.155 (11.153–11.157) | 11.146 (11.142–11.146) |
| natural-3968 | 11.157 (11.155–11.158) | 11.164 (11.162–11.165) | 11.166 (11.163–11.168) | 11.152 (11.146–11.158) |

## Follow-up decision and validation plan

Total median request duration fell 36.56–45.63% on every workload and in
both orders with the combined path. At 4,088 tokens the two results were
48.711 → 26.482 seconds and 48.251 → 26.482 seconds. At 3,968 natural
tokens with 128 generated tokens they were 58.070 → 36.492 and
58.150 → 36.498 seconds. These results motivated testing the combined
path as the ordered 4K prefill default. The original reviewer verdicts
above stand.

The next run will compare an unset selector with explicit `off` on
the same eight inputs, with three warm trials per input and both orders
on separate MI210s. Allow 90 minutes. Verify actual launches and rollback
in fresh processes. Require the existing identity, dispatch, parity,
routing, exact output and 0.10 nat checks. Report every decode warning
unchanged. Assess the user-visible trade-off separately, requiring at
least 20% lower median first-token and total latency on each long input
in each order, no increase in peak allocation, and no median decode loss
above 1% in either order. These prospective limits apply only to this
follow-up. Keep the change in draft for review of any flagged trade-off.
