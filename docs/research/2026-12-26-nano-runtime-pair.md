# Nano runtime comparison · 26 December 2026

Job 12334 completed 0:0 in 00:55:24 at `85fe939a0c95a1c783c1e37cf491e7f23e37f6dc` on one MI210.
See the [runtime study](2026-12-25-vllm-036-upgrade.md) for image hashes and CPU checks.

- 0.35 (`old`) wheel: `d97ac9dd5e355f9e60b479a5f408e7272cfc8f8f6bc344749d323c2fe4bed193`
- 0.36 (`new`) wheel: `e38fe5b506decb8f8ec067fa83136ef0c824c82083495308e69042f5aa9a3ee6`

Fresh TP1 workers ran target only (depth 0) and native MTP (depth 1)
within each image. The second pair reversed prompt order. All workers
passed short decisions and serial state checks. All four MTP audits
matched five frame histories and accepted 13 of 22 proposals each.
The last two workers restored the pinned image and wheel. Held-out code and
edit each used one warmup and three scored 64-token trials. Prose
stopped during warmup. Values show median (range) and maximum allocation.

| Arm | Depth | Prompt | Decode t/s | TTFT s | Prefill ms | Elapsed s | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 6.289 (6.273–6.294) | 0.648 (0.648–0.649) | 479.343 (478.916–480.274) | 10.666 (10.657–10.693) | 53.206 |
| old-1 | 0 | edit | 6.276 (6.268–6.277) | 1.201 (1.198–1.201) | 1030.915 (1028.073–1031.394) | 11.240 (11.235–11.251) | 53.251 |
| old-1 | 1 | code | 4.921 (4.914–4.928) | 0.897 (0.897–0.898) | 527.494 (527.454–528.771) | 13.698 (13.682–13.719) | 54.887 |
| old-1 | 1 | edit | 4.903 (4.903–4.904) | 1.495 (1.494–1.496) | 1122.655 (1122.092–1123.203) | 14.344 (14.342–14.344) | 54.931 |
| new-1 | 0 | code | 6.422 (6.417–6.431) | 0.641 (0.640–0.646) | 473.979 (472.974–474.817) | 10.452 (10.436–10.463) | 53.204 |
| new-1 | 0 | edit | 6.399 (6.398–6.401) | 1.181 (1.181–1.182) | 1014.262 (1012.967–1014.526) | 11.026 (11.024–11.029) | 53.247 |
| new-1 | 1 | code | 5.296 (5.289–5.298) | 0.853 (0.852–0.853) | 508.924 (507.019–508.961) | 12.748 (12.744–12.764) | 54.883 |
| new-1 | 1 | edit | 5.284 (5.284–5.288) | 1.425 (1.425–1.428) | 1080.398 (1080.048–1081.903) | 13.349 (13.343–13.349) | 54.926 |
| new-2 | 0 | code | 6.454 (6.451–6.457) | 0.634 (0.634–0.635) | 468.802 (468.585–469.398) | 10.396 (10.392–10.401) | 53.204 |
| new-2 | 0 | edit | 6.447 (6.441–6.448) | 1.170 (1.168–1.172) | 1003.828 (1002.284–1005.732) | 10.943 (10.939–10.951) | 53.247 |
| new-2 | 1 | code | 5.305 (5.300–5.321) | 0.853 (0.853–0.855) | 509.083 (508.288–509.629) | 12.728 (12.695–12.739) | 54.883 |
| new-2 | 1 | edit | 5.293 (5.289–5.297) | 1.427 (1.423–1.427) | 1080.719 (1080.346–1081.123) | 13.329 (13.317–13.338) | 54.926 |
| old-2 | 0 | code | 5.642 (5.627–5.643) | 0.693 (0.692–0.694) | 504.746 (503.647–504.770) | 11.859 (11.858–11.888) | 53.206 |
| old-2 | 0 | edit | 5.628 (5.587–5.629) | 1.268 (1.264–1.270) | 1078.136 (1076.048–1078.161) | 12.460 (12.458–12.546) | 53.251 |
| old-2 | 1 | code | 5.963 (5.962–5.964) | 0.777 (0.777–0.777) | 473.688 (473.687–473.702) | 11.343 (11.341–11.344) | 54.887 |
| old-2 | 1 | edit | 5.969 (5.969–5.974) | 1.316 (1.316–1.317) | 1011.703 (1011.332–1012.864) | 11.870 (11.862–11.872) | 54.931 |

| Depth | Case | Forward 0.36 vs 0.35 | Reverse 0.36 vs 0.35 | Second vs first 0.35 | Second vs first 0.36 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | code | +2.11% | +14.39% | -10.29% | +0.50% |
| 0 | edit | +1.96% | +14.56% | -10.32% | +0.76% |
| 1 | code | +7.62% | -11.03% | +21.17% | +0.17% |
| 1 | edit | +7.77% | -11.33% | +21.75% | +0.18% |

The table above compares median decode rates. Across launches the pinned
target slowed by about 10%, while pinned MTP sped up by 21–22%. Both
changes exceed the within-worker spread. Candidate medians changed by
less than 1%. The MTP comparison changes sign across orders. On 0.36,
target-only decode was faster than native MTP on both prompts in both runs.

Prompt order changed with launch order. To distinguish within-worker
prompt effects from launch variation, repeat both prompt orders in each
worker. Keep production on 0.35 pending Mini and full regression checks.
