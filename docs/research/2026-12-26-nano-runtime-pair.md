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

## Crossed launch and prompt orders

**Retain the 0.35 runtime.** In job 12397, 0.36 slowed target-only
decode in all eight matched comparisons by 1.39–14.02%. Native depth-one
MTP improved by 6.84–8.36% against pinned MTP, but every candidate MTP
median still fell below the corresponding pinned target-only median.
The second candidate target worker improved by 6.01–11.62% over the
first. Launch variation makes the size of the regression uncertain.
These measurements cover eager TP1 only. They do not establish graph,
concurrent or TP2 performance. See also the [Mini comparison](2026-12-26-mini-runtime-pair.md).

One MI210 ran commit `8f621e02fc8ee41bbe6dd76bd42b7b7039c5cca3`
in 1h11m12s (exit 0:0). Jobs 12379 and 12386 passed the pinned and
candidate CPU checks including 374 runtime tests each. Exclude interrupted
jobs 12380 and 12389. The isolated candidate lock applied only inside
the temporary wheel build. The last worker restored the pinned image and
wheel. No repository lock or serving default changed.

| Runtime | Image SHA-256 | Wheel SHA-256 |
| --- | --- | --- |
| old (0.35) | `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96` | `a1743e37d0f3bcd5c5c4992393d2b07dbe107f6ac8562ee786a5f775e7061c58` |
| new (0.36) | `65ad3945d23e489312c6413303dee325b577cac942e007af1f0f5a6a06a3b0ac` | `8bb76724dabf7967c48e7652f1c6d622e0e0b7f15bf6a36a19860f8883d31271` |

Both depths passed short greedy and state checks before measurement,
including committed-state rollback at depth one. Each worker tested both
prompt orders, reversing which came first for the second pair of launches.
Prose terminated too early for timing. Each code and edit cell reports
the median (minimum–maximum) of three 64-output trials after warmup.
Prefill covers target forward events. TTFT and elapsed use host time.
Peak is maximum allocated GPU memory across the trials.

### Forward prompt order

| Arm | Depth | Prompt | Decode t/s | TTFT s | Prefill ms | Elapsed s | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 5.949 (5.933–5.950) | 0.668 (0.666–0.670) | 489.582 (488.401–490.518) | 11.257 (11.256–11.288) | 53.206 |
| old-1 | 0 | edit | 5.925 (5.921–5.928) | 1.225 (1.225–1.225) | 1045.020 (1044.883–1045.455) | 11.858 (11.853–11.865) | 53.251 |
| old-1 | 1 | code | 4.894 (4.891–4.902) | 0.900 (0.900–0.901) | 528.988 (528.873–529.396) | 13.773 (13.753–13.781) | 54.887 |
| old-1 | 1 | edit | 4.892 (4.887–4.896) | 1.493 (1.492–1.495) | 1119.283 (1118.342–1120.265) | 14.372 (14.360–14.386) | 54.931 |
| new-1 | 0 | code | 5.380 (5.113–5.502) | 0.702 (0.701–0.740) | 509.122 (508.396–532.111) | 12.410 (12.152–13.061) | 53.204 |
| new-1 | 0 | edit | 5.094 (5.083–5.116) | 1.329 (1.319–1.330) | 1118.314 (1110.444–1119.426) | 13.696 (13.633–13.726) | 53.247 |
| new-1 | 1 | code | 5.300 (5.297–5.302) | 0.849 (0.848–0.849) | 503.508 (502.754–503.852) | 12.736 (12.732–12.741) | 54.883 |
| new-1 | 1 | edit | 5.292 (5.287–5.298) | 1.416 (1.415–1.417) | 1068.692 (1067.833–1069.646) | 13.321 (13.305–13.332) | 54.926 |
| new-2 | 0 | code | 5.704 (5.685–5.705) | 0.688 (0.688–0.690) | 500.503 (500.470–502.578) | 11.734 (11.732–11.772) | 53.204 |
| new-2 | 0 | edit | 5.686 (5.674–5.690) | 1.263 (1.260–1.263) | 1072.472 (1070.992–1072.548) | 12.342 (12.335–12.363) | 53.247 |
| new-2 | 1 | code | 5.247 (5.236–5.249) | 0.854 (0.854–0.857) | 507.897 (507.716–509.110) | 12.861 (12.857–12.888) | 54.883 |
| new-2 | 1 | edit | 5.232 (5.229–5.233) | 1.427 (1.424–1.427) | 1078.401 (1076.596–1078.766) | 13.468 (13.463–13.476) | 54.926 |
| old-2 | 0 | code | 5.790 (5.782–5.797) | 0.683 (0.677–0.684) | 499.480 (493.228–500.180) | 11.565 (11.546–11.580) | 53.206 |
| old-2 | 0 | edit | 5.767 (5.766–5.771) | 1.244 (1.244–1.244) | 1058.410 (1058.278–1059.567) | 12.168 (12.160–12.170) | 53.251 |
| old-2 | 1 | code | 4.885 (4.880–4.885) | 0.899 (0.898–0.900) | 526.791 (526.486–526.913) | 13.797 (13.797–13.809) | 54.887 |
| old-2 | 1 | edit | 4.884 (4.879–4.887) | 1.485 (1.483–1.486) | 1112.807 (1110.554–1112.834) | 14.382 (14.377–14.399) | 54.931 |

### Reverse prompt order

| Arm | Depth | Prompt | Decode t/s | TTFT s | Prefill ms | Elapsed s | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 5.945 (5.944–5.948) | 0.669 (0.668–0.669) | 489.717 (489.330–489.948) | 11.266 (11.260–11.267) | 53.206 |
| old-1 | 0 | edit | 5.935 (5.931–5.940) | 1.225 (1.224–1.227) | 1044.431 (1043.694–1046.858) | 11.839 (11.831–11.848) | 53.251 |
| old-1 | 1 | code | 4.887 (4.886–4.895) | 0.901 (0.901–0.902) | 530.007 (529.219–530.133) | 13.792 (13.772–13.795) | 54.887 |
| old-1 | 1 | edit | 4.879 (4.879–4.889) | 1.494 (1.490–1.495) | 1119.290 (1115.738–1121.112) | 14.403 (14.380–14.407) | 54.931 |
| new-1 | 0 | code | 5.121 (5.110–5.127) | 0.735 (0.730–0.735) | 528.663 (524.080–529.001) | 13.037 (13.017–13.063) | 53.204 |
| new-1 | 0 | edit | 5.112 (5.077–5.117) | 1.322 (1.313–1.327) | 1112.556 (1103.987–1116.847) | 13.651 (13.624–13.730) | 53.247 |
| new-1 | 1 | code | 5.294 (5.289–5.294) | 0.851 (0.850–0.852) | 503.734 (503.525–505.178) | 12.751 (12.751–12.764) | 54.883 |
| new-1 | 1 | edit | 5.287 (5.283–5.294) | 1.416 (1.415–1.418) | 1069.004 (1068.393–1070.432) | 13.334 (13.316–13.340) | 54.926 |
| new-2 | 0 | code | 5.697 (5.669–5.707) | 0.688 (0.688–0.694) | 500.716 (500.537–503.892) | 11.747 (11.728–11.806) | 53.204 |
| new-2 | 0 | edit | 5.692 (5.680–5.695) | 1.261 (1.261–1.262) | 1071.962 (1071.301–1073.757) | 12.330 (12.324–12.352) | 53.247 |
| new-2 | 1 | code | 5.248 (5.244–5.249) | 0.855 (0.854–0.855) | 507.985 (507.215–508.291) | 12.858 (12.855–12.869) | 54.883 |
| new-2 | 1 | edit | 5.216 (5.212–5.224) | 1.428 (1.428–1.432) | 1078.539 (1078.363–1081.565) | 13.507 (13.488–13.520) | 54.926 |
| old-2 | 0 | code | 5.792 (5.791–5.794) | 0.681 (0.679–0.682) | 497.257 (495.179–497.481) | 11.557 (11.556–11.558) | 53.206 |
| old-2 | 0 | edit | 5.784 (5.780–5.788) | 1.241 (1.241–1.244) | 1056.767 (1056.306–1059.630) | 12.133 (12.129–12.141) | 53.251 |
| old-2 | 1 | code | 4.890 (4.885–4.892) | 0.898 (0.897–0.899) | 526.430 (524.424–526.727) | 13.782 (13.774–13.795) | 54.887 |
| old-2 | 1 | edit | 4.882 (4.860–4.883) | 1.484 (1.484–1.491) | 1111.581 (1110.847–1115.414) | 14.388 (14.386–14.455) | 54.931 |

### Within-worker order effects

| Worker | Depth | Case | Reverse vs forward decode | Second vs first decode | Reverse vs forward elapsed |
| --- | --- | --- | ---: | ---: | ---: |
| old-1 | 0 | code | -0.065% | -0.065% | +0.078% |
| old-1 | 0 | edit | +0.167% | +0.167% | -0.161% |
| old-1 | 1 | code | -0.151% | -0.151% | +0.142% |
| old-1 | 1 | edit | -0.259% | -0.259% | +0.216% |
| new-1 | 0 | code | -4.816% | -4.816% | +5.050% |
| new-1 | 0 | edit | +0.352% | +0.352% | -0.334% |
| new-1 | 1 | code | -0.115% | -0.115% | +0.119% |
| new-1 | 1 | edit | -0.090% | -0.090% | +0.096% |
| new-2 | 0 | code | -0.123% | +0.123% | +0.110% |
| new-2 | 0 | edit | +0.101% | -0.101% | -0.098% |
| new-2 | 1 | code | +0.029% | -0.029% | -0.020% |
| new-2 | 1 | edit | -0.313% | +0.314% | +0.289% |
| old-2 | 0 | code | +0.030% | -0.030% | -0.066% |
| old-2 | 0 | edit | +0.302% | -0.301% | -0.288% |
| old-2 | 1 | code | +0.112% | -0.112% | -0.107% |
| old-2 | 1 | edit | -0.046% | +0.046% | +0.045% |

### Matched decode changes

| Depth | Prompt | Prompt order | First 0.36 vs 0.35 | Second 0.36 vs 0.35 | Change between 0.35 workers | Change between 0.36 workers |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | code | forward | -9.56% | -1.50% | -2.67% | +6.01% |
| 0 | code | reverse | -13.86% | -1.65% | -2.58% | +11.23% |
| 0 | edit | forward | -14.02% | -1.39% | -2.67% | +11.62% |
| 0 | edit | reverse | -13.86% | -1.59% | -2.54% | +11.34% |
| 1 | code | forward | +8.29% | +7.42% | -0.20% | -1.00% |
| 1 | code | reverse | +8.33% | +7.33% | +0.06% | -0.85% |
| 1 | edit | forward | +8.18% | +7.13% | -0.15% | -1.12% |
| 1 | edit | reverse | +8.36% | +6.84% | +0.06% | -1.34% |
