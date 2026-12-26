# Nano logical page offsets · 26 December 2026

Job 12299 completed in 27m21s on one MI210 at `d8718cfbc82861393cb2ace05a5af68652fe5a74`.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `338057103e34b2cfa5a72d71ff5beb263195e301d6e0cf9cf5aefb8a8b69a68f`.
The private launcher normalised tuple/list comparisons after 12264.
All four depth-one graph workers passed five short parity and state audits
and the terminal stop check. Median (range) over three 64-token trials per case:

| Order | Case | Control tokens/s | Candidate tokens/s | Change | TTFT (ms), control / candidate | Elapsed (s), control / candidate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| forward | code | 13.948 (13.946–13.948) | 13.890 (13.887–13.891) | -0.415% | 821.180 (819.893–822.766) / 1011.430 (1010.340–1013.435) | 5.339 (5.337–5.339) / 5.547 (5.546–5.550) |
| forward | english | 13.280 (13.275–13.280) | 13.227 (13.226–13.230) | -0.396% | 717.549 (715.701–717.791) / 883.077 (882.380–884.098) | 5.461 (5.460–5.463) / 5.645 (5.645–5.648) |
| forward | library | 13.949 (13.946–13.949) | 13.887 (13.884–13.891) | -0.441% | 419.133 (418.796–419.156) / 478.707 (477.970–480.198) | 4.936 (4.935–4.936) / 5.016 (5.013–5.017) |
| forward | weather | 12.584 (12.584–12.586) | 12.534 (12.531–12.535) | -0.401% | 405.811 (404.830–407.028) / 464.600 (463.245–466.056) | 5.412 (5.410–5.413) / 5.491 (5.489–5.494) |
| reverse | code | 13.850 (13.847–13.856) | 13.852 (13.847–13.855) | +0.019% | 931.778 (931.299–933.510) / 1031.109 (1030.855–1034.327) | 5.481 (5.479–5.482) / 5.581 (5.578–5.582) |
| reverse | english | 13.191 (13.188–13.193) | 13.195 (13.192–13.198) | +0.037% | 810.658 (806.935–811.419) / 894.164 (891.035–898.181) | 5.587 (5.583–5.588) / 5.667 (5.667–5.673) |
| reverse | library | 13.849 (13.848–13.854) | 13.856 (13.853–13.857) | +0.046% | 454.082 (453.565–454.113) / 481.912 (481.496–482.578) | 5.003 (5.001–5.003) / 5.029 (5.028–5.030) |
| reverse | weather | 12.497 (12.496–12.501) | 12.501 (12.500–12.504) | +0.034% | 440.505 (439.773–441.094) / 470.288 (470.200–471.517) | 5.481 (5.480–5.483) / 5.510 (5.510–5.510) |

Peak allocation was 54.967 GiB in both arms. Decode gains did not repeat
across launch orders. TTFT and elapsed medians increased in every pair.
Keep `VLLM_CDNA2_NANO_MTP_PAGE_OFFSETS` unset for rollback.
