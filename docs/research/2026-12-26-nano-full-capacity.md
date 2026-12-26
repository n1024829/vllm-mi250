# Four 4K Nano histories on one MI210 · 26 December 2026

Job 12312 completed 0:0 in 30m44s at `59faeff79b35bdc416f3f1cf295498689574fcf6`.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `70d456268a503761c2c07bba8b6d44ae85c1b78e8553ae17080b95d7e3a11628`.
Ordered TP1 target, four slots, graph replay, 512-token chunk budget,
prefix caching off. Each history forced 128 output tokens after 3968 inputs.
Both request orders matched solo tokens, scores and length stops across
all four histories, then passed short refill.

Each order replayed the body and head 102 times at width four and seven
times at width one. The final width was one in both runs. A final-width
assertion like the one in 12292 would reject both successful runs.
The earlier run did not record its width sequence.

| Order | Joint elapsed (s) | Aggregate tokens/s | Per-user TTFT (s) | Per-user decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Forward | 327.133 | 1.565 | 193.710 (81.139–290.201) | 1.048 (0.532–3.439) |
| Reverse | 329.561 | 1.554 | 196.824 (82.363–293.491) | 1.055 (0.527–3.521) |

Per-user figures are medians (range) across four users in one instrumented
burst per order. Aggregate rates include prefill. The large TTFT spread
limits interactive use. See the [matched short runs](2026-12-26-nano-matched-concurrency.md)
for repeated performance measurements.

Both workers peaked at 54.138 GiB allocated and 54.623 GiB reserved,
with 664 committed cache blocks mapping 4.598 GiB. Keep four-slot admission
opt-in. Disable the four-slot and graph flags to restore two-slot eager
execution. Repeat on the integrated branch before promotion.

## Integrated replay check

Job 12337 at `10a8f76134aec349a26d37d2e4d93a0673c15ee9` completed 0:0
in 30m50s on one MI210 with the same image and settings. Wheel SHA-256
`5d41889b28603281f079d912e24ac098581d3ef259295f2ae76a403d5167c7ea`.
Job 12326 passed 1,051 CPU, 547 draft and 362 runtime tests.

Both orders matched solo controls and passed short refill. Each presented
31 batches of 512 rows, one of 48, 103 of four and eight each of three,
two and one. That accounts for 16,380 rows: four times 3,968 inputs plus
127 decode inputs per user. The last sampled token ends generation.
Body and head counts agreed at 102 four-row and seven one-row replays.
Peak allocation remained 54.138 GiB with 664 committed cache blocks.

| Order | Joint elapsed (s) | Aggregate tokens/s | Per-user TTFT (s) | Per-user decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Forward | 325.849 | 1.571 | 193.416 (81.011–289.708) | 1.057 (0.533–3.514) |
| Reverse | 332.254 | 1.541 | 198.212 (83.232–296.262) | 1.046 (0.523–3.529) |

These instrumented capacity runs use the same median and range convention
as above. Retain the two-slot eager rollback and opt-in admission.
