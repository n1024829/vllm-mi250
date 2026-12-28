# Flash draft recovery on MI210 · 28 December 2026

Job 12527 passed the code and French histories in 2m26s on one AMD Instinct MI210. The GPU reproduced all six target decisions on each history and the CPU verification rounds at all three depths. It recovered the committed KV cache exactly after all ten rejected rounds. All ordered expert selections, proposal IDs and final tokens matched. Hidden and KV rows matched the CPU controls exactly.

The [procedure and frozen inputs](2026-12-27-flash-real-draft.md) use the full GPU vocabulary head on saved target rows and a live draft with 512 addressable experts. The target transformer and its cache were outside this run. Keep serving disabled. Use target-only generation or the offline CPU procedure for rollback.

## Verification rounds

Each pair lists the number proposed and the number accepted in a round. Eligible counts are by slot and include the first rejection. A correction or bonus advances the history without counting as an accepted draft token. Each replay emits the initial target token, one token per round plus its accepted prefix, and any target-only tail.

| History | Depth | Rounds (proposed, accepted) | Eligible by slot | Accepted / proposed | Fallbacks | Tail | Committed KV rows |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Code | 1 | (1,0) (1,0) (1,1) | 3 | 1 / 3 | 2 | 1 | 8 |
| Code | 2 | (2,0) (2,0) (2,2) | 3, 1 | 2 / 6 | 2 | 0 | 8 |
| Code | 3 | (3,0) (3,0) (2,2) | 3, 1, 0 | 2 / 8 | 2 | 0 | 8 |
| French | 1 | (1,1) (1,1) | 2 | 2 / 2 | 0 | 1 | 7 |
| French | 2 | (2,1) (2,1) | 2, 2 | 2 / 4 | 2 | 1 | 7 |
| French | 3 | (3,1) (2,1) | 2, 2, 0 | 2 / 5 | 2 | 1 | 7 |

Depths two and three each accepted four of eight eligible proposals across both histories. No third slot was eligible. At every rejection the verifier also finished the trace with target-only tokens and checked the cache against a clean rebuild. These two short histories cannot establish a preferred depth, representative acceptance or a speedup.

## Device measurements

| Maximum error or allocation | Code | French |
| --- | ---: | ---: |
| Hidden and KV relative L2 | 0 | 0 |
| Logit relative L2 | 2.01613e-7 | 2.91911e-7 |
| Absolute logit difference | 0.0000104904 | 0.0000128746 |
| Selected log-probability against CPU control (nat) | 0.000301663 | 0.000236690 |
| Target log-probability against history (nat) | 0.000000503 | 0.000001535 |
| Peak allocated bytes | 12,749,126,144 | 12,749,110,784 |
| Peak reserved bytes | 14,373,879,808 | 14,373,879,808 |

Code executed 17 calls each to attention, the router and the expert bank, plus 23 vocabulary calls. French executed 11 of each and 17 vocabulary calls. The six additional vocabulary calls per history produced the target decisions. Memory covers the separate PyTorch processes. The original limits of 0.01 relative L2, 0.1 absolute logit difference and 0.1 nat selected score error all held. The earlier sampled-vocabulary discrepancy and separate FP32 projection comparison remain open.

## Run identity

- Tested commit `17f7132363c2399298d6283f3b475cc30a219b3b` with PyTorch `2.13.0+rocm10.1.0`, HIP `7.16.26385`, aligned attention and six host threads.
- Wheel SHA256 `46a6719d6ff6033b984eb8bddcb131de4b1f6a495fa2aef60c9195ed3cf8661e`.
- Runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Flash revision `418b84aa0a1f4c912fe220f544f515a44b259389`. Both history and CPU tensor hashes matched the [recorded inputs](2026-12-27-flash-real-draft.md#reproduction). Both complete round summaries matched the installed CPU wheel.

The elapsed time includes setup and verification. No timing comparison was run.
