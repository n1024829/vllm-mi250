# Four-request Nano graph recovery · 27 December 2026

Both request orders passed graph transitions, forced preemption and resumed
decoding in the Nano concurrency worker of MI210 job 12502. Slurm records
the shared allocation as **cancelled**. Both worker completion markers
and all four transition receipts were present before cancellation.
Count only those checks. This job provides no successful allocation exit,
full-capacity repeat or throughput result.

## What ran

One MI210 ran the ordered TP1 target with four slots and a 512-token chunk
budget. The other device ran a separate profiling experiment. Set
`VLLM_CDNA2_NANO_4K`, `VLLM_CDNA2_NANO_C4_EAGER`,
`VLLM_CDNA2_NANO_C4_GRAPH` and `VLLM_CDNA2_NANO_GRAPH_4K` to 1.
Use scalar indexing. Keep speculation, prefix caching and fused prefill off.

- Start fresh with English, code, French and maths, then repeat in reverse
  request order. Clear state between solo controls. Compare joint state
  against all four serial observations and require six four-row body
  replays and six head calls on the short batch.
- [Cancel three live requests](../../src/vllm_cdna2/models/mistral5_nano/isolation.py),
  require continued progress from English, then refill the other slots.
  Both orders recorded overlap and all four completions. Extended controls
  and a mixed batch including the 4K boundary also passed.
- For each graph boundary, use four distinct synthetic prompts. Give English
  12 fewer input tokens than the boundary and the others 32 tokens each.
  Force 32 greedy outputs per request. Check each partial output against
  the solo prefix, then require identical IDs and stops and a chosen-token
  log probability gap at most 0.10 nat at every position.
- After two four-row replays at the higher limit, reset the prefix cache
  with running requests included. Require all four requests to leave the
  scheduler's running set, all four preemptions to register, and another
  four-row replay at the higher limit before completion.

| Request order | Graph limits | Four-row replays before reset | After reset | Completed |
| --- | --- | ---: | ---: | ---: |
| Forward | 128 → 2,048 | 13 | 16 | 4 |
| Forward | 2,048 → 4,096 | 12 | 16 | 4 |
| Reverse | 128 → 2,048 | 13 | 16 | 4 |
| Reverse | 2,048 → 4,096 | 13 | 8 | 4 |

The reset exercises scheduler recovery. Spontaneous preemption under
memory pressure remains unverified. Keep the integrated four-user
3,968 + 128 repeat in job 12555 separate from the
[earlier capacity runs](2026-12-26-nano-full-capacity.md) and
[matched timing and rollback checks](2026-12-26-nano-matched-concurrency.md).
Restore two slots, clear both C4 flags and `VLLM_CDNA2_NANO_GRAPH_4K`,
and restart for eager rollback.

## Evidence

Job 12467 was cancelled before launch. The replacement 12497 stopped
on a conflicting device mask before inference. The 12502 worker used
commit `f13e56c87775a1418a9006367b7977fd5737f930` and Nano checkpoint
`734979ee6f2e51b194a223139ce58b00f7a6dde2`.
CPU job 12466 passed Ruff, formatting, wheel build, 1,283 CPU, 629 draft
CPU and 431 runtime CPU tests.

| Artifact | SHA-256 |
| --- | --- |
| Runtime image | `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96` |
| 12466 wheel | `05b982a3d62b132631d1aaba054fd93378d1147f619c6443da7e977dceb1030b` |
| 12502 wheel | `0d3b0fedb295830c6da97fb57e2d8af72434832fae342e6728f15258ecb02256` |
| Mixed controls from 12208 | `3fba9e341ff3ec014051bca0eb8a988800828036a9f6555eb9d921f91531c8d3` |

## Receipt check and follow-up, 28 December 2026

The 12502 worker recorded only calls where the body replay count increased
and four rows were active. The recorded split is the length of the list at
reset. Each row below gives the number of lower-width replays followed by
the number at the higher width before and after the reset.

| Order | Lower width | Before reset (low + high) | After reset (high) | Total recorded |
| --- | ---: | ---: | ---: | ---: |
| Forward | 128 | 11 + 2 | 16 | 29 |
| Reverse | 128 | 11 + 2 | 16 | 29 |
| Forward | 2,048 | 10 + 2 | 16 | 28 |
| Reverse | 2,048 | 11 + 2 | 8 | 21 |

All four receipts list the four completed requests. The two 128 receipts
have identical contents because they store sorted completion names and
widths. The launcher reversed request names, generated the site number
from insertion order and regenerated solo controls for each order.
These are recovery checks. The eight replays in the last row count
four-row replays only and cannot measure individual request progress.

[Job 12555](https://github.com/n1024829/vllm-mi250/blob/955aaa7/docs/research/2026-12-28-nano-four-request-mi210.md)
completed after 12523 was interrupted. Each order matched the four solo
3,968 + 128 completions with 102 four-row and seven one-row replays.
Peak allocation was 58,130,514,944 bytes in both orders. The last first
token arrived at 295.01 s forward and 290.19 s reverse. These were single
capacity observations. The worker used the runtime above plus profiling
helpers from `27d3e5a`, wheel SHA-256
`1b19e776e2546a2b2b1d275343d54c860140587dc92da3a096aaf462233114ff`.

After an interrupted 12604, MI210 job 12614 restarted the same
`f13e56c` target with the three graph and C4 switches cleared. The
two-slot eager 4K profile passed the five locked controls. English and
code progressed together for eight decisions in both request orders,
matching IDs and stops within the 0.10 nat chosen-score limit.
Peak allocation was 58,154,992,128 bytes. Rollback wheel SHA-256
`c5bb061c166d54600e583bc50521fc27c9f5b0af82b4ae3aa6a772627fcd1a23`.
Both jobs exited 0:0 with the runtime image above. Combining four slots
with cache offload or the cached vocabulary head remains unqualified.
