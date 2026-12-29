# Nano single-request checks at 8K and 16K · 27 December 2026

Both lengths passed on one MI210 at `73f08d23e1499fef254fce7ffa934778ded6dd36`.
At each length, the 512- and 256-token prefill chunks produced identical
greedy token IDs, length stops and recorded chosen-token log probabilities.
The maximum absolute score difference was zero against a 0.10 nat limit.

| Job | Input + output | Elapsed | Largest absolute attention error | Exit |
| --- | ---: | ---: | ---: | --- |
| 12411 | 8,184 + 8 | 13m43s | 0.00390625 | 0:0 |
| 12412 | 16,376 + 8 | 18m38s | 0.015625 | 0:0 |

Each fresh worker ran five short controls before the synthetic survey
history. Both jobs ran the 512-token chunk first and 256 second, once
each. Job durations include setup and CPU comparisons. These runs
support correctness checks only. They provide no timing comparison.

## What the CPU checked

At the last decode input (position count 8,191 or 16,383), each of the
eight sparse layers supplied its query, weights and packed cache to the
CPU reference. The 2,048 selected positions matched as sets. The CPU
recomputed attention and every element passed the combined tolerance
of 0.002 absolute plus 1% relative. The largest errors above are absolute
values. These checks share the model's inputs and cache. Independent
end-to-end long-history logits and natural stopping remain unverified.

## Settings and memory

Use the pinned Nano checkpoint and TP1 ordered eager target with scalar
indexing, one sequence, no speculation, no prefix caching, no graph,
no fused prefill and no finalist selection. Set `VLLM_CDNA2_NANO_4K=1`
and `VLLM_CDNA2_NANO_LONG_CONTEXT` equal to the exact model limit.
Force eight outputs. Each chunk size produced the same memory readings
at both tested lengths.

| Chunk | Peak allocated bytes | Mapped cache bytes | Committed blocks | Free bytes after generation |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 57,869,929,472 | 5,278,531,584 | 710 | 4,657,774,592 |
| 256 | 57,482,099,712 | 6,224,347,136 | 837 | 4,154,458,112 |

Job 12409 passed Ruff, formatting, wheel build, 1,225 CPU, 579 draft CPU
and 389 runtime CPU tests in 12m47s. All three jobs used image
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.

| Job | Wheel SHA-256 |
| --- | --- |
| 12409 | `bdb08e6983db8d5d296a6b90a4bc047d06bd90defca754e367b3ee6bd8aacd5e` |
| 12411 | `c79c5f8bd87956d7b923fbe8c201e21fd92e3ef3a6d34786329b68589e8210ff` |
| 12412 | `d5ae8df639c41259b98c009e689bd5e1b8e8638fb1d2a9243330eefdb326a7e3` |

For rollback clear `VLLM_CDNA2_NANO_LONG_CONTEXT` and restart with the
4,096-position profile. Keep longer contexts opt-in. The [earlier cache
budget](2026-12-26-nano-cache-budget.md) describes the allocation model.
