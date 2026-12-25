# Four independent Nano requests at 4K

25 December 2026 · [#60](https://github.com/n1024829/vllm-mi250/issues/60) · n1024829

## Starting point

Use the [M2.53 handoff from #55](https://github.com/n1024829/vllm-mi250/pull/55#issuecomment-8066900462).
Job 12226 was queued against `4e4f20946f9dc1f56a54d238b20a896becfeaa73`.
Check its receipts before repeating any work. Keep those results on #55.
Bring the required slot changes into this branch from the integrated revision
and record the exact commit before qualification. Leave MTP changes on #55.

## Test matrix

Use the same Nano checkpoint, wheel, MI210 image and kernels across controls.
Start with one MI210 through Slurm, TP1 eager, target-only and fusion off.
Use distinct prompts and serial references for every surviving request.

| Stage | Workload | Check before advancing |
|---|---|---|
| M2.19 controls | One request, then two, with fixed seeds and token budgets | Capture per-request decisions, stops, route and state fingerprints, cache and scratch headroom. |
| M2.29 and M2.53 admission | Four overlapping requests in both orders, including 4,088 input plus eight output tokens alongside shorter prompts | Check actual overlap, exact agreement with each solo reference and independent cache ownership. Include a separate 64-token overlap case. |
| M2.33 reuse | Cancel three requests, refill freed slots with different prompts, permute and drain | Check the uninterrupted request and replacements against solo results. Rule out stale state and measure memory after drain. |
| M2.4 replay | After eager parity, repeat length transitions, evictions and slot permutations with graphs | Verify replay dispatch, state parity and steady memory over repeated cycles. |

Stop on a mismatch. Record the first divergent layer, slot and step without
logging private inputs. Disable the four-slot path, unset
`VLLM_CDNA2_NANO_C4_EAGER` and confirm that the two-slot control still passes.

## Decision

Time correct configurations without tracing in both launch orders. Report
per-user time to first token, decode latency, total output tokens/s, median,
spread and peak memory. Include short single-request performance. Publish
the tested commit, wheel, image, job IDs and rollback result for Mobocop.
Keep serving defaults unchanged. [#62](https://github.com/n1024829/vllm-mi250/issues/62)
owns expansion beyond 4K.
