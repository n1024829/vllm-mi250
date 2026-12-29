# Nano vocabulary projection on the fused router graph · 28 December 2026

[Issue #165](https://github.com/n1024829/vllm-mi250/issues/165)
tests the next change after the [router study](https://github.com/n1024829/vllm-mi250/pull/139).
Job 12670 measured the fused graph at 17.57–17.81 tokens/s on one MI210.
Reaching 20 takes roughly 6–7 ms off each decode step. The older
[12505 profile](https://github.com/n1024829/vllm-mi250/pull/91) placed
the vocabulary projection near 8.81 ms. Its full elimination would be
an optimistic bound. The [cached projection](https://github.com/n1024829/vllm-mi250/pull/82)
still needs to read and multiply the FP32 matrix.

## Reproduction

Run the [#104 protocol](https://github.com/n1024829/vllm-mi250/issues/104)
on the locked checkpoint, one MI210, TP1, 4K kit, scalar index,
512-token chunk limit, two admitted slots and one active request.
Use the C configuration of #139 with the 4K graph, ordered prefill,
convolution/SiLU, gated RMS and fused router enabled. Keep prefix reuse
and speculation off. For D change only `VLLM_CDNA2_NANO_VOCAB_HEAD`
from `off` to `cached_fp32`.

Job 12680 used the private integration
`035b58de724039b1d823ebaf93851572f5cd3e8a`. Combine `1dac937` and
`42a7512`, take Nano's `timeline_profile.py` and `prefill_profile.py`
from `8e5dfa1`, and allow `cached_fp32` alongside `off` in the fused
router experiment guard for this comparison only. Runtime and wheel
SHA-256 digests were
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and `cef9071299b82f2bfb0b383a2b1c3e8e49e65e6f47fff13fa6a7513bd03a364a`.

Use fresh workers C1, D1, D2, C2. In each, check the six-token English
and seven-token code fixtures against the sealed 64-token references
before timing. Require the same IDs, stop reason and selected scores
within 0.10 nat. Use natural EOS. Compare all four arms exactly on IDs,
scores, stops, ordered expert routes and the first and final state
records. Require ten distinct experts per selection. Record the head's
linear operations at warmup and capture. Check object identity, data
pointers, tensor versions and underlying storage. Compare the derived
FP32 cache to the original BF16 weight converted to FP32 bit for bit
in 4,096-row chunks. Exclude it from serialized state.

Discard the instrumented graph. Remove the recorder and reset the
dispatch counters. Warm once per prompt and collect three unprofiled
trials per prompt. Verify 63 replays per timed request. Compute decode
throughput from the 63 intervals after the first token. Report medians
(min–max) for each prompt and arm. Peak allocation is the worker maximum
starting after parity. Take the minimum of four device free-memory
readings per worker, one after each warmup and each three-trial group.
Only profile after all timing has finished.

The declared gates require at least 3% faster median decode with
disjoint ranges and at most 5% median first-token and elapsed-time
regression in both orders for each prompt. D must have one 3 GiB
derived cache, at most 3.25 GiB additional peak allocation and at
least 2 GiB free. Restore C without the derived cache.

## Checks and timing

The allocation completed in 19m03s with exit code zero. Slurm showed
no overlapping MI210 allocation on that host. The draft and runtime
suites passed 33 and 63 focused tests respectively. All four state and
decision records matched the result of 12670. All requests produced
64 decisions. The head changed from 64 linear operations to one at
both warmup and capture. Each D worker kept exactly one 3,221,225,472 B
derived tensor. Its contents and source identity passed checks before
and after timing. Both C workers had no derived tensor.

Each measured graph recorded 32 convolution, 32 RMS and 28 router
calls at capture. Each arm warmed and captured once, then replayed
the body and head 503 times each across two warmup requests and six
timed requests. The first request used one step to capture. Each
scored request replayed all 63 decode steps. C2 restored the original
vocabulary path with a fresh graph.

| Prompt | Arm | Decode t/s | TTFT ms | Elapsed s | Peak B | Minimum free B |
| --- | --- | --- | --- | --- | --- | --- |
| English | C1 | 17.7496 (17.7454–17.7509) | 811.2597 (809.3333–813.5856) | 4.3606 (4.3585–4.3638) | 57302535680 | 5096079360 |
| English | D1 | 19.5143 (19.5074–19.5150) | 806.4768 (804.9606–807.0332) | 4.0349 (4.0345–4.0353) | 60523028480 | 4674551808 |
| English | D2 | 19.5213 (19.5164–19.5234) | 771.0289 (769.5895–772.3257) | 3.9979 (3.9968–4.0004) | 60523028480 | 4674551808 |
| English | C2 | 17.6319 (17.6284–17.6360) | 820.5625 (817.2686–821.7340) | 4.3936 (4.3895–4.3955) | 57302535680 | 5096079360 |
| Code | C1 | 17.7498 (17.7462–17.7532) | 940.0319 (938.4669–943.0543) | 4.4901 (4.4878–4.4917) | 57302535680 | 5096079360 |
| Code | D1 | 19.5161 (19.5125–19.5166) | 934.3101 (928.8208–935.2977) | 4.1624 (4.1575–4.1633) | 60523028480 | 4674551808 |
| Code | D2 | 19.5219 (19.5146–19.5230) | 891.0464 (890.0038–893.1878) | 4.1182 (4.1170–4.1215) | 60523028480 | 4674551808 |
| Code | C2 | 17.6261 (17.6217–17.6304) | 948.9790 (948.7965–949.2896) | 4.5232 (4.5222–4.5244) | 57302535680 | 5096079360 |

Changes are D/C minus one on each paired median. The memory difference uses the worker peaks.

| Prompt | Order | Decode | TTFT | Elapsed | Extra B | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| English | CD | +9.94% | -0.59% | -7.47% | 3220492800 | yes |
| English | DC | +10.72% | -6.04% | -9.01% | 3220492800 | yes |
| Code | CD | +9.95% | -0.61% | -7.30% | 3220492800 | yes |
| Code | DC | +10.76% | -6.10% | -8.95% | 3220492800 | yes |

## Short decode profile and limits

Profile C2 separately with the same prompts, a 16-token cap and EOS
ignored. Check capture and subsequent replay independently. The table
uses the profiled steady decode step. The head fraction required to
reach 20 divides the fractional reduction in uninstrumented step time
by the measured head share of busy device time. This assumes busy time
scales with the total step and other work stays fixed.

C splits 262,144 × 3,072 BF16 weights into 64 tiles of 4,096 rows.
A split conversion reads 1.5 GiB and writes 3 GiB, then the projection
reads 3 GiB. D reads the resident 3 GiB directly. That removes 4.5 GiB
of logical weight traffic per step. The weight-only estimate scales the
head component by 3/7.5 and holds the rest fixed. It ignores caching,
hidden states, logits, differences in launch count and GEMV efficiency.
Neither the byte count nor the estimate measures actual HBM traffic.

| Prompt | C2 device ms | Head calls | Head ms | Share | ms to save for 20 t/s | 20 t/s as % of head | Weight-only estimate t/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 61.413 | 130 | 8.820 | 14.4% | 6.715 | 82.4% | 19.294 |
| Code | 61.290 | 130 | 8.827 | 14.4% | 6.734 | 82.4% | 19.293 |

| Component | English calls | English ms | English % | Code calls | Code ms | Code % |
| --- | --- | --- | --- | --- | --- | --- |
| projections | 800 | 22.969 | 37.40 | 800 | 22.826 | 37.24 |
| vocabulary head | 130 | 8.820 | 14.36 | 130 | 8.827 | 14.40 |
| sparse attention | 1552 | 8.777 | 14.29 | 1552 | 8.782 | 14.33 |
| conv rms | 1838 | 8.666 | 14.11 | 1838 | 8.677 | 14.16 |
| mxfp4 experts | 196 | 4.651 | 7.57 | 196 | 4.650 | 7.59 |
| routing | 224 | 3.648 | 5.94 | 224 | 3.634 | 5.93 |
| gdp | 544 | 2.806 | 4.57 | 544 | 2.812 | 4.59 |
| unattributed | 127 | 0.650 | 1.06 | 127 | 0.652 | 1.06 |
| other | 107 | 0.433 | 0.71 | 107 | 0.436 | 0.71 |

The C2 profiles contained 5,518 kernel launches per step. Profiled
busy time exceeds the 56.72–56.73 ms uninstrumented intervals. Treat
the shares and weight-only estimates as diagnostic. Saving the entire
head would still leave most of the step. The largest measured C2
component was projections at 37.2–37.4%, followed by the head,
sparse attention and convolution/RMS at about 14% each. Routing
accounted for about 6% after fusion. These shares apply to C2 only.

## Decision and limits

Keep D as the short single-request experimental control when memory
allows. All four comparisons passed. Median decode improved by
9.94–10.76% over C with disjoint ranges. This saves 5.10–5.51 ms
per token. The first-token reduction was much larger in the reverse
order. Use the per-order values above. Peak allocation grew by
3,220,492,800 bytes. The minimum free memory after warmup or timing
was 4,674,551,808 bytes in D. These allocator and device readings
measure different quantities. Keep C for memory-sensitive work.

**Neither target passed.** D needs another 1.22–1.25 ms per step
to reach 20 tokens/s on each prompt in each order. Getting above
50 requires removing more than 31 ms from each D step. Test changes
to the projection work against D before attributing any further
improvement. Do not extrapolate these results to longer prompts,
four simultaneous requests, multiple GPUs or native MTP.

The production guards, defaults and published checkpoint stay
unchanged. For the private comparison, restore C by starting a
fresh worker with the vocabulary cache disabled. To return to the
reference, leave all three fusion flags unset as well.
