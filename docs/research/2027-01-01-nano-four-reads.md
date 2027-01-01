# Shared BF16 reads in the installed four-slot graph

1 January 2027 · [#514 registration](https://github.com/n1024829/vllm-mi250/issues/514#issuecomment-8282492916) · MI210 qualification pending

[Job 13041](2026-12-30-nano-four-share.md) gained 14.20–16.70% aggregate throughput in a private integration. Rechecking the four saved workers reproduced the report for both arrival orders. Job 12695 remains rejected for a 5.03335% TTFT regression. Job 12947 failed when the prompt observer counted decode launches.

## Installed comparison

Use one MI210, TP1, eager BF16 host, four slots, 4,096 context, chunked prefill at 512, 0.94 memory fraction and stock geometry. Disable prefix caching, MTP and all other experiments. Start from main at `441a25f`. Build a single candidate wheel and record the commit, image, wheel and checkpoint hashes, Slurm allocation, contention and device. Keep these settings in both arms.

```sh
export VLLM_CDNA2_NANO_4K=1 VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_C4_EAGER=1 VLLM_CDNA2_NANO_C4_GRAPH=1
export VLLM_CDNA2_NANO_PREFILL_4K=0 VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128
```

A leaves `VLLM_CDNA2_NANO_C4_READS` unset. B sets it to `1` before engine construction. Both omit the private convolution, gated RMS and residual fusion hooks of 13041. Both keep the same installed prompt path and ordinary vocabulary. Clear the switch and rebuild in a fresh A worker for rollback.

B applies layout C only inside the four-live-row decode body at the 128 bucket. It combines independent projections while running recurrence and routed experts one slot at a time. Unscaled BF16 weights, eight ordered FP32 partial sums and the output cast stay fixed. No graph patching. The 1-, 2- and 3-row paths and larger buckets keep their existing behavior.

## Gates before timing

1. Run `tests/gpu/test_nano_four_reads.py` in the installed environment on MI210. Check aligned and shifted views at every matrix shape, bitwise FP32 and BF16, and zero spills. Stop on any difference.
2. Submit the same short English, code, French and maths inputs as 13041 simultaneously in forward and reverse order. Audit 26 prompt rows separately, including 64 tiled projections and 28 streamed calls each for expert W1 and W2. Exclude diagnostics from timing.
3. Check all 1,184 serial row products in A. In B require each of 296 projections exactly once at warm-up and again at capture. Count 224 tiled launches and 72 independent grids per body. Check the graph's cumulative `shared_bodies` and `shared_replays` deltas against observed phases. Require zero on A, eager inputs, larger buckets and partial drains. Use fresh captures for the clean worker.
4. Require serial and simultaneous state agreement, exact paired histories, recurrent and convolution state, attention indices, routes, greedy IDs and stops. Check the first seven steps against the full 63-step trace, chosen scores within 0.10 nat and exact rollback. Cancel three requests during decode, refill around the survivor, verify widths 4 → 1 → 4, isolated pages, reserved block, full release, invalidation and recovery. Stop on any unexplained difference.

Run two clean passes with fresh A1, B1, B2, A2 workers. For each arrival exclude one warm-up, then measure three uninstrumented bursts of four 64-token completions with 63 replays each. Report medians and ranges for 256 tokens divided by final completion time, each user's TTFT, decode over 63 intervals and completion, peak allocation and reservation, mapped cache and minimum free memory. For each matched launch pair and arrival require disjoint aggregate throughput ranges favoring B, at least 3% median aggregate gain, at most 1% median decode loss and 5% median TTFT increase per user, and no increase in peak allocation. Remove a rejected path. These results cannot count toward single-user #104 or #391.
