# M2.29 and M2.4 · Nano graph lifecycle qualification · 22 December 2026

The [short check](2026-12-22-nano-c4-graph.md) remains available for diagnosis. The [campaign](../../scripts/nano_c4_campaign.py) covers M2.4 eviction and recapture in the same engines. Its CPU simulation checks cancellation and refill in both orders, rejects stale output, incomplete recovery, changed tokens or scores, and fails closed on inconsistent restart and HTTP evidence. Device execution remains open.

## Reproduce

Build and install the exact PR wheel and [prepare the sealed kit](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline). Use the pinned offline image, the tokenizer bind mounts from the kit launcher, a read-only target and a new writable evidence path outside Git. Record the commit and image digest. From the checkout inside a single Slurm allocation with one visible MI250 die run

~~~sh
python -m scripts.nano_c4_campaign "$MODEL" "$KIT" "$MANIFEST_SHA256" "$OUT"
~~~

Budget 120–180 minutes including both HTTP restarts, subject to cold storage and recapture cost. Allow 60 minutes per stage within the allocation. Preserve the Slurm device assignment. Stop on any mismatch or timeout and release the allocation, including any remaining server workers. Never resume a partially populated output directory.

## Required observations

- Two fresh direct engines run the original four simultaneous completions in both orders and the extended five-prompt oracle. Compare IDs, finishes and each score within 0.10 nat. Compare final live convolution and recurrent rows plus the last sparse key, scale and value writes at eight decisions byte for byte against isolated requests. The sorted signatures tolerate scheduler permutation.
- Require actual head and body replay, drain to one, live cancellation and reversed refill. Force eviction and width recapture with prefixes of 125 and 2,045 tokens crossing 128 and 2,048. Pair each synthetic prompt separately with three 64-decision requests, including the sealed 4,088 + 8 regression. Require simultaneous C4 body and head replay in each group and compare against isolated outputs in both orders. The 512-token scheduler budget can otherwise drain an eight-decision request before all four prompts finish prefill. These synthetic prompts cannot establish long-context quality.
- Inspect peak allocated and reserved memory, free memory, logical cache bytes and transient allocator use. Transient use includes other allocations and is not an isolated scratch measurement. Investigate unexpected growth across launches.
- Verify HTTP completion, chat, context overflow rejection and subsequent recovery at four slots. Unset C4 by restoring its zero setting in a fresh standard two-slot engine. Check scheduler capacity, single-row replay, known outputs and HTTP again. If rollback fails, discard processes and reload the last qualified wheel and profile.
- Require a new `summary.json` with all five successful stages. This untimed check makes no performance claim. Keep the draft open for hardware review. Run matched timings separately after correctness.
