# M2.29 · Four-request Nano graph decode · 22 December 2026

**CPU preparation only. Hold C4 performance tests.** The [earlier graph comparison](2026-12-21-mi210-followup-results.md) exercised single-request replay. Four-slot capacity, capture, parity and sustained memory use on gfx90a remain unverified.

## Enable only for qualification

Use the [locked 4K setup](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) on the PR commit. Use its wheel, inputs, tokenizer mount and pinned runtime. Retain TP1, BF16, 4,096 positions, 512 scheduled tokens, chunked prefill, no prefix caching and no speculation. vLLM still needs `enforce_eager=True` for the host scheduler. The Nano target captures its own graphs.

The [untimed check](../../scripts/nano_c4_graph.py) overrides the two-slot setting in memory with `max_num_seqs=4`. It sets `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1`, `VLLM_CDNA2_NANO_C4=1`, `VLLM_CDNA2_NANO_PREFILL_4K=1` and `VLLM_CDNA2_NANO_FUSION=off`. Leave the standard profile and paired runner unchanged. M2.18's writer policy needs separate integration with capture before any C4 comparison.

## What counts as replay

One resident body and one vocabulary graph serve one to four live requests. Batch size changes drain both graphs. Crossing the longest request's 128, 2,048 or 4,096 capacity replaces only the body. The first eligible call warms each new graph on a real token. The next captures and replays it. Changing request order refreshes page tables, lengths, write slots and recurrent indices in place. Each row advances a separate convolution history and recurrent state. Vocabulary projections preserve the single-row reduction order.

Prefill, mixed batches, padding and observation bypass replay. Missing metadata can also prevent capture. Check `body_replays[4]` and `head_replays[4]` deltas independently. Total replay counts can include smaller batches. A capture or replay failure requires a fresh engine because state may already have changed.

## Device qualification still required

Budget an estimated 15 minutes for the first check and 60 more for extended coverage and rollback on one allocated MI250 die. Submit through Slurm with the pinned image and approved device assignment. Inside the allocation, run from the checkout with the verified wheel installed and the manifest digest recorded during preparation.

~~~sh
python -m scripts.nano_c4_graph "$MODEL" "$KIT" "$MANIFEST_SHA256"
~~~

1. Check simultaneous English, code, French and maths completions in both arrival orders. Require exact IDs and stops and at most 0.10 nat error per committed token against the sealed eight-decision reference. Require six four-row body and head replays each on first use and seven each after clearing caches and reversing arrivals. Reject any smaller replay during either batch. These short prompts do not exercise long prefill.
2. Before qualification, repeat on two fresh engines. Check full reference decisions, 128/129 and 2,048/2,049 transitions, mixed lengths up to 4,088 + 8, cancellations, slot permutations, drain to one, refill and HTTP recovery. Compare each request with isolated graph decode. Check routes, page writes, recurrent state, cache and scratch headroom, peak memory and repeated recapture. Long-context agreement alone cannot establish quality.
3. Roll back by stopping the engine, clearing the C4 switch and restoring two slots. Reload with fresh caches and the same graph and prefill settings. Recheck a known completion, single-row replay, health and rejection of four-slot admission. Leave production unchanged.

Record commit, wheel SHA256, image, hardware, settings, replay deltas and results before review. Keep raw evidence outside Git. After qualification, require verified warm graph replay in both arms of matched C4 comparisons. Separate first capture, prefill and drain from steady decode and report both launch orders, median and range.
