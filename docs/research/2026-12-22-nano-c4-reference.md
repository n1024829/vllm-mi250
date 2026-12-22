# M2.19 · Unfused four-slot control · 22 December 2026

This draft extends M2.29 with an explicit eager reference. No writer fusion, speculation or arithmetic change. Four slots without graphs require both `VLLM_CDNA2_NANO_C4=1` and `VLLM_CDNA2_NANO_C4_REFERENCE=1`. The runner sets both only in the eager child. Defaults remain unchanged.

## Hardware procedure

Build and install this branch's wheel, seal the [4K kit](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) and run the [five-stage graph qualification](2026-12-22-nano-c4-campaign.md) on this build. Reserve one MI250 die in the pinned offline image. Keep the device assignment and tokenizer binds. Record the head, image and wheel digests. Use fresh output directories outside Git. Inside the allocation run

~~~sh
python -m scripts.nano_c4_campaign "$MODEL" "$KIT" "$MANIFEST_SHA256" "$GRAPH_OUT"
python -m scripts.nano_c4_reference "$MODEL" "$KIT" "$MANIFEST_SHA256" "$REF_OUT" \
  --graph-summary "$GRAPH_OUT/summary.json"
~~~

Budget 120–180 minutes for the prerequisite and 100–160 more for the reference. Split allocations at the summary if needed. Storage, graph recapture and four-slot memory fit are unmeasured. Stop on any failure. Preserve logs and discard the affected processes. For manual rollback unset both C4 variables, disable fusion, and restart the two-slot graph engine with empty caches. Check a known completion, single-row replay and HTTP recovery.

## Evidence

The [runner](../../scripts/nano_c4_reference.py) requires matching wheel, manifest, five stages and rollback. Before timing it starts separate eager and graph processes, checks unfused writer calls, opposite orders against the extended oracle, live cancellations, drain and refill, mixed lengths and the sealed 4K boundary. Require exact tokens and stops, finite score differences within 0.10 nat, real prefill and the expected replay status. Review cache payload, peak allocation, reservation, free memory and transient high water. The latter includes temporary allocations beyond scratch.

For scheduling cost only, compare the same four requests serially and concurrently on an unfused graph engine. Use serial then concurrent and the reverse, with reversed request order in the second pair. Exclude warmup, require exact steady replay counts for both graphs, and reject recapture or output drift. Report each arm's median and range over three trials for aggregate throughput and each user's first-token time, completion latency and decode rate. The maximum of three is descriptive, not a percentile estimate. The final two-slot restart must pass before retaining the summary. Keep raw observations private. No writer speedup is inferred.

CPU simulations cover stale graph evidence, wrong manifests, changed devices, order drift, incomplete samples and missing rollback. The pinned runtime must still exercise scheduler admission, and hardware must establish actual execution, memory headroom and timings before review.
