# M3.2 · Flash draft replay · 23 December 2026

The [CPU replay](../../src/vllm_cdna2/models/mistral5_flash/replay.py) accepts only the [verified M3.1 fixture](https://github.com/n1024829/vllm-mi250/blob/792ac673525f5764a273427b72d4da4ef941d64e/docs/research/2026-12-22-flash-history.md#real-trace). Four input positions supply one depth-one verification window. Even a successful match cannot estimate acceptance on other prompts.

## Reproduction

Use CPU PyTorch and the draft extras. Set FLASH to the existing Flash folder with the locked headers, index, params, draft samples and full draft segments. Its parent holds tekken.json. Set HISTORY to the verified private folder containing manifest.json and history.safetensors. Keep reports private. There is no download path or need to reload the 1,044 target ranges.

~~~sh
python -m pytest --tier draft_cpu tests/draft_cpu/test_flash_replay.py
python -m vllm_cdna2.models.mistral5_flash.replay "$FLASH" "$HISTORY" "$PRIVATE/replay.json"
~~~

The runner checks both published SHA256 values, the draft manifest, the combined header and draft lock used by M3.1, the shared tokenizer and output rows. The last target state at position i predicts token i+1. Together they produce draft KV row i and a proposal for i+2. Require exact greedy IDs and log probabilities within 0.0001 nat of both recorded scores.

Compare the prepared contiguous replay with eager execution using a mutable sparse cache. Accept only the first consecutive matches. Emit the target correction or bonus, discard provisional state, then rebuild using the teacher pairs. Every live BF16 KV and FP8 index row must match a separate cache that never saw the proposals. The report gives the (width, accepted) pairs, remaining target-only tokens and committed row count. No prompt or generated IDs are written.

[Reduced tests](../../tests/draft_cpu/test_flash_replay.py) retain the 256-wide attention head, packed expert matrices, post-attention routing and shared vocabulary. They exercise all rejection locations and full acceptance at depths one to three, including continued execution and stale index injection. These synthetic decisions provide no empirical acceptance or speed data. The private fixture was unavailable during development.

The mutable path now retains the first teacher-derived row of every window, saving one repeated draft preparation per round even on rejection. All provisional rows are discarded. Compare the retained row with an independently rebuilt clean history before continuing. Reject nonfinite prompt states, impossible recorded score bounds and an inconsistent acceptance summary.

## Capacity and gates

The [existing estimate](2026-12-19-mistral-5.md#memory-planning) gives about 48.6 GiB of weights per 64 GiB die when splitting experts, vocabulary and FFNs eight ways. The new report uses audited header sizes and counts the weights once per die, reserves recurrence snapshots per user and rounds each user's context plus three lookahead rows to 16-row blocks. It compares 1, 2 and 4 independent requests at 8K and 256K. Negative remaining bytes rule out a plan. Positive headroom still has to cover runtime, scratch, allocator, collectives and layout overhead.

This offline change requires zero GPU minutes. Stop on any mismatch, retain the private diagnostic and return to the [synthetic controls](2026-12-19-mistral-5.md). No Flash serving path or TP8 device launcher is registered. Before a future device experiment require the private replay, a reviewed TP8 implementation and per-die measured headroom. Then require two clean parity passes, matching routes, decisions and restored state, real acceptance and rejection recovery on longer trajectories, followed by both timing orders with medians and ranges. Roll back by disabling drafting, clearing state and revalidating the eager target. Keep serving disabled.
