# M2.29 · Packed cache accounting · 23 December 2026

The [campaign](../../scripts/nano_c4_campaign.py) previously compared the sum of all 72 cache views with the allocator high water. Pinned vLLM [overlays groups](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_planning.py#L544-L591) in [one backing buffer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/utils.py#L604-L677). With default target-only BLHNC packing, a 1,408-token block contains 8 × 660 × 1,408 bytes of sparse storage. Four groups of eight 887,808-byte recurrent states alias that same block. Adding every logical view gives about 4.82 times the backing size. A large valid pool could therefore fail the old allocator check.

Keep `cache_bytes` as the logical sum for compatibility. The new `cache_storage_bytes` sums each underlying untyped storage once by device and base address, including allocation padding. `cache_allocations` counts distinct allocations. Addresses stay local. Compare backing bytes against **current** allocated bytes, then validate peak allocation, current and peak reservation, total and free memory. Keep the 40-layer, 72-view target requirement. The allocator high water still includes non-cache work.

This is a confirmed CPU reproduction of an accounting defect. It does not establish the cause of [MI210 job 11988](https://github.com/n1024829/vllm-mi250/pull/16#issuecomment-8000166695). The check runs after direct validation. A failure before that point, including a startup or graph error, needs a different diagnosis. Preserve the original evidence and inspect the private stage and exception first.

## Reproduction and scope

Run `python -m pytest --tier cpu tests/cpu/test_nano_c4_campaign.py` and `python -m pytest --tier draft_cpu tests/draft_cpu/test_nano_c4_fingerprints.py`. The [CPU tensor case](../../tests/draft_cpu/test_nano_c4_fingerprints.py) has a 4,096-byte padded allocation, 15,360 logical bytes and a simulated 6,000-byte peak. Invalid allocator readings, missing layers and zero free memory still fail. Separate storage per view remains available for isolated accounting tests.

The campaign requires one storage and one shared block count and byte stride. It checks the eight sparse pages cover each block exactly once and the backing size matches the block count times stride rounded once to 4 KiB. Reports include `cache_blocks`, `cache_block_bytes` and `cache_tail_bytes`. Overlapping sparse offsets, unequal block counts, excess backing tails or split storage invalidate the run. The integrations below predate this stricter check.

Stacked on [#16](https://github.com/n1024829/vllm-mi250/pull/16) at `857a5f78213788918b837170f646a0ae9bd7de6e`. The script and tensor-test diff also applied cleanly in detached integrations below. Counts cover only the C4 CPU files and fingerprint tests.

| Consumer | Base tested | CPU | Draft CPU |
|---|---|---:|---:|
| [#19](https://github.com/n1024829/vllm-mi250/pull/19) | `4b87bdfd4573ce739a1a53386a0afa0bef31d35e` | 50 | 10 |
| [#20](https://github.com/n1024829/vllm-mi250/pull/20) | `0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3` | 35 | 10 |
| [#21](https://github.com/n1024829/vllm-mi250/pull/21) | `b155267da3bc130c5be45118a3b835f331f1f62d` | 51 | 10 |

## Device handoff

Do not change scheduled heads or substitute this script into a pinned job. For a fresh build run the [five-stage campaign](2026-12-22-nano-c4-campaign.md) on one MI250 die, TP1, 120–180 minutes. Keep the same sealed workload and row-major expert settings, record the new commit, image, wheel and manifest, and use new output directories. Require actual body and head replays, exact IDs, stops, state and page fingerprints, score error ≤0.10 nat, mixed lengths, cancellation, refill, HTTP and two-slot rollback. Check one shared allocation and compare the measured backing against the runtime block count times byte stride, allowing only the documented ROCm 4 KiB tail. Investigate drift or unexpected allocations before timing.

After integration on a fresh #19 or #21 build repeat M2.29 on **that wheel**, then run the unfused M2.19 reference against its matching graph summary. Allow 100–160 additional minutes for the reference. Follow each consumer's own writer or finalist gates separately. A graph-only result cannot qualify those paths. On failure preserve private diagnostics, discard workers and caches, unset C4 and writer switches and restore the two-slot profile. Verify a known completion, single-row replay and HTTP recovery.
