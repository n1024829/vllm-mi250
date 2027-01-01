# Test packed sparse attention during four-request Nano prefill

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/522#issuecomment-8283424476)

The [installed recurrence control](2026-12-31-nano-installed-recurrence.md) took 168.63–169.22 seconds for all four requests to receive a first token across four cell medians. The worst delivery gap exceeded five seconds. The candidate reuses one FP32 buffer for keys and values and processes up to 64 queries per slice. The control gathers eight rows at a time. Whether the change reduces the last wait on MI210 remains open.

## One change per worker

Use the [four-slot settings](../models/mistral5-nano.md#experimental-four-slot-recurrence) on one MI210 with TP1, 4,096 context, 512 scheduled tokens, scalar indexing and no prefix reuse or speculation. Keep the single-request prefill switch off. Set only `VLLM_CDNA2_NANO_PREFILL_KERNEL` differently between workers.

| Worker | Value | Post-selection attention |
| --- | --- | --- |
| A | `wide16_expert128_recurrent` | Ordered gather |
| B | `wide16_expert128_recurrent_sparse` | Packed on eligible batches |

Eligibility uses the total scheduled rows, unlike the per-request recurrence window. Require 17–512 rows outside capture and a rounded key width of at least 64. Write pages and run the scalar selector first. Preserve causal order through 2,048 keys even beside a longer peer. Above that boundary preserve the selected order. A one-token continuation inside an eligible batch shares the launch and keeps its own length and table. Separate one- and four-row graphs, small buckets, projection tiles, expert layout and recurrence stay unchanged. Exclude private overrides, #514, #520 and the rejected #173 schedule.

## Gates before timing

1. Run `python -m pytest --tier gpu tests/gpu/test_nano_c4_sparse.py` against the installed wheel. Require identical selected IDs, masks, FP32 live scores and probabilities, BF16 output words and page bytes. Include poisoned padding, a partial second slice, remapped pages and three new owners alongside the continuing request.
2. Repeat the 13036 installed controls in both orders. Check layer dispatch independently of the combined prefill counter. Match frozen IDs, stops, top two, histories, routing, residuals, state, selected indices and first decode. Enforce the 0.10 nat chosen-score limit and preserve stricter exact controls. Check isolation, cancellation, release, refill, 4 → 1 → 4 recovery and fresh A rollback. Stop on any broken invariant or unexplained difference.
3. Audit the 13057 schedule. Both arms should retain 1,120 recurrence calls. Across the eight sparse layers expect 248 packed calls of 512 rows and eight of 48 rows in B, zero in A. This gives combined counter deltas of 1,376 and 1,120. Reject a schedule mismatch and investigate it before timing.

## Decision

Use fresh A1 B1 B2 A2 workers, each with forward and reverse arrival. Submit four 3,968-token prompts before stepping and request 128 outputs each. Exclude audit and one warm-up, then take three clean bursts per cell. Report median and range by request for TTFT, completion and decode, plus last TTFT, worst delivery gap, elapsed time, aggregate rate and allocated and reserved peaks.

Pair A1 with B1 and A2 with B2 by arrival. Require at least 5% lower median last TTFT and disjoint faster ranges in every pair. Allow at most 5% worse individual median waits, completions or worst gap. Require at least 95% of control aggregate rate and at most 256 MiB higher peak allocation. Remove a losing path. Restart with A, rebuild caches and graphs and repeat the controls for rollback. Keep timing diagnostic pending #105, ADR 0002 and two clean qualification passes. The single-request #391 target is separate.
