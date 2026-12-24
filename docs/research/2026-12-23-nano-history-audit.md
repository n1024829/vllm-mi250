# M2.1 · Audit the extended Nano histories · 23 December 2026

The [64-decision reference](../../src/vllm_cdna2/models/mistral5_nano/reference_4k.py) extends the original eight decisions. Its generator and [M2.2 replay](2026-12-20-nano-mtp-replay.md) share the FP32 vocabulary implementation. An [independent CPU audit](../../src/vllm_cdna2/models/mistral5_nano/history_audit.py) recomputes all 320 decisions from the archived BF16 hidden rows. This isolates readout error without regenerating target layers or downloading weights.

## Offline checks

Use CPU PyTorch with the draft extras and fresh private output paths. DRAFT_ROOT is the locked Nano draft with its headers, index, samples, segments and Tekken in the parent directory. KIT contains nano-plan.json, original.json and reference.json. CAPTURE is the original M2.2 directory. The hidden file must match the [published digest](2026-12-20-nano-mtp-replay.md#evidence-and-reproduction).

~~~sh
python -m pytest --tier draft_cpu tests/draft_cpu/test_nano_history_audit.py
module=vllm_cdna2.models.mistral5_nano.history_audit
python -m "$module" readout "$DRAFT_ROOT" "$KIT" "$CAPTURE" "$PRIVATE/scores.json"
~~~

The last prompt row predicts decision one. For each 1,024-row vocabulary tile, multiply all selected hidden rows by the shared BF16 head in FP64 and merge log partitions in FP64. The widened head tile is 24 MiB. Ties retain the smallest vocabulary ID. Keep the [publisher weights](../decisions/0001-preserve-publisher-precision.md) and the original generator unchanged.

Require all IDs and finishes and at most 0.10 nat absolute error per decision. Review maximum gaps separately for decisions 1–8 and 9–64, minimum top-two margin and the one-based decision locations. A small margin indicates sensitivity to arithmetic order. Synthetic tests cover 320 decisions at reduced width, a late score-only failure, cross-tile ties and poisoned rows. The private capture was unavailable for this study.

## Trace diagnosis

For two complete [M2.2](https://github.com/n1024829/vllm-mi250/pull/14) target-1 directories with matching checkpoint identity, use the independently recorded identity digest from qualification. These are serial controls with 64 decisions per prompt. The eight-decision trace and speculative windows have different layouts.

~~~sh
python -m "$module" traces "$BASE_CONTROL" "$OTHER_CONTROL" "$IDENTITY" "$PRIVATE/first.json"
~~~

Use the public `tests/fixtures/nano-4k` kit or pass `--kit` with its verified copy. Keep each producer's trace and both long-pass case files beside its receipt. Recompute pass digests and errors, compare the trace outputs against the locked reference, then validate all 44 layers at every step even after finding a mismatch. A hard-linked result cannot serve as a second run. Separate files alone cannot authenticate run provenance. The report identifies the first changed decision, layer and fields per case. A change exits nonzero. No token, activation, route ID or cache payload is exported. Keep the original evidence and this report private.

For a first change in route order compare router bias, sigmoid and stable selection with the same incoming residual. For a changed recurrent fingerprint with matching convolution history, compare the projected inputs, beta, [decay table tail](2026-12-20-nano-4k-mi210.md) and FP32 update order. Fingerprints alone cannot attribute a cause. Sparse KV, index keys and scales are separate checks. These diagnostics cannot certify hardware, qualify an incomplete control or replace paired launches. Roll back by omitting the audit. Zero GPU minutes are required.
