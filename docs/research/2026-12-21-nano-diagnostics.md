# M2.16 · Synthetic Nano checks · 21 December 2026

The [diagnostic](../../scripts/mi210_nano_diagnostics.py) tests the graph controller and prefill kernels independently of the checkpoint. It has no serving entry point and collects no timing evidence. Keep the production switches unset.

## Admission

After separate approval only, verify the published driver and wheel in the private run manifest. Use one supervised, offline, disposable container per case, on one idle MI210 with the pinned ROCm image and no model mount. Keep the driver and wheel read-only. Disable plugin registration and interpreter mode and clear all Nano flags. Set `CASE` to `graph` or `prefill`. Pass the verified wheel digest and the fixed work deadline from the host. Allow up to ten minutes per case plus teardown reserve. The host must enforce the deadline independently, including on a stalled launch.

~~~sh
python -B /probes/mi210_nano_diagnostics.py --approved-synthetic \
  --case "$CASE" --stop-epoch "$WORK_END" --wheel "$WHEEL" --sha256 "$SHA256"
~~~

- **Graph (#8).** Use real HIP capture, body and head replay, sparse page writes and GDP slot commits around a synthetic embedding update and vocabulary slice. Alternate two slots starting in each order. Exercise 128/129, 2,048/2,049, 4,095/4,096 and a return to the short bucket. Replace each backing store separately and require eager fallback, fresh warmup and resumed replay. Reinitialize a recurrent slot before reuse. Compare hidden and head outputs, both recurrent slots, history and final cache bytes against eager. These are controller transitions on supplied metadata. They do not simulate scheduler cancellation or allocation pressure.
- **Prefill (#9).** Compare 17, 504 and 512 rows of the chunk recurrence to the ordered token loop, including zero vectors, every BF16 readout and final FP32 memory. Compare live FP32 scores for 256/257 keys, poisoning unused inputs. Check the full attention path with mixed short and long histories through 2,049, null padding, stale page bytes, a tie at the sparse cutoff and CPU-packed cache bytes. Compare batched router logits, gains and IDs to row-at-a-time launches, including tied biased ranking. These tests use synthetic tensors and leave optional fusion and wave64 decode off.

Each comparison runs control → candidate → control with the same inputs. Require exact bytes, finite reference outputs, real dispatch and a successful rollback. Require both graph records or all six prefill records, the matching wheel, final completion, healthy release and the original host checks. A classified difference after a clean rollback returns 1. A cooperative yield before another comparison returns 75 and leaves the case incomplete. Validate the matching terminal receipt for either code. Missing evidence, bad control, unexpected exception, capture error or deadline violation must never count as a pass. Discard the container and caches after each case.

CPU tests exercise admission, rollback fault injection, frozen replay with real CPU page writes, sparse cutoff selection and the score boundary through Triton's interpreter. They cannot establish hardware parity. Full checkpoint traces, scheduler eviction, 4,032 + 64, sustained graph residency and end-to-end routing still need model-level evidence.
