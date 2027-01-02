# Who captures Nano decode on the pinned runtime?

Keep the eager vLLM host and the plugin's manual replay. The [TP1 comparison](https://github.com/n1024829/vllm-mi250/issues/471#issuecomment-8280833813) stopped at admission. None of the requested alternative owners can run the same kernels under the current guards. There is no new GPU result.

## Ownership on 1 January 2027

Checked main `441a25f` with [locked vLLM](../../src/vllm_cdna2/data/runtime.lock.json) 0.35.0+rocm101 and PyTorch 2.13.0+rocm10.1.0. The model bindings require eager BF16 before device access or weight allocation. Eager refers to the host. The plugin can still capture the body and vocabulary projection separately through [DecodeGraph](../../src/vllm_cdna2/models/mistral5_nano/decode_graph.py).

| Requested path | First constraint |
|---|---|
| [Narrow target](2026-12-31-nano-narrow-two-pass.md) | The plugin owns one-row decode. The narrow panel configuration requires that graph. Disabling it also removes the fixed-kernel control. |
| [Official depth-one M](2026-12-30-nano-native-short.md) | The target owns two-row verification with batched GDP. The one-layer draft has one registered sparse cache layer and no plugin graph. Keep the ordinary vocabulary projection. |
| Compile the target and keep manual replay | In the pinned wheel, `VllmConfig.__post_init__` sets both compilation and graph mode to `NONE` under `enforce_eager`. Clearing that flag fails [Nano construction](../../src/vllm_cdna2/models/mistral5_nano/integration.py) with or without manual replay. |
| Managed decode-only capture | The same eager constraint applies. The sparse metadata builder also reports `AttentionCGSupport.NEVER`. Do not wrap manual capture in another graph. |
| Independent draft capture | The GPU runner passes its resolved graph mode into the speculator. The first proposal uses the draft prefill manager. At depth one, both capture and proposal return before multi-step decode. A separate decode graph would never serve this proposal. |

For the last row, follow `v1/worker/gpu/model_runner.py` into `spec_decode/target_dependent_ar/speculator.py` and `spec_decode/autoregressive/speculator.py` in the locked wheel. Count actual replays separately from manager construction.

## Device-free checks

Run the following inside the pinned runtime with devices hidden.

~~~sh
python -m pytest --tier runtime_cpu tests/runtime_cpu/test_nano_decode_graph.py
python -m pytest --tier draft_cpu tests/draft_cpu/test_nano_decode_graph.py tests/draft_cpu/test_nano_mtp_replay.py
~~~

A separate offline `EngineArgs.create_engine_config()` check used the Nano HF sidecar, the qualification settings at depths zero and one, skipped tokenizer initialization and requested `VLLM_COMPILE` with `FULL_DECODE_ONLY`. Both resolved to `NONE` for both modes. The draft model inherited eager execution. The device-free image needed an explicit CPU device type and the repository's torch-first registry bootstrap after an empty device string and a duplicate LLVM option registration. This checks configuration only.

The binding tests substitute device properties and weight storage. The replay fixtures use synthetic state to check bucket changes, cancellation, slot reuse, invalidation and rejection recovery.

A separate CPU probe traced only the admission decision with `torch.compile(fullgraph=True, backend="eager")`. Pass prebuilt per-layer metadata to `capacity` with one request, a 256-position page, maximum length 16 and ends [16] or [15, 16]. Try live reads at both widths and `validation_reader` at width one. The eager control selects the 128-position bucket for decode and falls back when the prefill bit changes.

All three traces re-entered the cached layer configuration reader and stopped at `_io.text_encoding`. Supplying the same layer inventory as a precomputed tuple isolated a second blocker in all three cases. The branch on `read(prefilling).item()` needs a live value. A final one-token prefill and decode can have the same shape. Freezing that decision risks writing the wrong state. This probe covers the host check only. Compilation of an isolated tensor body remains untested.

## Reopening the comparison

Require a supported compilation boundary that keeps metadata checks and invalidation live, and a single graph owner for each path. Verify the actual first draft proposal separately. Keep [the adapter inventory](https://github.com/n1024829/vllm-mi250/issues/70) and runtime decision separate. Restore the original eager profile in a fresh worker and rebuild graph and cache state for rollback. No runtime, kernel or default changed here.
