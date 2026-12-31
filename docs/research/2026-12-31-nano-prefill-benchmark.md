# Single-request Nano 4K prefill on MI210

31 December 2026 · [Issue #377](https://github.com/n1024829/vllm-mi250/issues/377)

Measure **prompt tokens divided by seconds to first token**. Report the two inputs separately. The [production baseline](https://github.com/n1024829/vllm-mi250/milestone/2) requires at least 500 prompt tokens/s and the [performance milestone](https://github.com/n1024829/vllm-mi250/milestone/3) requires at least 1,500. The [short decode benchmark](https://github.com/n1024829/vllm-mi250/issues/104) retains its own prompts, natural stopping and scoring.

## Inputs and time budgets

Use one MI210 at TP1, one active request, the locked Tekken tokenizer and publisher checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`. Set the context limit to 4,096 including outputs. Disable prefix reuse and MTP. Use greedy sampling, no logprobs or detokenization during timing, and ignore EOS to fill the context. Keep the 512-token schedule for the matched baseline. Report any schedule change as an explicit experimental variable.

| Fixture | Prompt tokens | Output cap | Last chunk after seven full chunks | TTFT at 500 | TTFT at 1,500 |
|---|---:|---:|---:|---:|---:|
| `boundary-4088` | 4,088 | 8 | 504 | 8.176 s | 2.7253… s |
| `natural-3968` | 3,968 | 128 | 384 | 7.936 s | 2.6453… s |

Regenerate the token IDs with [the pinned fixture builder](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/scripts/nano_prefill_compare.py#L109-L145). Both fixtures include BOS. The boundary repeats sealed examples. The natural fixture repeats a tokenized passage, so neither measures independent long-context quality. Check SHA-256 of the compact JSON integer array using [digest](../../src/vllm_cdna2/io.py).

| Fixture | SHA-256 |
|---|---|
| `boundary-4088` | `da0a6d7cd4d03bfa65931518e47b82be8a5cab1eb0992eba254ece6cedf5577f` |
| `natural-3968` | `2e1ff8d165770b45b59a3f6b5fcafa00fcc368bdc1f8a8465cb8692f561c542f` |

## Run and score

1. Declare the candidate, strongest qualified control, intended dispatch and [numerical checks](../decisions/0002-numerical-qualification.md) in advance. Verify output IDs, length stops, state, graph replay and dispatch outside timing. Complete applicable held-out quality checks before qualification. Record experimental controls separately.
2. Launch fresh workers in order A1, B1, B2, A2. A is the control and B the candidate. Run the boundary first in each worker. For each fixture reset request and cache state, warm the graph once, then take three trials without profiling or dispatch instrumentation with fresh request state. Reject captures in timed trials. Record the actual chunk sizes, memory peaks, hardware contention, build identifiers and settings.
3. Use [the request clock](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/scripts/nano_prefill_compare.py#L1131-L1175) with scoring disabled. Compute TTFT and prompt tokens/s from the host clock. The [standard timing loop](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/scripts/nano_prefill_compare.py#L1529-L1546) also enables device events because [receipt validation](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/scripts/nano_prefill_compare.py#L479-L482) requires a positive `device_prefill` no greater than elapsed time. This separate diagnostic does not enter either headline metric. Synchronize before timing. Start immediately before `engine.add_request` and take the first timestamp just after the first `engine.step()` that returns a token. This includes scheduling and first-token delivery inside the engine. Exclude tokenization, model loading, warm-up and network transport.
4. Calculate the rate for each measured request using its actual input count. Report median and min–max of rates and TTFT per arm and fixture. Compare B1 with A1 and B2 with A2. Apply the target to each unrounded candidate median independently. Report decode separately as `(output count - 1) / (last token time - TTFT)` using elapsed seconds from the same start.
5. For qualification repeat the complete comparison in a second clean pass. Restore the control, rebuild its graph and verify outputs and state again. Report regressions and keep MTP checks separate.

## Diagnostic replay of job 13051

The [original MI210 report](https://github.com/n1024829/vllm-mi250/blob/3211329a97781abd87cad764920ac62046c063f2/docs/research/2026-12-31-nano-packed-softmax.md) records the exact build, settings, memory, output checks, decode rates and rollback. A used the packed vector softmax. B changed only single-row decode. Job 13051 used the same host clock with scoring and device events disabled in a separate worker with its own receipt checks. Its records lack the device timing required by the standard validator. The table recalculates rates from all 24 measured first-token times after excluding eight warm-ups. Values show median (minimum–maximum).

| Inputs | Arm | TTFT in seconds | Prompt tokens/s |
|---:|---|---:|---:|
| 4,088 | A1 | 14.026 (14.020–14.028) | 291.463 (291.425–291.587) |
| 4,088 | B1 | 14.017 (14.016–14.021) | 291.647 (291.559–291.667) |
| 4,088 | B2 | 14.017 (14.014–14.021) | 291.644 (291.559–291.713) |
| 4,088 | A2 | 14.025 (14.022–14.031) | 291.479 (291.347–291.543) |
| 3,968 | A1 | 13.819 (13.817–13.821) | 287.144 (287.109–287.174) |
| 3,968 | B1 | 13.803 (13.802–13.804) | 287.475 (287.455–287.500) |
| 3,968 | B2 | 13.821 (13.820–13.822) | 287.093 (287.083–287.125) |
| 3,968 | A2 | 13.814 (13.813–13.815) | 287.238 (287.217–287.265) |

Both candidate medians on each input fall below 500. The faster decode in this experiment leaves the prefill gap essentially unchanged. These measurements cover one comparison in a private worker. Production evidence still requires an installed comparison against the qualified control, applicable held-out checks, two clean passes and verified rollback.
