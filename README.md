# vLLM on AMD Instinct MI210 and MI250

This project runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) using **stock vLLM 0.35.0 on ROCm 10.1**. An experimental plugin provides AMD model and quantisation support without rebuilding vLLM.

**Mini runs on one MI210, but production accuracy remains unverified.** The parity build passed the short score and isolation checks. Two responses exceeded the original output limits. [Follow-up tests](prompts/mi210-diagnostics.md#device-results-on-13-december-2026) reproduced both cutoffs and confirmed how much more space the model used. MI250 hardware validation is pending.

Ordinary decoding is the default. [DSpark](TESTING.md#mini-parity-and-dspark) is an optional speculative decoder that proposes seven tokens at a time for Mini to verify.

[Quick start](#quick-start) · [MI210 results](#mi210-results) · [Next session](#next-mi210-session) · [Open work](TASKS.md) · [Test protocol](TESTING.md) · [Runtime and patch policy](#runtime-and-patch-policy)

## Quick start

Use Python 3.10 or newer in a virtual environment. From the repository root, install the test dependencies, inspect the local environment and run the focused Mini and DSpark controller tests. These checks need neither a GPU nor model weights.

```sh
python -m pip install -e ".[test]"
python -m cdna2 doctor
python -m pytest --tier cpu tests/tiers/cpu/test_mini_parity.py
```

To inspect the 17 planned jobs without launching them, run `python scripts/parity-handoff.py plan`. The [offline rehearsal](TESTING.md#mini-parity-and-dspark) exercises the controller with synthetic requests. See [test tiers](TESTING.md#run-the-pytest-tiers) for the full CPU suite and hardware requirements.

### Build the plugin

```sh
python -m cdna2.stage --profile stock
```

This builds the baseline plugin wheel from the [vendored AMD modules](vendor/cdna2_inkling) and writes the wheel, build manifest and extracted `site/` to `staging/plugin/`. Add `--offline` when the build tools are cached. Choose a fresh `--output` directory for a different build.

For the MI210 comparison, follow the [paired build instructions](prompts/mi210-parity.md#prepare-offline). They use Git to apply the diagnostic patch and produce separate `measured` and `mini-parity` sites. Only target attention differs between the two backends. The [Linux staging guide](READINESS.md#linux-staging-gate) covers the pinned image and checkpoint.

## MI210 results

The rates below are median decode tokens per second for one request at a time. Each experiment used its own control. The eager DSpark result does not establish a speedup over ordinary graph decoding.

| Experiment | What happened | What remains open |
|---|---|---|
| [12 December 2026 · ordinary graph decode](READINESS.md#optimised-two-warp-decode-on-one-mi210) | The optimised build reached **37.66 tokens/s** against a paired 21.68 tokens/s control. All timed and warmup output IDs matched. | Both builds passed 8 of 11 detailed tests. Matching IDs alone did not establish numerical accuracy. |
| [13 December 2026 · matched short graph runs](prompts/mi210-diagnostics.md#short-graph-comparison) | The same 1,024/128 test reached **37.61 tokens/s** on measured and **35.54** on Mini parity. All 2,048 generated IDs matched E on each build. | Parity passed 11/11 low-effort prompts, measured 10/11. Three original model checks still fail on parity. |
| [13 December 2026 · temporary attention correction](READINESS.md#mini-and-dspark-on-13-december) | All 370 architecture cases passed. Eager and graph modes each passed 10 of 14 model tests. | Score gaps at positions 2 and 6 reached 0.16452 and 0.05476. Recall, no-tool output and named-tool validation also failed. |
| [13 December 2026 · DSpark with the temporary correction](READINESS.md#mini-and-dspark-on-13-december) | Eager DSpark reached **23.210 tokens/s** against 4.179 tokens/s for ordinary eager decoding. All 2,048 output IDs matched. | Median time to first token increased by 242 ms. The graph comparison was incomplete. |
| [13 December 2026 · Mini parity](prompts/mi210-diagnostics.md) | All 16 winners agreed in eager, graph and unsplit checks. The worst score gap was 0.00000775. Recall and named tool choice passed. | Each model mode passed 11 of 14 tests. Screening case 5 with effort none truncated with caching both off and on. The no-tool request also truncated. DSpark remained blocked. |
| [13 December 2026 · response diagnostics](prompts/mi210-diagnostics.md#device-results-on-13-december-2026) | With caps of 320 and 192, the same prompts finished at 258 and 173 tokens. All four mode and cache combinations preserved both prefixes. | Direct text continuation fit the initial budgets but missed one recall answer in all four combinations. The original results stand. |
| [13 December 2026 · fresh requests](prompts/mi210-diagnostics.md#held-out-requests) | All 12 requests finished with larger budgets. Direct questions yielded 18/18 exact symbol responses across three budgets, with zero tool calls. | Requests to call a disabled function included the symbol in only one of six replies at each budget. Score answer content and tool policy separately. |
| [13 December 2026 · 256K history](prompts/mi210-diagnostics.md#long-context) | On the measured BF16 build, setting `--prefix-cache-retention-interval 16384` changed the same follow-up from 0 to 262,144 cached tokens. Total latency fell from 454.82 to 5.65 s with identical output IDs. | One synthetic shared history. Check actual chat boundaries, retained memory and accuracy before deployment. |
| [13 December 2026 · cached decode](prompts/mi210-diagnostics.md#long-context) | With 262,144 cached tokens, 512 new inputs and 256 generated tokens, the measured build reached **27.88 tokens/s** and Mini parity reached **20.39 tokens/s**. | Both retrieved all four codes. Generated IDs differed between builds. The 1M run was cancelled before the first stream completed. |

<a name="phase-b--on-the-rented-mi210-server"></a>

## Next MI210 session

Start with the [five original response checks](TASKS.md#next-steps-after-the-13-december-2026-merge). The [23-job budget plan](prompts/mi210-diagnostics.md#budget-diagnostics-alongside-other-tests) lets independent tests continue while the response results are reviewed on CPU. Keep the [scheduler repeat](prompts/mi210-diagnostics.md#prefill-scan-results), [paired prefill](MINI-PREFILL.md) and end-to-end [expert fusion](MINI-FUSION.md) experiments separate.

For a DSpark-only decision, use the [short plan](prompts/mi210-diagnostics.md#short-dspark-plan) on **one 64 GiB MI210, TP1, BF16 KV cache, a 4,096-token context and offline containers**. The first chat job checks the original 256-token JSON and 128-token no-tool limits and measures shorter thinking on the same prompts. Either original cutoff blocks all subsequent jobs in that short plan. Before starting a rental, obtain fresh authorisation, record the actual UTC deadline and verify shutdown arrangements.

1. **Verify the environment.** Check the image, Mini weights, plugin sites and all archive checksums. Use the [diagnostic supervisor](scripts/mi210/diagnostics.py) for the budget plan or the [reasoning supervisor](scripts/mi210/reasoning.py) for the short plan. A missing 54-tensor MTP draft checkpoint blocks only the DSpark jobs.
2. **Check ordinary Mini.** Run registration, attention and GPU tests, then compare eager, graph and unsplit traces. Require greedy, streamed and teacher-forced token IDs to agree at all 16 positions, score gaps below 0.02 and isolation gaps below 0.10. Check both cache settings, all 11 low-effort prompts and all four tool choices. Keep the original recall and no-tool budgets.
3. **Benchmark DSpark only if ordinary Mini passes.** Run smoke, eager and graph comparisons with `--method dspark`, seven proposals and prefix caching off. Require matching outputs, positive acceptance and separate evidence of live draft and target graph replay. The [desktop study](DSPARK-DESKTOP.md) measured CPU acceptance during reasoning. Use the [follow-up workload plan](prompts/dspark-handoff.md) only after the fixed comparison passes.
4. **Preserve failures and verify shutdown.** Continue independent diagnostics where useful. Verify redacted exports locally and confirm the provider reports the machine stopped. Keep raw traces, credentials and weights private.

Production qualification also requires [independent calibrated scores](REVIEW-RUNBOOK.md#independent-reference).

The separate [256K chat profile](TESTING.md#optional-mini-chat-profile) defaults to high effort and reserves 8,192 generation tokens. It stays outside the short queue.

## Scope and evidence

| Workload | Status |
|---|---|
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Active MI210 workload. The looped model uses NVFP4 and MXFP8 experts. [DSpark](TESTING.md#mini-parity-and-dspark) uses a separate draft checkpoint. [DFlash2](TESTING.md#mini-dflash2) is parked. |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | [Synthetic attention and expert checks](prompts/mi210-diagnostics.md#device-results-on-13-december-2026) passed on one MI210. The [two-replica MI250 layout](SMALL-256K.md) still needs hardware validation. |
| [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) | The full-width synthetic expert screen passed. The [Tiny Ergo device replay](TINY-ERGO.md) diverged from the CPU reference. Serving is disabled. |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) | Metadata watchlist only. |

Keep component and long-context results separate from the 4K Mini gates. See the [review results](REVIEW.md) and [review runbook](REVIEW-RUNBOOK.md) for earlier experiments and reproduction steps.

## Runtime and patch policy

- Pin vLLM, ROCm and the image digest together in the [runtime lock](cdna2/data/runtime.lock.json). The [plugin](cdna2/plugin.py) uses public registration hooks. Leave the installed vLLM source unchanged.
- [Staging](cdna2/stage.py) verifies the [backend hashes](cdna2/data/backend.lock.json) before applying profile changes to a temporary copy. Keep the vendored sources and publisher weights immutable. See [source provenance](PROVENANCE.md) and [notices](vendor/NOTICE.txt).
- Preserve the publisher’s [mixed-precision formats and scales](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json). Checksum lossless repacks and report activation and KV precision separately. Evaluate any change to activation quantisation as a separate precision mode.
- For upgrades, run the [compatibility workflow](.github/workflows/compatibility.yml), then verify worker dispatch, numerical accuracy and isolation on `gfx90a`. Retire an adapter or workaround once native support passes the same checks. The [weekly check](https://github.com/n1024829/vllm-mi250/actions/workflows/compatibility.yml) reports upstream changes without changing the pin.

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

The [original A1–A8 plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting) explain the historical task IDs. Use [open work](TASKS.md) for current priorities.
