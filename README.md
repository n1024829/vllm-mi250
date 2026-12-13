# vLLM on AMD Instinct MI210 and MI250

This project runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) using **stock vLLM 0.35.0 on ROCm 10.1**. An experimental plugin provides AMD model and quantisation support without rebuilding vLLM.

**Mini runs on one MI210, but production accuracy remains unverified.** Earlier builds generated matching tokens while assigning different scores to the same sequence during decode and prefill. The next run checks whether the `mini-parity` attention changes fix that discrepancy. MI250 hardware validation is pending.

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
| [13 December 2026 · temporary attention correction](READINESS.md#mini-and-dspark-on-13-december) | All 370 architecture cases passed. Eager and graph modes each passed 10 of 14 model tests. | Score gaps at positions 2 and 6 reached 0.16452 and 0.05476. Recall, no-tool output and named-tool validation also failed. |
| [13 December 2026 · DSpark with the temporary correction](READINESS.md#mini-and-dspark-on-13-december) | Eager DSpark reached **23.210 tokens/s** against 4.179 tokens/s for ordinary eager decoding. All 2,048 output IDs matched. | Median time to first token increased by 242 ms. The graph comparison was incomplete. |

The [current candidate](prompts/mi210-parity.md) passed offline numerical and batch-isolation checks. It splits oversized raw attention calls across whole KV-head groups while keeping the 1 GiB limit on temporary storage per launch. The [tool validator](tests/inkling_helpers/inkling_api_contract.py) now checks the native vLLM finish reason for each choice. Both changes still need live verification. Recall and no-tool truncation remain unresolved.

<a name="phase-b--on-the-rented-mi210-server"></a>

## Next MI210 session

Follow the [session runbook](prompts/mi210-next.md) and [detailed checks](prompts/mi210-parity.md#decisions). The plan uses **one 64 GiB MI210, TP1, BF16 KV cache, a 4,096-token context and offline containers**. Before starting a rental, obtain fresh authorisation, record the actual UTC deadline and verify independent graceful provider shutdown.

1. **Verify the environment.** Check the image, Mini weights, both plugin sites and all archive checksums. Use the [supervisor](scripts/mi210/control.py) to run jobs in dependency order. A missing 54-tensor MTP draft checkpoint blocks only the DSpark jobs.
2. **Check ordinary Mini.** Run registration, attention and GPU tests, then compare eager, graph and unsplit traces. Require greedy, streamed and teacher-forced token IDs to agree at all 16 positions, score gaps below 0.02 and isolation gaps below 0.10. Check both cache settings, all 11 low-effort prompts and all four tool choices. Keep the original recall and no-tool budgets.
3. **Benchmark DSpark only if ordinary Mini passes.** Run smoke, eager and graph comparisons with `--method dspark`, seven proposals and prefix caching off. Require matching outputs, positive acceptance and separate evidence of live draft and target graph replay.
4. **Preserve failures and verify shutdown.** Continue independent diagnostics where useful. Verify redacted exports locally and confirm the provider reports the machine stopped. Keep raw traces, credentials and weights private.

Production qualification also requires [independent calibrated scores](REVIEW-RUNBOOK.md#independent-reference).

## Scope and evidence

| Workload | Status |
|---|---|
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Active MI210 workload. The looped model uses NVFP4 and MXFP8 experts. [DSpark](TESTING.md#mini-parity-and-dspark) uses a separate draft checkpoint. [DFlash2](TESTING.md#mini-dflash2) is parked. |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | Separate [256K context study](SMALL-256K.md) with CPU references, cache simulations and a proposed two-replica MI250 layout. Hardware validation is pending. |
| [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) | [MXFP4 component checks](READINESS.md#small-and-ergo-before-rental) and a [tiny CPU reference](TINY-ERGO.md). Serving is disabled. |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) | Metadata watchlist only. |

Small, Ergo, multi-GPU and long-context experiments are outside the current MI210 plan. See the [review results](REVIEW.md) and [review runbook](REVIEW-RUNBOOK.md) for earlier experiments and reproduction steps.

## Runtime and patch policy

- Pin vLLM, ROCm and the image digest together in the [runtime lock](cdna2/data/runtime.lock.json). The [plugin](cdna2/plugin.py) uses public registration hooks. Leave the installed vLLM source unchanged.
- [Staging](cdna2/stage.py) verifies the [backend hashes](cdna2/data/backend.lock.json) before applying profile changes to a temporary copy. Keep the vendored sources and publisher weights immutable. See [source provenance](PROVENANCE.md) and [notices](vendor/NOTICE.txt).
- Preserve the publisher’s [mixed-precision formats and scales](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json). Checksum lossless repacks and report activation and KV precision separately. Evaluate any change to activation quantisation as a separate precision mode.
- For upgrades, run the [compatibility workflow](.github/workflows/compatibility.yml), then verify worker dispatch, numerical accuracy and isolation on `gfx90a`. Retire an adapter or workaround once native support passes the same checks. The [weekly check](https://github.com/n1024829/vllm-mi250/actions/workflows/compatibility.yml) reports upstream changes without changing the pin.

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

The [original A1–A8 plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting) explain the historical task IDs. Use [open work](TASKS.md) for current priorities.
