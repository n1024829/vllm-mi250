# F · Fusion A decode decision

**Give A the first separate end-to-end trial once Mini and independent accuracy are cleared.** The historical component beat its own stock operation on 160/160 pairs. Against activation-only, A had the lower median on seven of eight shapes. The one-token NVFP4 comparison changes sign with order. A won all ten rounds in which it ran first and only one of ten when it ran second. Retain activation-only as a fallback for diagnosing A. Keep B separate. No serving change or speed claim is justified.

## Earlier component evidence

The [offline analysis](../../../scripts/cpu_fusion.py) read the two redacted component exports from 13 December. It verified each outer sidecar, member inventory and hashes, passing eight-case status, format, layer, seed, replay, exactness flags, sample counts and medians. Both exports identify the same historical A build and runtime fingerprint. The earlier step-A receipt has no explicit comparator field. Its named job and receipt hash identify the [reported baseline](../../mi210-diagnostics.md#component-results). The direct job explicitly sets `vs_activation=true` on the receipt and all eight cases. Its status lacks the separate raw receipt hash link. The export checks cannot independently re-run the private bit comparisons.

Each row has 20 paired event rounds of a single activation-plus-W2 operation, with 16 graph repetitions per event for one or eight tokens and four otherwise. Times are in µs. The two arm medians use their own event series. Δ is the median of per-round comparator minus A, with inclusive 25th and 75th percentiles. A positive Δ favours A. The order columns count A wins out of ten, first and second, using the [alternating timing loop](../../../scripts/mi210/expert_steps.py). Balanced Δ is the median of the ten averages across adjacent reverse-order rounds. This last sensitivity check cannot remove all order effects.

### A against its own in-process control

| Format | Tokens | Control → A | Paired Δ | Middle 50% of Δ | Wins / 20 | First / second | Balanced Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 | 1 | 89.11 → 55.80 | 34.00 | 26.25 to 35.89 | 20 | 10 / 10 | 31.04 |
| NVFP4 | 8 | 267.41 → 233.24 | 34.39 | 33.45 to 35.78 | 20 | 10 / 10 | 34.41 |
| NVFP4 | 16 | 477.92 → 434.04 | 43.76 | 42.53 to 45.62 | 20 | 10 / 10 | 44.00 |
| NVFP4 | 128 | 708.02 → 600.44 | 108.02 | 106.30 to 109.29 | 20 | 10 / 10 | 107.35 |
| MXFP8 | 1 | 86.68 → 56.08 | 30.56 | 30.50 to 30.68 | 20 | 10 / 10 | 30.55 |
| MXFP8 | 8 | 260.72 → 241.42 | 19.48 | 18.65 to 20.10 | 20 | 10 / 10 | 19.03 |
| MXFP8 | 16 | 470.50 → 438.38 | 31.48 | 30.93 to 32.94 | 20 | 10 / 10 | 31.65 |
| MXFP8 | 128 | 817.76 → 711.86 | 106.52 | 104.99 to 107.57 | 20 | 10 / 10 | 106.31 |

### Direct activation-only versus A

| Format | Tokens | Activation → A | Paired Δ | Middle 50% of Δ | Wins / 20 | First / second | Balanced Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 | 1 | 57.89 → 54.75 | 4.60 | −2.83 to 5.94 | 11 | 10 / 1 | 1.43 |
| NVFP4 | 8 | 233.01 → 231.84 | 1.00 | 0.65 to 1.91 | 19 | 10 / 9 | 1.32 |
| NVFP4 | 16 | 437.30 → 434.62 | 2.98 | 0.95 to 4.38 | 16 | 8 / 8 | 2.69 |
| NVFP4 | 128 | 607.98 → 599.66 | 8.38 | 7.03 to 9.36 | 20 | 10 / 10 | 8.18 |
| MXFP8 | 1 | 57.27 → 55.90 | 1.38 | 1.24 to 1.47 | 19 | 9 / 10 | 1.34 |
| MXFP8 | 8 | 241.13 → 241.45 | −0.21 | −0.80 to 0.28 | 8 | 6 / 2 | −0.29 |
| MXFP8 | 16 | 440.58 → 437.88 | 2.62 | 2.12 to 3.03 | 20 | 10 / 10 | 2.50 |
| MXFP8 | 128 | 718.98 → 710.36 | 8.48 | 6.71 to 9.28 | 20 | 10 / 10 | 8.66 |

## Decode sensitivity

The [earlier 35.54 tokens/s](../../mi210-diagnostics.md#short-graph-comparison) corresponds to 28.1373 ms per decode interval. For a target rate R the required saving is 1000/35.54 − 1000/R ms.

| Goal | Target tokens/s | Target ms/token | Saving ms/token |
|---|---:|---:|---:|
| Gain 5% | 37.317 | 26.7974 | 1.3399 |
| Match the historical measured build | 37.61 | 26.5887 | 1.5486 |

Neither component archive contains a matching end-to-end A/control trace. The table is a sensitivity calculation. No component saving has been multiplied by a visit count or converted to a model throughput estimate.

## Admission gaps for integration

1. Require a reviewed revision, both sites rebuilt together, new isolated caches, independently calibrated Mini scores with reviewed hash, exact checkpoint, pinned image, a protected authorised MI210 session and cleared ordinary Mini failures. Bind control and A identities, reference and gate sources before testing. Repeat [the offline protocol](../../../MINI-FUSION.md) on the selected revision and recheck binding before every job.
2. **Cover all five locked originals explicitly on both arms.** The model suites exercise the same tasks through screening 5 at none and low, screening 6 at low and the none and named tool choices. The [fusion runner](../../../scripts/fusion-hardware.sh) does not invoke the standalone reasoning probe or verify its locked requests, input IDs, sampling, complete frames and original raw responses. Hashing the probe source in the binding does not run it. Require the same independent reasoning receipt and raw checks as the ordinary path. No budget variant may substitute.
3. The model collection contains 14 cases per mode without score input. With the reviewed-score option the actual 15-case collection exactly matches `fusion_bench.model_cases()`, adding only `test_reviewed_scores`. Both eager and decode-graph must pass all 15, including both cache settings where specified. Keep 11 application cases, 1,710/256 recall, four tool choices, 16 score winners, gaps below 0.02 and isolation below 0.10. Require full isolation evidence as well as the model subset. Reject missing, skipped and failed cases.
4. The fusion runtime CPU and GPU lists omit their respective `test_dspark.py` files compared with the ordinary parity inventory. Architecture includes the ten witnesses inside its 377-case minimum. Parity runs those ten separately from the other 367. Require complete selected inventories and registration, plus the three independent eager, graph and unsplit trace checks and the chunked isolation job. The current fusion profile and model chunk test do not replace those jobs. Bind the added gate and runner sources too.
5. Match all 14 intermediate fixtures across arms in eager and changed-input replay, including isolation and NV maxima. Profile separately with the prescribed prefill and decode dispatch counts. Time fresh starts in control 0, A 0, A 1, control 1 order. Use TP1 ordinary cache-off decode-graph, BF16 KV, 4K context, 512 chunks, two 1,024/128 prompts, one client, three warmups and five timed requests per start. Verify exact IDs for all six warmups and ten timed pairs, live FULL replay, device and HBM coverage. Require median paired decode ratio ≥1.05, bootstrap lower 95% bound >1 and TTFT and peak HBM ratios ≤1.05, then independent review. Keep deployment disabled.

## CPU reproduction

Branch `codex/cpu-fusion` starts at `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. Fresh parity control, A, activation-only and B wheels passed source compatibility against all 3,745 pinned vLLM files. Only control and A entered this paired rehearsal. The existing dry harness rejected 32 injected failures. The [focused tests](../../../tests/tiers/cpu/test_cpu_fusion.py) and existing fusion suite passed 41/41, including the exact threshold boundaries, stale controls, changed reasoning locks, jointly missing collection and JUnit cases, swapped nonoverlapping starts and a fast incorrect result. Model collection was inspected with `--collect-only`. No reference scores were generated or evaluated. No live inference, device timing, compiler or interpreter run took place in this task.

Use a fresh ignored run root, isolated populated offline uv cache, `PYTHONPATH=.:tests`, single-threaded CPU environment and the original run directory containing the two redacted exports as `history`.

```bash
for arm in control A activation B; do
    flags=()
    if [[ "$arm" != control ]]; then flags=(--mini-fusion "$arm"); fi
    python -m cdna2.stage --offline --profile mini-parity --output "$b/$arm" "${flags[@]}"
    python -m cdna2.compat "$VLLM_SOURCE" --site "$b/$arm/site"
done
python -m scripts.cpu_fusion "$run/analysis" --builds "$b" --history "$history"
MINI_FUSION_BUILDS="$b" python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_fusion.py tests/tiers/cpu/test_mini_fusion.py
git diff --check
```

For H, include `cpu_fusion.py` in `scripts/parity-handoff.py` when bringing over the CPU test. The other script dependencies already appear in the payload. This rehearsal adds no queue job.
