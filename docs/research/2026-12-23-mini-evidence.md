# M1.8 · Independent Mini evidence checks · 23 December 2026

The [offline audit](../../scripts/mini_evidence.py) reads a completed study in place. It never starts a worker, changes the original reports or grants qualification. It supports the formats reviewed at [M1.5](https://github.com/n1024829/vllm-mi250/tree/9b92d7d53f9d9006ce36ef86d15fcc93c6e0abd1), [M1.6](https://github.com/n1024829/vllm-mi250/tree/2819e0d62c774bd697c5f7544c62792366149f80) and [M1.2](https://github.com/n1024829/vllm-mi250/tree/8663815d0902ea4fbba8342f843484cc7f113df1). Recheck producer formats if the heads move. No private device evidence was available for this validation.

## Run locally where the private evidence resides

Install the project wheel. For chats and shared readers use the existing draft environment with `tokenizers` and the original locked `tokenizer.json` from Mini. The reader checks its SHA-256 against the publisher lock before decoding. No model weights or network are required. From this checkout, run each command separately using the study's evidence directory and the **allocated** device's sysfs bus identifier from the private allocation record. Do not guess the die from peak use. Keep those paths, identifiers, outputs and logs private.

~~~sh
python -m pytest --tier cpu tests/cpu/test_mini_evidence.py
python -m scripts.mini_evidence sampler "$SAMPLER_OUT" --bus "$SAMPLER_BUS"
python -m scripts.mini_evidence fusion "$FUSION_OUT" --bus "$FUSION_BUS"
python -m scripts.mini_evidence chats "$CHATS_OUT" --bus "$CHATS_BUS" --tokenizer "$TOKENIZER"
python -m scripts.mini_evidence shared "$SHARED_OUT" --bus "$SHARED_BUS" --tokenizer "$TOKENIZER"
~~~

## Interpretation

- Keep the original private stream files beside each phase receipt. The audit recomputes token hashes, usage, stream timing, overlap and aggregate rates for the short studies as well as the long histories. Natural completions can have different lengths. This matches the merged producers in #23, #24 and #25.
- The sampler comparison matches per-prompt completions. A natural stop lost on one prompt and gained elsewhere leaves the total unchanged and fails this audit. Verify the four seeded frozen replays on each fresh arm, 32-token fixed streams and reverse application order. Different proposal histories remain end-to-end diagnostics. Review natural output quality privately.
- Fusion requires equal per-owner accepted-step histories for an equal-work comparison at C1, C2 and C4. M1.6 retains ordinary-scheduler C2/C4 timing when admission changes those histories. A mismatch here withholds **equal-work interpretation** and does not invalidate the original scheduler observation. Review dispatch traces, admission and the order-specific candidate decisions in the producer reports.
- The 256K audit checks both orders, cold admissions, exact reply feedback, hit bounds, one shared document, all fifteen distinct reader branches and retry counts. Recompute elapsed, first-token and decode rates, shared intervals and aggregate throughput from the private streams. Retry only a missing six-digit answer. An explicit wrong code or an extra different code fails even if a later answer is right. The check uses the public synthetic keys. It does not assess model quality or identify the cause of a miss.
- For each measured worker inspect monotonically increasing sample times, a single matching bus per sample, stable capacity, usage within capacity, peak, largest sample gap and final minus initial usage. This delta includes runtime growth. Sampling may miss short peaks and only covers the server observation period. Confirm the assigned die independently and inspect steady-state phases before diagnosing a leak.
- Keep orders and loads separate. Report min, median, maximum and nearest-rank p95 for first-token and total latency, decode rate per request and throughput per cohort. At small sample sizes p95 is usually the maximum. No significance or device performance claim follows.

The [synthetic tests](../../tests/cpu/test_mini_evidence.py) exercise all four studies, invalid allocation samples, prompt-level loss, frozen replay drift, changed histories, hidden retries and corrupted timings. The audit emits aggregates with `merge_eligible=false` or exits nonzero. It cannot authenticate a directory or validate Slurm completion, the wheel, dispatch or graph counters. Retain the originating study's complete qualification, provenance checks and rollback requirements. No GPU time is needed for this tool. On a discrepancy preserve the original artifacts and withhold the affected claim.
