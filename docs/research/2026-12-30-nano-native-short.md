# Why native Nano MTP trails the fused target on short requests

**Keep the fused target-only graph for this workload.** On one MI210 the target delivered 27.958–28.024 tokens/s. Native depth-one MTP delivered 13.296–14.039 tokens/s. Its decode rate fell 49.79–52.56% across the two prompts and both launch orders. It used about 1,382 MiB less peak allocated memory, with a different vocabulary path and different fusions. The comparison cannot assign either difference to speculation alone.

At the observed acceptance rates the entire draft and verification round would have to fit in about 58–61 ms to break even. It took about 121 ms. Holding that cost fixed, even perfect depth-one acceptance projects to only 16.15–16.29 tokens/s.

## What ran

[Issue #305](https://github.com/n1024829/vllm-mi250/issues/305) compares two complete configurations on one MI210. It uses the two inputs and output rule from [the #104 baseline](2026-12-29-nano-target-baseline.md). In jobs 12885 and 12892 the speculative worker checked decisions and acceptance. Only the target workers supplied performance numbers there.

Run fresh workers H1, M1, M2 and H2 in that order. Use TP1, a 4,096-token limit, a budget of 512, scalar indexing, two available slots and one live request. Disable prefix reuse. Feed six raw Tekken IDs for English and seven for code. Use greedy sampling with EOS enabled. Each worker checks five short controls before and after the comparison. H2 restores target-only execution in a fresh process.

* **H** uses [the H worker from 12943](2026-12-30-nano-router-fold.md). This combines ordered prefill and graph replay, convolution and SiLU, gated RMS, fused routing, the cached FP32 vocabulary head and the short graph. During graph construction the private worker applies signed parallel panels, residual write and read fusion, streamed expert loads and the router fold. It checks state, routes, gains and intermediate words in separate audit passes.
* **M** uses the official checkpoint's depth-one draft and target verification. Set `VLLM_CDNA2_NANO_MTP_GRAPH=1` and `VLLM_CDNA2_NANO_MTP_BATCH_GDP=1`. The two-row verifier uses the ordinary vocabulary projection. Disable the target-only prefill and graph switches and leave the H fusions unset. Check for one draft layer, two target rows and the batched recurrent projection. Capture before the measured requests. Verify that scored requests with and without the device observer agree on IDs, chosen scores, top two and stop. Check the widths, output counts, draft calls and replays against both archived receipts.

Exclude the scored warm-up for each prompt in each worker. Measure three unscored requests with the [pinned request loop](https://github.com/n1024829/vllm-mi250/blob/27d3e5a/scripts/nano_profiling.py) and [the #104 rate calculation](../../scripts/nano_short_baseline.py). Reject recapture, additional requests, changed IDs, early stops or fewer than 64 delivered tokens. Check body and head counters separately. Count a win only when the median M rate exceeds H and the slowest M trial beats the fastest H trial in **each** order and prompt. No pooling across inputs or orders.

## Delivery time and memory

Median (minimum–maximum) across three unscored requests per worker and input. Decode divides 63 by first-to-last delivery time. Memory columns report maxima.

| Input | Worker | Decode tokens/s | TTFT s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | H1 | 28.024 (28.017–28.026) | 0.198 (0.198–0.199) | 2.446 (2.446–2.447) | 57668.05 | 57816.00 |
| English | M1 | 13.296 (13.293–13.296) | 0.711 (0.710–0.711) | 5.450 (5.450–5.451) | 56285.85 | 56514.00 |
| English | M2 | 13.365 (13.362–13.366) | 0.715 (0.714–0.716) | 5.430 (5.429–5.431) | 56285.85 | 56514.00 |
| English | H2 | 27.958 (27.955–27.960) | 0.199 (0.199–0.199) | 2.453 (2.452–2.453) | 57668.05 | 57816.00 |
| Code | H1 | 28.010 (28.007–28.012) | 0.230 (0.230–0.230) | 2.479 (2.479–2.479) | 57668.06 | 57816.00 |
| Code | M1 | 13.967 (13.966–13.967) | 0.815 (0.814–0.816) | 5.433 (5.431–5.434) | 56285.86 | 56514.00 |
| Code | M2 | 14.039 (14.037–14.039) | 0.819 (0.810–0.820) | 5.413 (5.404–5.415) | 56285.86 | 56514.00 |
| Code | H2 | 27.961 (27.955–27.962) | 0.231 (0.231–0.231) | 2.484 (2.484–2.484) | 57668.06 | 57816.00 |

## Depth-one progress

The first token comes from the target. A full greedy round delivers one correction or a verified proposal plus a bonus. Count only complete nonterminal windows for acceptance. Include the terminal window for the round count. Count actual graph replays separately, including any pipeline lookahead.

| Input | Accepted / reached | Corrections | Delivered in full windows | Terminal deliveries | Rounds through stop | Replays | Draft calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 24/38 (63.2%) | 14 | 62 | 1 | 39 | 39 | 40 |
| Code | 25/36 (69.4%) | 11 | 61 | 2 | 37 | 38 | 39 |

## Cost to break even

Divide the matched target-only or MTP decode interval by the same count of rounds through the terminal decision. Each value includes all elapsed overhead in that interval. Lookahead does not earn an extra delivery. These budgets include end-to-end costs. HM runs H first and MH runs M first.

| Input | Order | MTP decode change | Target budget ms/round | MTP ms/round | MTP peak Δ MiB | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| English | HM | -52.56% | 57.64 | 121.50 | -1382.20 | miss |
| English | MH | -52.19% | 57.78 | 120.86 | -1382.20 | miss |
| Code | HM | -50.14% | 60.79 | 121.91 | -1382.19 | miss |
| Code | MH | -49.79% | 60.90 | 121.28 | -1382.19 | miss |

## Device timings outside the benchmark

Mean elapsed milliseconds in the separate scored diagnostic, restricted to full nonterminal windows. Target covers the body. The sampling region includes vocabulary work. Regions can overlap and should not be added or subtracted from the timed requests.

| Input | Worker | Target | Draft | Sample | Vocabulary | Postprocess |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | M1 | 102.816 | 10.038 | 9.383 | 8.931 | 0.016 |
| English | M2 | 102.903 | 9.995 | 8.769 | 8.316 | 0.016 |
| Code | M1 | 102.804 | 10.036 | 9.385 | 8.934 | 0.016 |
| Code | M2 | 102.851 | 9.998 | 8.768 | 8.316 | 0.016 |

## Can improving acceptance alone close the gap?

Hold the observed average cost per delivery round fixed. A depth-one draft can deliver at most two tokens per round. After the first token, 63 deliveries require at least 32 rounds. In this hypothetical best case all proposals match and the final round contributes only the last token. The projected rate is a sensitivity calculation. Changing proposals may also change timing and lookahead. Hardware acceptance and timing gates remain unchanged.

| Input | Order | Observed ms/round | Break-even ms at current acceptance | Break-even ms at perfect acceptance | Hypothetical tokens/s at perfect acceptance | Required cost cut now | Required cost cut with perfect acceptance |
|---|---|---:|---:|---:|---:|---:|---:|
| English | HM | 121.50 | 57.64 | 70.25 | 16.20 | 52.6% | 42.2% |
| English | MH | 120.86 | 57.78 | 70.42 | 16.29 | 52.2% | 41.7% |
| Code | HM | 121.91 | 60.79 | 70.29 | 16.15 | 50.1% | 42.3% |
| Code | MH | 121.28 | 60.90 | 70.41 | 16.23 | 49.8% | 41.9% |

## What determines the gap?

The official draft predicted roughly two out of three full opportunities correctly. The verifier still processes two target positions on both a correction and a match. The [earlier CPU replay](2026-12-20-nano-mtp-replay.md) counts a terminal pair when both outputs fit. That convention gives 26/37 on code. Excluding that last pair gives 25/36 here. Both counts have 11 corrections. The English terminal window has room for only one output, so the two conventions agree on 24/38. This comparison checks the counts and the delivered token histories. It does not establish identity of uncommitted draft IDs across CPU and GPU.

The two-row target body alone took about 103 ms in the scored diagnostics. The one-layer draft took about 10 ms. Those event times help prioritize work. They do not predict the exact improvement from changing one kernel. Even an ideal acceptance pattern at the current cost per round would leave a large gap to H.

The main opportunity is to lower the cost of verifying a pair. The two-row path in `ordered_experiment.py` already batches the recurrent projections over both inputs, but each of six calls still loads its own matrix separately for each row in `ordered_mv`. [The next component check](https://github.com/n1024829/vllm-mi250/issues/323) shares those loads across rows, preserving the per-row reduction. The recurrent updates must still run in sequence and keep a snapshot for each possible prefix. Other opportunities include reusing the ordered panel and router work on the serial rows and avoiding repeated FP32 vocabulary conversions. Any combined version needs its own proposal, cache, correction, rollback and timing comparison.

[Job 12852](2026-12-29-nano-mtp-verification.md) tested a different workload and target configuration. Its convolution and RMS pair missed the 3% gate and remains rejected. This study leaves the official decoder, draft, service defaults and target-only milestone unchanged. The two short greedy inputs do not establish speculative performance for long prompts, sampling or concurrent requests.

## Terminal progress and replay state

One initial token precedes all verification. Stop the independent count at the first window delivering the 64th output. A sampled token past that boundary earns no throughput or acceptance credit.

| Input | Full accepts | Full corrections | Last delivered | Clipped in last | Later windows | Later sampled tokens |
|---|---:|---:|---:|---:|---:|---:|
| English | 24 | 14 | 1 | 1 | 0 | 0 |
| Code | 25 | 11 | 2 | 0 | 1 | 2 |

Median device event time (ms) on separate scored requests. Group each nonterminal two-row verification by the previous window’s outcome. Exclude the first verification, which has no preceding verification. Compare within each worker only. These groups cover different positions, so differences cannot establish a causal effect. Vocabulary is inside sampling.

| Input | Worker | Previous outcome | Count | Target body | Draft | Sample | Vocabulary |
|---|---|---|---:|---:|---:|---:|---:|
| English | M1 | correction | 13 | 102.791 | 10.044 | 9.388 | 8.933 |
| English | M1 | accept | 24 | 102.813 | 10.036 | 9.382 | 8.929 |
| English | M2 | correction | 13 | 102.928 | 9.997 | 8.772 | 8.317 |
| English | M2 | accept | 24 | 102.905 | 9.994 | 8.771 | 8.317 |
| Code | M1 | correction | 11 | 102.843 | 10.034 | 9.389 | 8.935 |
| Code | M1 | accept | 24 | 102.789 | 10.036 | 9.383 | 8.936 |
| Code | M2 | correction | 11 | 102.805 | 10.002 | 8.771 | 8.316 |
| Code | M2 | accept | 24 | 102.852 | 10.003 | 8.765 | 8.315 |

## Reproduction and limits

Job 13039 ran on 30 December 2026 UTC for 21 min 1 s on the MI210 partition. It completed with exit 0 and no visible overlapping node allocation. All four workers used the same lower CPU pair from a four-CPU allocation. The worker restored the full mask after each run. Both orders reproduced all five controls, 64 delivered IDs and length stops. The largest absolute MTP chosen-score differences from the ordered reference were 0.000248 nat for English and 0.000219 nat for code rounded upward, below the original 0.10 nat bound. The final H2 rollback also reproduced the frozen intermediate state.

* Checkpoint revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`
* Private integration `7eb80b69fb6d8d3aebf5b0eab5eebd60edbc33e7`, also used for job 12943
* Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
* Wheel SHA-256 `00f1ea8d32c78338fd59623556b45bb8e460aedd34794c93bda364ea0635e7c6`
* Request runner SHA-256 `95270a802cc6e5c628cf670a44e3f754d79087fb7129c0b4988b3b4baa3cb868`

The private integration combines the [installed benchmark](https://github.com/n1024829/vllm-mi250/pull/284) and [H kernel studies](2026-12-30-nano-router-fold.md). The raw receipts and worker bindings remain private. Main at e1ddfd0 has matching request and fixture functions, the same verifier, scoring and replay files, and the same ordered router operations inlined. The measurements apply to the stated composition. They do not qualify a combined installed profile.
