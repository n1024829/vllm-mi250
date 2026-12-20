# Mini CPU study, 15 December 2026

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Keep seven proposals as the control until paired GPU results are available.** Over ten development responses, direct four needs a 9.32% reduction in average round time to break even with seven. Trimmed four needs 8.74%. Adaptive selection is worth measuring only if the confidence calculation and scheduling overhead fit inside the gain.

This study used the bundled draft and the overnight Mini site `3c7823e475bf…`. It left the serving defaults and GPU archive unchanged. All times used in the policy model are hypothetical. The [private results](runs/mini-offline-1215) stay outside the package.

## Full trajectory replay

The [width replay](scripts/mini_width_replay.py) scored all 874 offsets with a known next token in the saved [CPU trajectories](DSPARK-POLICY.md). Each arm starts with the same first output and advances by the matched prefix plus one correction or bonus when space remains. The 884 total output tokens include the ten starting tokens. The two reserved application prompts were excluded.

| Bundled mode | Rounds | Matched proposals | Logical target rows | Logical draft rows | Required reduction in average round time |
|---|---:|---:|---:|---:|---:|
| Seven | 282 | 600 | 2,256 | 2,256 | Control |
| Generate seven and verify four | 309 | 573 | 1,545 | 2,472 | 8.74% |
| Generate four and verify four | 311 | 571 | 1,555 | 1,555 | 9.32% |

The break-even reduction is `1 − 282 / candidate_rounds` for the pooled single-client decode work. Prefill, padding and real scheduling costs need separate measurements. Direct four saves draft rows but needs two more rounds than trimming. It needs an average round **0.64% cheaper than trimming** to offset that difference.

The first four guesses changed at 281 offsets. The matched prefix length changed at 87. Direct four took 50 rounds on `race` against 54 for trimming, but took 25 against 23 on `time`. Removing `edit` as a sensitivity check left 265, 291 and 292 rounds in the same order.

The [saved chains and counts](runs/mini-offline-1215/width.json) contain match lengths and confidence values without raw proposal IDs. All 60 sampled chains agreed with single-anchor execution and the separate CPU implementation at the start, middle and end of each response for both widths. Seven-position match lengths and probabilities agreed with the earlier study at every offset. The other direct-four offsets were assessed against the saved target continuation without a second implementation pass.

## Adaptive selection

The [selector](scripts/mini_adaptive.py) always produces seven guesses before trimming. For each active slot, it sums the products of the draft probabilities through positions five, six and seven. This estimates the number of extra accepted tokens available beyond four. It selects seven if any active slot reaches the chosen threshold. Otherwise the whole batch verifies four. It excludes finished slots, uses the live slot count for costs, and never uses target matches to decide width.

Each fold fits on the other nine prompts or the other three intact development pairs. The original sorted pairing leaves four development pairs after excluding both pairs containing a reserved prompt. The policy can fall back to fixed seven or fixed trimming with zero policy overhead. Direct four is included in the comparison, since it can win even when trimming beats seven.

| Assumed four-token round cost relative to seven | One client vs seven | One client vs best fixed | Two clients vs best fixed |
|---|---:|---:|---:|
| 100% | 0.00% | 0.00% | 0.00% |
| 95% | −1.38% | −1.38% | −0.86% |
| 90% | −4.93% | −3.60% | −2.32% |
| 85% | −9.17% | −2.48% | −2.53% |
| 80% | −13.90% | −1.78% | −1.42% |

Negative values mean lower modelled cost. The [sensitivity grid](runs/mini-offline-1215/adaptive.json) assumes both four-token methods cost the same, two active slots cost 1.5 times one, and decisions are free. With four-token rounds at 90%, [adding overhead](runs/mini-offline-1215/overhead.json) of 1% of a seven-token round leaves a 2.56% single-client advantage over the best fixed policy. At 4% overhead the selector costs 0.55% more. If direct four costs 85% while trimming costs 90%, even 1% overhead makes the selector 2.51% more expensive than direct four.

Use measured steady-state round costs, including draft work, before selecting a threshold. Keep timing and instrumented runs separate. The pinned runtime still rejects adaptive verification. The implementation here is an offline simulator and decision function. It makes no changes to graph capture, verification or rollback on the device.

## Why the edit response changed

The [drift investigation](scripts/mini_prefix_drift.py) held the 24 prompt tokens and the first 12 generated tokens fixed. The earlier full-context and later incremental CPU runs disagreed on generated token 13. Both archived traces were reproduced exactly in their original execution modes. Switching between AVX2 and PyTorch expert projections changed some intermediate values but preserved each mode's choice. The four- and seven-thread AVX2 checks agreed at every recorded stage for each matched input split.

The [partition experiment](runs/mini-offline-1215/attention.json) used the same 36 tokens for all five runs. A positive gap favours the earlier token. The second column gives the difference in logits after applying the softcap to the BF16 head output. The last column recomputes just those two logits in FP64 using the same final hidden state.

| Input split | BF16 head gap | FP64 two-token gap |
|---|---:|---:|
| One call, cache off | +0.117317 | +0.109729 |
| One call, cache allocated | +0.117317 | +0.109729 |
| 24 then 12 | 0.000000 | +0.002124 |
| 35 then 1 | 0.000000 | +0.002124 |
| 24 then twelve single tokens | −0.115530 | −0.108226 |

Cache allocation alone produced identical traces. The two-call paths reached a BF16 tie resolved by the first maximum. The incremental path still favoured the other token when rescoring the two candidates in FP64. For one call versus incremental execution the first recorded difference was a router weight at visit 0, row 24, with maximum gap 2.38 × 10⁻⁷. The first recorded BF16 difference was one attention output element before the output projection at visit 2, row 25, with gap 0.00048828125. Indices are zero-based. This isolates sensitivity to the call split. It does not establish which low-level operation caused the final flip or imply a GPU cache defect.

Keep the split, prefix and accumulation method fixed for paired studies. Compare scores on a shared prefix before following divergent greedy trajectories.

## 256K cache checks

The [fixed-target harness](scripts/cpu_context.py) accepts two ordered profiles for both `plan` and `compare`. Use `--profiles bf16-32 int8-64` for the isolated cache pair. Use `bf16-32` or `bf16-64` for each ordinary site according to its observed layout. Omitting the profiles preserves the historical 64-token BF16 manifest. Explicit profiles produce schema 2, with separate `sites.measured` and `sites.parity` entries for effective settings and turns.

With 262,144 shared tokens and a 512-token suffix, both sites should hit 262,144 on a new branch. Exact repeats must leave the final prompt row available for scoring. This gives 262,624 hits at alignment 32 and 262,592 at alignment 64. The checker cross-checks actual cache hit alignment, local and full page sizes, resets and fixed causal prefixes. INT8 evidence must report `cache.int8_full_attention=true` from observed dispatch. That field alone cannot certify kernel execution.

The [rehearsal](runs/mini-offline-1215/context.json) used the saved long prompts, both verified [KV sites](MINI-KV.md), the CPU layout results, seven turns and 56 synthetic score rows per site. It reproduced the old manifest and rejected a BF16 hit count substituted into the INT8 repeat. Actual score parity and capacity require the live experiment.

## Calibration prepared for review

The [calibration producer](scripts/mini_calibration.py) generated 19 teacher rows of 200,058 finite logits and eight separate greedy rows. The diagnostic limit was two generated tokens per case, stopping at EOS. It used the four existing oracle template prompts, three loop passes, FP32 output projection and a softcap of 30. Reconstructing the private rows reproduced every target log probability, top-eight token list and greedy ID from the earlier local FP32 check.

The [stage audit](runs/mini-offline-1215/calibration-check.json) sampled the first routed expert of the last prompt token at every visit. It compared the router with FP64, reconstructed both activation inputs with scalar rounding and checked four complete weight rows per projection using a separate byte decoder and high-precision sum.

| Check | Result |
|---|---:|
| Expert sets | 192 of 192 matched |
| Maximum absolute router weight difference | 4.70 × 10⁻⁷ |
| NVFP4 and MXFP8 activation elements | 608,256 and 55,296 matched |
| BF16 projection outputs | 1,408 NVFP4 and 128 MXFP8 matched |
| Smallest teacher and greedy top-two margins | 0.016985 and 0.018820 nats |

These are sample observations. The local source and scores remain explicitly diagnostic. The [independent gate](scripts/cpu_reference.py) rejected them as intended. Release qualification still requires authenticated publisher-side fixtures, reviewed error bounds, agreed continuation lengths and an independent reviewer. Keep full logits, prompts and IDs private.

## Reproduction

Use the isolated CPU environment with PyTorch 2.15.0+cpu, Transformers 5.25.1 and safetensors 0.8.0. Set the input paths to the verified target, original draft, Mini parity site, locked application inputs, early prefixes, saved trajectories and the matching local AVX2 library described in [the trajectory study](DSPARK-POLICY.md#reproduce). Use a fresh private output directory. The library is needed only for the drift study.

~~~bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m scripts.mini_width_replay --checkpoint "$checkpoint" --draft "$draft" --site "$site" \
  --native "$native" --target "$target" --output "$out/width.json"
python -m scripts.mini_adaptive --width "$out/width.json" --target "$target" --output "$out/adaptive.json"
python -m scripts.mini_prefix_drift --checkpoint "$checkpoint" --native "$native" --early "$early" \
  --target "$target" --library "$library" --output "$out/drift.json"
python -m scripts.mini_prefix_drift --partition --checkpoint "$checkpoint" --native "$native" --early "$early" \
  --target "$target" --library "$library" --output "$out/attention.json"
python -m scripts.mini_calibration --checkpoint "$checkpoint" --output "$out/calibration" --limit 2
python -m scripts.cpu_context plan --inputs "$long_inputs" --budget 2048 --measured "$bf16_site_hash" \
  --parity "$int8_site_hash" --profiles bf16-32 int8-64
~~~

For a new cost study pass `--costs` and a new output file to `scripts.mini_adaptive`. The [example cost file](runs/mini-offline-1215/costs.json) maps scenario names to `seven1`, `trim1`, `direct1`, `overhead1` and the corresponding four keys ending in `2`. Use one common unit per scenario for all eight values. The 2,048-token cache budget was used for the offline rehearsal only.

The [controller suite](runs/mini-offline-1215/cpu.log) passed 1,172 tests and three subtests. The [draft suite](runs/mini-offline-1215/draft2.log) passed 219 tests. PyTorch warned that tensors mapped over a read-only buffer must never be written. The loader maps the verified packed expert banks read-only and uses them only as projection inputs.
