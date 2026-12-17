# Mini 256K fixed-target comparison

**The historical lookups establish retrieval on these inputs. Score parity remains unknown.** I rechecked the redacted measured and parity timing summaries. Each build answered all four lookups and reproduced its first lookup on exact repeat with zero reported chosen-token score difference. All 18 prompts matched between builds. All 18 output sequences differed. The hashes reveal neither the first divergent token nor scores for a common forced continuation. Comparing chosen-token scores beyond a divergence would compare different conditioning prefixes.

The [offline verifier](../../../scripts/cpu_context.py) returned this redacted historical result.

```json
{
  "status": "historical_only",
  "same_prompt_pairs": 18,
  "different_outputs": 18,
  "correct_lookups_per_build": 4,
  "first_different_token": null,
  "fixed_target_scores": null,
  "qualified": false
}
```

## Fixture and cache accounting

The historical diagnostic used 262,144 shared tokens, a 512-token branch and a 256-token generation allowance, totalling 262,912. Its historical scheduler budget was 512. A fresh diagnostic needs a tested budget **above** 512. The opt-in [chat profile](../../../cdna2/mini_chat.py) allows 262,144 input and 8,192 output, totalling 270,336. Its context and generation config differ.

The history ends exactly on the sixteenth 16,384-token checkpoint. Each new branch starts with a different token. A natural exact repeat must compute at least the final prompt token. With 64-token hybrid alignment the reusable length is `floor((262144 + 512 − 1) / 64) × 64 = 262592`. Fixed-target scoring also needs the causal row at 262,655, so the same bound applies. The old periodic test with no timing prelude recorded 0, 262,144, 262,144 and 262,592 hits. In the timed study the first stream already populated the history before lookup one. A conversation ending elsewhere may have different reuse. The [default-interval miss](../../mi210-diagnostics.md#long-context) remains a separate failure.

| Step | Suffix | Before scoring | Expected hits |
| ---: | --- | --- | ---: |
| 0 | First | Successful reset, cold | 0 |
| 1 | Middle | Fresh branch | 262,144 |
| 2 | Last | Fresh branch | 262,144 |
| 3 | First | Exact repeat | 262,592 |
| 4 | Middle | Successful reset, cold | 0 |
| 5 | First | Fresh branch | 262,144 |
| 6 | Last | Successful reset, cold | 0 |

For each build the checker compares every reused or repeated turn with that same suffix cold. It then compares measured with parity at each matched step. It rejects any input, position, target, score definition, effective profile, alignment, reset or hit mismatch. For comparable rows it reports the first unequal score by zero-based absolute position and the largest absolute gap in nats. Differences are observations without causal attribution or a qualification threshold.

## Smallest additional device capture

On one ordinary TP1 BF16 build first, run steps 0 and 1, then reset and score the middle suffix cold. The one target immediately following that suffix is enough to compare a cold and a reused score at the same prefix. Confirm actual hits and the live scheduler and cache profile. This narrow diagnostic cannot complete the full comparison. For full coverage retain the table above on both distinct builds, with a fresh server each.

The pinned engine's `SamplingParams` defaults to skipping cache reads when prompt scores are requested. Explicitly set `skip_reading_prefix_cache=False`, `prompt_logprob_start=262655` and `prompt_logprob_token_ids` to one singleton row per predetermined target. Append those same targets to the input. The first row predicts absolute token 262,656. Capture the engine's `prompt_token_id_logprobs` matrix with full unpadded vocabulary normalization, after softcap and before sampling, in FP32 natural logs. Exclude the incidental one-token decode. Use the engine interface because [the existing HTTP teacher](../../../cdna2/serve.py) does not request this bounded scoring mode. Actual worker support and cache reuse require a device check.

## Offline replay

Prepare a private input JSON object with `history` and `branches`. For each of the three keys returned by [long_cache.build](../../../scripts/mi210/long_cache.py), supply its `suffix` and fixed `targets` token arrays. I used the native model and text headers, the expected code encoded without special tokens, then END and EOS. With the pinned tokenizer and the local renderer core adapted to its tokenizer interface, all eight lookup prompt hashes matched the historical summaries. This made eight targets per suffix and 56 per build. I used 2,048 only to exercise the planner.

```sh
export PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
python -m scripts.cpu_context history "$REDACTED_AUDIT"
python -m scripts.cpu_context plan --inputs "$INPUTS" --budget 2048 --measured "$M" --parity "$P"
python -m scripts.cpu_context compare --inputs "$INPUTS" --budget 2048 --measured "$M" --parity "$P" \
  --evidence "$CAPTURES"
```

Use site SHA-256 values for `M` and `P`. The capture object contains `manifest_sha256` from `cdna2.io.digest` of the plan and two `captures` ordered measured then parity. Each carries `site`, `build_sha256`, a unique `start_sha256`, observed `effective` and `score` fields matching the manifest, the live `cache` config and ordered `turns`. For each turn record `step`, `case`, `phase`, `reset_success` (true on reset, null otherwise), actual `cached_tokens`, returned `input_tokens` and `input_sha256` over the full forced input. Use `capture_rows` on the observed token list, causal start, requested ID matrix and returned score matrix to produce `rows`. Keep raw IDs private.

A dry run with budget 512 exited 1 with `256K requires one sequence and an explicit tested prefill budget above 512`. A [synthetic prefix mutation](../../../tests/tiers/cpu/test_cpu_context.py) was refused at `measured step 1 position 262656 wrong prefix_sha256`. The history and dry runs used real local inputs. Score comparisons used synthetic data only.

Base `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. The command below passed **41 CPU tests**. The staged diff passed `git diff --cached --check`. No model forward, new device run, between-checkpoint edit, speculative caching or 1M experiment was performed.

```sh
python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_context.py tests/tiers/cpu/test_long_cache.py
```
