# Independent Mini score preflight

**Q3 remains blocked.** The [example](../../../configs/oracle.example.json) has both historical inputs, two distinct held-out inputs, the pinned recipe and FP32 head, EOS and vocabulary declarations. It lacks continuations and an authenticated producer and reviewer. The [runbook](../../../REVIEW-RUNBOOK.md#independent-reference) paths had no private metadata, teacher logits or reviewed scores, and neither reference environment variable was set. The eight earlier BF16 and FP32 head records are [documented local diagnostics](../../../REVIEW.md). They cannot establish independence. No model ran.

## What to supply

The 14 December desktop recheck still found no reviewed bundle at the runbook paths. For the four prompts in the current template, the producer should supply **19 teacher rows** in case order. The first two prompts need three rows each, followed by six and seven for the held-out prompts. Each row contains 200,058 finite logits, giving 3,801,102 teacher values. The separate greedy trace starts after the full prompt. Its row count is the sum of the authenticated continuation lengths, which remain unknown. Recalculate these counts if the input set changes.

The template's row counts can be checked offline before transferring any full-width files.

```sh
python -c 'from cdna2.io import read; d=read("configs/oracle.example.json"); n=[len(c["token_ids"])-1 for c in d["cases"]]; print(n, sum(n), sum(n)*d["review"]["vocab"])'
```

1. Provide the exact producer source file or immutable source archive. Authenticate it against publisher semantics and the pinned Mini checkpoint, tokenizer and three loop passes. Supply its SHA-256 in both the metadata and the producer review field.
2. Provide separately reviewed calibration material and its SHA-256. Compare actual stage shapes for both activation inputs, NVFP4 four-versus-six MAE and scale direction, MXFP8 rounding, routing and weight application, loop visits, accumulation and BF16 boundaries, FP32 output head and softcap. Include external fixtures, stage error envelopes, top-candidate margins and held-out checks. A matching file digest alone leaves all of these open.
3. Supply private metadata with the original and held-out inputs, exact continuations, ordered greedy hash and genuine reviewer declarations. Supply one ordered teacher logit row per target with the full preceding prefix and 200,058 finite values. Supply the oracle-built score file and its independently recorded SHA-256.
4. Supply the separate free-running greedy trace and its recorded SHA-256. For replay by this checker use the teacher JSONL fields, with position 1 after the complete prompt, then the prompt plus every previous winner. Include one row per continuation token through EOS or the agreed generation length. The checker compares the exact first maximum on each row and rejects any continuation after EOS. Authenticate the generation settings, termination length and trace provenance externally.

## Offline replay

Use the [checker](../../../scripts/cpu_reference.py) from the checkout root with the controller interpreter. The first invocation exercises the supplied template and exits 1. The second shows the full input contract using private path variables. A separate metadata digest is optional.

```sh
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m scripts.cpu_reference --metadata configs/oracle.example.json
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m scripts.cpu_reference \
  --producer "$SOURCE" --calibration "$CALIBRATION" --metadata "$META" \
  --logits "$RAW" --scores "$SCORES" --scores-sha256 "$REVIEWED_SCORE_SHA" \
  --greedy-logits "$GREEDY_RAW" --greedy-logits-sha256 "$GREEDY_TRACE_SHA"
```

Redacted excerpt from the first invocation

```json
{
  "status": "blocked",
  "qualified": false,
  "independence_verified": false,
  "checks": {
    "inputs": "ok",
    "recipe": "ok",
    "head_eos_vocab": "ok",
    "producer": "missing",
    "calibration": "missing",
    "greedy_ids_sha256": "missing",
    "teacher_rows": "missing",
    "greedy_rows": "missing",
    "scores": "missing"
  }
}
```

The checker hashes the bytes consumed, limits each JSONL row and metadata or score document to 16 MiB, and reconstructs the teacher targets and top eight with `oracle.score_logits`. It checks the complete rebuilt score object, `oracle.greedy_hash` and `oracle.reviewed`. Teacher rows end before the last prompt token. They cannot prove the first free-running decision or later greedy IDs. Even an exit of 0 means only `consistent_local_only`. The source is never executed and the checker cannot grant qualification.

## CPU verification

On base `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2` the following command passed **36 tests** including the two existing oracle cases. The [new tests](../../../tests/tiers/cpu/test_cpu_reference.py) include full-width synthetic reconstruction, stale bytes, altered scores, missing or reordered rows, invalid dimensions, nonfinite logits, duplicate keys and cases, wrong prefixes, greedy divergence, post-EOS tokens and diagnostic relabelling. No reviewer declaration was generated by the checker or the new fixtures. The template rehearsal returned the blocked result above. The staged diff passed `git diff --cached --check`.

```sh
python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_reference.py \
  tests/tiers/cpu/test_review.py::test_reviewed_reference_and_prefixes \
  tests/tiers/cpu/test_review.py::test_reviewed_full_vocabulary_ingestion
```

Once the reviewer authenticates the package, compare Mini on the same teacher prefixes and exact greedy continuations. Check the first differing token, top margins and per-case NLL against the existing [qualification rules](../../../cdna2/qualification.py). A device self-comparison cannot resolve the historical NLL differences.
