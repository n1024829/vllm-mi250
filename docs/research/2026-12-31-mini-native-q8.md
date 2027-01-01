# Native Mini Q8v on one MI210 · 31 December 2026

**Direct Q8v matched installed Q16 and restored Q16 on all declared
inputs.** Job 13248 completed in 649 seconds with exit `0:0`. An
independent audit matched all 41 records against
[the #366 comparison](2026-12-31-mini-q8-quality.md), including both
chat failures. This passes [#428](https://github.com/n1024829/vllm-mi250/issues/428)
for the separate timing and DSpark screens. Q16 remains the default.

## What changed

The [private TP1 reader](../../scripts/mini_native.py) used all 24 query
heads and eight KV heads directly on the existing BF16 pages. It processed
eight query rows per block, accumulated in FP32 and merged only the
64-token tiles covered by the live sequence length. It reset split masses
to negative infinity and left value partials uninitialised. No cache
repacking, shared kernel change or production registration was needed.

The [worker](../../scripts/mini_q8_worker.py) ran installed Q16 first at
each selected full-attention visit. It required finite, bitwise identical
BF16 output before passing Q8v results to the model. The candidate ran on
teacher chunks and singleton decode. Generation prefill and local attention
were unchanged. Each singleton also ran with a table sized for at least
262,928 tokens, invalid spare pages and NaN-filled value partials. That
output matched the compact run in all 4,408 checks. **Live lengths were
23–1,835 tokens in this wide-table check.** It establishes no long-history
or 256K capacity result.

| Workload | Direct visits | Additional wide checks | Result in all three arms |
|---|---:|---:|---|
| Six teachers | 72 | 0 | 3,968 matching full-vocabulary rows |
| Greedy and streamed | 240 | 240 | All 16 decisions matched the teacher |
| JSON readiness | 648 | 648 | 81 tokens, correct stop |
| Subtraction | 464 | 464 | 58 tokens, correct stop |
| Planet name | 360 | 360 | 45 tokens, correct stop |
| JSON tool description | 1,016 | 1,016 | 128 tokens, failed at cap |
| Multi-turn recall | 664 | 664 | 83 tokens, correct stop |
| Long recall | 1,016 | 1,016 | 128 tokens, failed at cap |

All 8,888 reader and merge pairs had compiled receipts. The reader
(`4631d813f902`) used 48 BF16 16×16×16 matrix instructions. Both merge
variants (`617159ae4a07`, `86313a4b2cc8`) disabled FP fusion. All three
reported zero register spills. Repeated calibration, initial Q16 and
restored Q16 recorded zero candidate launches.

## Output and rollback checks

The [driver](../../scripts/mini_q8_quality.py) repeated a separate
128-token Q16 calibration, then ran each of 13 cases in the same engine
with Q16, Q8v and restored Q16. The audit reconstructed coverage and
digests from the private events and responses. The teacher prompts and
all 41 response files also matched job 13159 byte for byte.

- Prose, code, arithmetic, editing and dialogue each supplied 384 rows.
  Retrieval supplied 2,048. All ordered SHA-256 digests of 32-row FP32
  blocks matched across 200,058 finite logits per row. All 3,962 forced
  scores and top-eight lists matched, including one arithmetic near-tie.
- The largest absolute greedy decode-to-teacher gap was 0.000007749 nat,
  strictly below 0.02. Generated IDs, stops and grades matched the control.
  Both capped failures spent 126 tokens reasoning and returned no final
  answer with effort set to `none`.
- At asynchronous depth two, each of the four natural stops per arm had
  one discarded lookahead step. Capped responses had none. All 18
  one-token responses to the 32-token control prompt matched before the
  worker switched arms.

Job 13243 failed on signal 9 after 578 seconds with 34 of 41 records
and no recorded mismatch. The cause remains unknown. Job 13248 restarted
from the same manifest in a fresh directory. Only the complete retry
counts toward the result. Both jobs together used 1,227 GPU seconds.

## Reproduction and limits

Use the [private build procedure](2026-12-31-mini-q8-quality.md#reproduce-the-comparison)
with [tested commit `884c4c3`](https://github.com/n1024829/vllm-mi250/commit/884c4c32444af2ea712f4095b0df5b1c8070b75c)
as `study` and add `--direct` immediately after both `stage` and `run`.
Keep the pinned reader input and Torch-first bootstrap. Run target-only,
eager TP1 with prefix caching off, one active request, a 4,096-token
limit and 512-token chunks. The checkpoint and worker identity checks
passed despite the same optional expert-parallel extension warning.

- `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
  with publisher precision and BF16 KV.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.
  SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Installed private wheel SHA-256 `0b4b81b51a9aa2c5afcd4a00dce3213a8e5095bd4f4ea28e472f44814e9d5448`.
  Worker site SHA-256 `c8bdb3bb15dbddd74b26d83c54c552d11a76b3e18a22663cabdf63dabcb47274`.
- MI210 gfx90a, 104 CUs, HIP 7.16.26385, torch 2.13.0+rocm10.1.0,
  Triton 3.8.0+git669b31ac.rocm10.1.0 and vLLM 0.35.0+rocm101.
  Peak PyTorch allocation including cache and probes was 63,562,883,584
  bytes (59.20 GiB).

This small fixed suite supports exact comparisons on these inputs only.
It measures no speed, multi-device behaviour, sampling or graph replay.
For rollback, discard the disposable wheel and caches and restart with
the regular wheel and Q16. No serving profile changed.
