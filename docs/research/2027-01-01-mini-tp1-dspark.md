# Mini greedy DSpark replay on one MI210 · 1 January 2027

**Native Q8v matched Q16 on all 352 full-attention visits during target
graph replay.** With either reader, the official seven-token DSpark
decoder produced the same 256 token IDs and four length stops as the
target alone. This answers the [TP1 compatibility question](https://github.com/n1024829/vllm-mi250/issues/434)
for three short prompts and one repeat. Keep Q16 as the default.

## Test and recovery

Job 13282 completed in 1,104 seconds with exit 0 on one MI210. The
[driver](../../scripts/mini_tp1_dspark.py) started four fresh servers in
order. It ran eager Q16 target-only, Q16 with DSpark, native Q8v with
DSpark and finally eager Q16 target-only again. The same private wheel
ran throughout. Only the third server installed the comparison hook.

All servers used TP1, a 4,096-token limit, a 512-token batch budget,
publisher precision, BF16 KV and no prefix caching. The target-only
servers allowed one sequence. DSpark allowed four, captured decode
graphs for sizes one through four and used standard rejection with
greedy proposals and verification. Each test issued one request at a
time with 128 prompt tokens and a fixed 64-token output. The length cap
excludes natural-stop coverage.

| Prompt | Target graph steps | Full-attention visits | Verifications contributing output | Nonterminal rejections | Positions rolled back before the cap |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 12 | 96 | 11 | 4 | 19 |
| Weather | 9 | 72 | 8 | 0 | 0 |
| Python | 11 | 88 | 10 | 8 | 11 |
| Arithmetic again | 12 | 96 | 11 | 4 | 19 |
| Total per DSpark run | 44 | 352 | 40 | 16 | 49 |

Each width-eight target step verified seven proposed tokens. One extra
step per request was in flight at the cap. Its callback retired without
emitting tokens. All 44 steps count for dispatch. Only the 40 live
verification returns count toward the acceptance histories. The draft
worker separately replayed 45 singleton graphs per run, including calls
after prefill. Three final calls skipped unnecessary proposal generation.

An independent audit paired each issue and return with the worker slot,
checked computed positions and pending placeholders, and matched every
emitted segment to the client stream. Both runs had identical per-step
acceptance counts, including the next verification after each rejection.
No request was preempted. Four distinct owners used the same slot. The
repeat reproduced the first prompt's complete stream and history after
two intervening owners. The evidence covers accepted lengths and emitted
IDs, without a comparison of the contents of discarded proposals.

## Dispatch and rollback

At capture, the hook retained Q16 and added the direct Q8v reader and
live-length merge from [#428](https://github.com/n1024829/vllm-mi250/pull/431)
for singleton full attention only. On replay it compared the BF16 bits,
checked finiteness and passed the Q8v result onward. Device counters read
at successive prefills and a final fence were 0, 96, 168, 256 and 352.
Each delta equalled eight visits per independently counted target step.
The cumulative error counter stayed zero. Prefill, local attention and
the draft implementation remained unchanged.

The four stream digests over generated IDs and finish reason matched
the original target and fresh rollback. Both target servers also matched
on 16 decode checks with maximum absolute teacher gap 0.000007749 nat.
Rollback disabled speculation and the candidate hook in a fresh process.
For normal serving discard the disposable wheel, graphs and caches and
restart the regular Q16 wheel.

## Memory and reproduction

Sampled device usage peaked at 63,865,561,088 bytes (59.48 GiB) with
Q16 DSpark and 63,932,682,240 bytes (59.54 GiB) with the instrumented
candidate. Each series has 16 samples and can miss transient peaks.
The candidate worker's PyTorch peak allocation through the final fence
was 62,414,005,248 bytes (58.13 GiB). This single comparison includes
both readers and device checks. It establishes no speed, sustained
capacity, sampling, concurrency, long-context or TP2 result.

Use the [private build procedure](2026-12-31-mini-q8-quality.md#reproduce-the-comparison)
at [tested commit `4938bef2a91fea9a0a7d66c17cdbd014681228d5`](https://github.com/n1024829/vllm-mi250/commit/4938bef2a91fea9a0a7d66c17cdbd014681228d5).
Use the reader already in that archive and retain the Torch-first
bootstrap. Bind the checkpoint read-only at the mount expected by
`tests.helpers.mini_live.MODEL`. Replace the staging command with
`PYTHONPATH=src python -m scripts.mini_tp1_dspark stage .` before building
the wheel. After installation, run
`python -u -m scripts.mini_tp1_dspark run "$WORK/evidence"` with a fresh
output directory inside the MI210 allocation. The optional Mooncake EP
extension warning recurred. The four worker identities and dispatch checks passed.

- `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
  with checkpoint digest `dc9fb872a135aff14b1b1e4ecc2204c0222eba807471937668ad0ce48481ecbe`
  and official draft SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`,
  SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
  torch 2.13.0+rocm10.1.0 and vLLM 0.35.0+rocm101.
- Installed private wheel SHA-256 `c9c48c654e17674e471796ccdf3ca3bc8875fe9ef1d8442c9d81b246155709f9`.
  All four worker sites reported `b87efda080f9075d558968052ddd2208b38aea80858e1dad5044c28b03a3744c`.
- Captured reader SHA-256 `72bede765d83c9df2e17a5b3dd46f3fd92ffbe4011ae52be5079c90ac89e4c61`
  and merge SHA-256 `617159ae4a071320b00a4c8b1a50abead1e89461c9c88f6ba1c7ac7f686f55b6`.
