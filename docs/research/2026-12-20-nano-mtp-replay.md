# M2.2 · Nano depth-one MTP replay · 20 December 2026

**The native CPU draft matched 125 of 187 greedy proposals (66.84%).** The five continuations reconstructed all 320 target decisions. The [eager MI210 qualification](2026-12-20-nano-4k-mi210.md) left MTP untested. This replay uses the locked target histories offline. It establishes neither device speed nor scheduler rollback.

## Measured rounds

Each request starts with a target seed. A rejection emits a correction. An acceptance emits the proposal and a target bonus, so the verifier skips the intervening proposal opportunity. A final singleton has no bonus budget and comes from the target alone.

| Prompt | Proposed | Accepted | Rate | Corrections | Bonuses | Round tokens | Target tail | Tokens/round and break-even cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English | 38 | 24 | 63.16% | 14 | 24 | 62 | 1 | 1.632× |
| French | 42 | 20 | 47.62% | 22 | 20 | 62 | 1 | 1.476× |
| Code | 37 | 26 | 70.27% | 11 | 26 | 63 | 0 | 1.703× |
| Maths | 34 | 29 | 85.29% | 5 | 29 | 63 | 0 | 1.853× |
| JSON | 36 | 26 | 72.22% | 10 | 26 | 62 | 1 | 1.722× |
| Pooled | 187 | 125 | 66.84% | 62 | 125 | 312 | 3 | 1.668× |

For a full round to save time, drafting, verification and recovery together must cost less than `1 + accepted / proposed` matched target-only steps on average. For example, French allows about 47.6% extra time per round. The pooled estimate weights rounds and assumes equal target step costs. It excludes five seeds and three tails. Short locked prompts give no estimate for general traffic, sampling or long contexts.

## Evidence and reproduction

The [offline driver](../../src/vllm_cdna2/models/mistral5_nano/mtp_replay.py) requires an explicit subcommand. Run each in a separate CPU-only process using the pinned PyTorch 2.13.0+rocm10.1.0 libraries, AVX2 and OpenBLAS with one BLAS thread. Use fresh private outputs under ignored `runs/`. The kit contains the transfer plan and both sealed references. The draft root contains the checked headers, sample ranges and full draft, with the locked Tekken file in its parent.

~~~sh
module=vllm_cdna2.models.mistral5_nano.mtp_replay
python -m "$module" capture "$model" "$kit" runs/m22/target
python -m "$module" run "$draft_root" "$kit" runs/m22/target runs/m22/replay.json
~~~

- Regenerated the five histories with the [unchanged oracle](../../src/vllm_cdna2/models/mistral5_nano/reference_4k.py), five workers and revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`. The checkpoint was streamed into temporary native WSL storage before hashing and mapping. Both sealed inputs remained read-only. The generated reference SHA-256 matched `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317` byte for byte.
- Matched each recorded input sequence to the full prompt and all but the final output. Retained 345 BF16 rows privately. Hidden file SHA-256 was `06813e5e791d037f364e680bc87d0c905b0ff9eca4ad21f64d2ec46285c6e980`. Independent full-vocabulary rescoring over 262,144 IDs matched 320/320 argmax IDs, all length finishes and every score exactly (0.10 nat limit). The largest first-eight gap against the separate original was 0.057480 nats.
- Used [greedy replay](../../src/vllm_cdna2/models/mistral5/mistral5_spec.py) at depth one. Following `pre-migration-2026-12-19:nano/mtp_opportunities.py`, target row *j* and token *j + 1* predict token *j + 2*. Compared the native paged draft with a contiguous cache rebuilt from committed target pairs. All 340 pairs matched on BF16 KV prefixes, hidden outputs and route IDs. All 187 visited proposals agreed on full-vocabulary winners. Of 62 rejections, 61 had another full round. The other ended with a target singleton. Replay SHA-256 was `1918e89d959134c6f53bb7aef58bb17be8fddfdeb655dc761e3382d541802433`.

## Forced recovery checks

The [numerical tests](../../tests/draft_cpu/test_nano_mtp_replay.py) use synthetic projections and real CPU cache operations across 44 blocks. They force rejection, poison discarded storage, accept the next proposal and resume again. The [rollback verifier](../../src/vllm_cdna2/models/mistral5_nano/rollback.py) compares live convolution, FP32 recurrent snapshots, sparse KV, index keys and scales, routes and residuals with clean serial steps. An interleaved short peer and a fresh request reusing cancelled slots also match serial controls. A separate negative test corrupts committed draft KV. No forced outcome enters the table. These checks simulate metadata and do not run a scheduler or a speculative full-weight target window.

## Device gate and rollback

No GPU run was authorised or performed. Estimate 90 minutes on one pre-staged MI210 for the [existing 4K schedule](2026-12-20-nano-4k.md), including five minutes for shutdown. Keep graph replay and optimised prefill disabled. Require two clean passes, exact IDs and stops, scores within 0.10 nats, a real acceptance and a rejection followed by a serial-matching continuation including all live state. Stop on any mismatch. Check memory fit and cancellation on device before timing.

After parity, measure fresh target → depth one and depth one → target launches on matched inputs. Report median and spread by order. Compare separately against the fastest qualified target before considering deeper proposals. TP2 reduction order remains open. To roll back, omit the offline commands. For a future device trial remove speculation, restart with empty caches and repeat the known eager target controls. Production stays unchanged.
