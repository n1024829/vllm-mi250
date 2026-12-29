# Nano router composition on one MI210 · 28 December 2026

[Issue #134](https://github.com/n1024829/vllm-mi250/issues/134)
measures the effect of fusing routing in the existing fused target.
[Job 12505](https://github.com/n1024829/vllm-mi250/blob/8e5dfa1/docs/research/2026-12-27-nano-mi210.md)
attributed about 20% of fused short decode GPU time to routing.
Even eliminating that entire share would suggest only about 19 tokens/s
from 15.24 at fixed overhead. The router changes only part of that work.

## Reproduction

Job 12670 on one MI210 used private integration
`979613ed3366b7a0d8781e8202ef111915e548d7` of main `f85d589`
with `42a751221f126f043ce88a9fb3cba7fbe4f99633`. The runtime and wheel
SHA-256 digests were
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and `770773ba1c6efe2e58b060615545f6da6c8a1474a086776a86f67e0cad22de6e`.

Use the locked Nano checkpoint, 4K kit, TP1, 512-token chunk limit,
two admitted slots with one active sequence, ordered prefill and graph
decode, scalar index, no prefix reuse and no proposals. Enable both
`VLLM_CDNA2_NANO_CONV_SILU` and `VLLM_CDNA2_NANO_GATED_RMS`.
Set `VLLM_CDNA2_NANO_FUSED_ROUTER=0` for B and `=1` for C.
Use fresh workers B C C B. In every worker run the six-token English
and seven-token code inputs with a 64-decision cap and natural stopping.

First use a separate graph with state recording. Each arm checked both
outputs against the sealed oracle with exact IDs and stops and a
0.10 nat chosen-score limit. Across arms require identical IDs, scores,
stops, ordered expert IDs over 63 decode steps and first and final
residual and recurrent snapshots. All four receipts had digest
`d9f9c1d6cca45d40bdab32c481de4e2d5d6a64a95cf283a7eccbe67c286ca2b4`.

Discard this graph, remove the recorder, reset dispatch counters and
empty the allocator cache. Warm once then time three requests for each
prompt. Verify 32 convolution and 32 gated RMS calls per body and exactly
28 router calls in C. Both guards in C reported one warmup, one capture
and 503 replays, matching the graph. Every scored trial replayed 63
times. B2 restored the original pair with fresh graphs and caches.

## Matched short decode

Times and rates show the median (min–max). Decode uses 63 intervals after the
first token. Peak allocation is the worker maximum after parity, in bytes.

| Prompt | Arm | Decode t/s | TTFT s | Prompt t/s | Elapsed s | Peak |
| --- | --- | --- | --- | --- | --- | --- |
| english | B1 | 15.130 (15.128–15.133) | 0.7909 (0.7907–0.7936) | 7.59 (7.56–7.59) | 4.955 (4.954–4.957) | 57302535680 |
| english | C1 | 17.574 (17.571–17.577) | 0.7553 (0.7539–0.7555) | 7.94 (7.94–7.96) | 4.340 (4.339–4.341) | 57302535680 |
| english | C2 | 17.807 (17.804–17.811) | 0.7676 (0.7674–0.7680) | 7.82 (7.81–7.82) | 4.305 (4.305–4.306) | 57302535680 |
| english | B2 | 15.272 (15.271–15.274) | 0.8211 (0.8188–0.8226) | 7.31 (7.29–7.33) | 4.946 (4.944–4.947) | 57302535680 |
| code | B1 | 15.132 (15.130–15.134) | 0.9107 (0.9102–0.9119) | 7.69 (7.68–7.69) | 5.075 (5.073–5.075) | 57302535680 |
| code | C1 | 17.573 (17.572–17.574) | 0.8714 (0.8668–0.8731) | 8.03 (8.02–8.08) | 4.457 (4.452–4.458) | 57302535680 |
| code | C2 | 17.809 (17.807–17.810) | 0.8857 (0.8845–0.8880) | 7.90 (7.88–7.91) | 4.423 (4.423–4.425) | 57302535680 |
| code | B2 | 15.271 (15.269–15.271) | 0.9485 (0.9461–0.9494) | 7.38 (7.37–7.40) | 5.074 (5.072–5.075) | 57302535680 |

## Decision

Compare each C with its paired B, using C/B minus one. The
[predeclared rule](https://github.com/n1024829/vllm-mi250/issues/134)
requires at least 3% faster median decode, every C rate above every
paired B rate, no additional peak allocation and at most 5% regression
in median first-token and total latency. Apply it separately in every
row.

| Order | Prompt | Decode | TTFT | Elapsed |
| --- | --- | --- | --- | --- |
| B1 then C1 | english | +16.15% | -4.50% | -12.43% |
| B1 then C1 | code | +16.13% | -4.31% | -12.17% |
| C2 then B2 | english | +16.60% | -6.51% | -12.96% |
| C2 then B2 | code | +16.62% | -6.62% | -12.82% |

Retain C for this short single-request comparison. All four comparisons
passed with identical peak allocation. Neither prompt reaches the
[20 tokens/s target](https://github.com/n1024829/vllm-mi250/issues/104).
Keep the defaults unchanged. Disable the router in a fresh process for
the measured B rollback. Clear all three flags to restore unfused decode.
The experiment did not measure an unfused arm, concurrent traffic, long
prompts, TP2 or native MTP. Those comparisons and promotion remain on
[#79](https://github.com/n1024829/vllm-mi250/issues/79).

Job 12670 ran 18 draft and 59 runtime CPU checks before model loading.
Rechecking the patch with main `1dac937` passed 37 focused CPU checks.
The newer prefill tile selector is off when the fusions are enabled.
These short prompts also fall below the changed projection boundary.
The timed path still uses `nano_full.generate` in-process. The runner
recovery changes do not enter this path. All timings above come from
the listed GPU revision.
