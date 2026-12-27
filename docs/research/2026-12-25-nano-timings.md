# Nano single-request timings on MI210, 25 December 2026

M2.43 on #55. One MI210, TP1, BF16 ordered target, speculation and prefix
reuse off, no optional GDP fusions, standard prefill, 512-token chunks,
4,096 context, greedy with two requested logprobs. Same checkpoint and
runtime as the [TP2 study](2026-12-25-nano-tp2.md#configuration-and-evidence).

- Job 12206 assumed two outputs. The route prompt returns EOS immediately.
- Job 12208 at `3b836baeb89b8704babc4e3f93955a5e0362d4b4` completed all
  eight eager controls, then rejected one async warm lookahead after EOS.
  Wheel SHA-256 `009592c038309be0a8781583c7a3444b908c79e4c4d966292a9b17f17d8942f9`.
- Job 12212 at `f725a662532f27bc390b9315561f7a9be66b61b0` verified the
  control file hash and completed both graph orders in 35m23s, exit 0:0.
  Wheel SHA-256 `daa6a39083438c99b882ec6ca33fe61c5f9c08464135bcb15edf50f86ba066eb`.
  Run [workloads.run](../../src/vllm_cdna2/models/mistral5_nano/workloads.py)
  with `VLLM_CDNA2_NANO_GRAPH_4K=1`. Clear it for eager rollback.

English and code use sealed scores. Other cases compare with eager controls.
Both boundary cases ignore EOS to fill exactly 4,096 positions. Every prompt
and output digest and finish matched. Maximum score error was 0.000248 nat
or less (0.10 limit). Route had a single output, no decode interval and
exactly one pipelined warm replay, excluded from delivered tokens.

F follows table order, R reverses the prompts in a fresh engine. Cold elapsed
includes first graph use after invalidation per prompt. Warm cells show median
(min–max) of three subsequent trials. Reset request caches each time.
Device events cover target prefill forwards only. TTFT includes host work.
Decode excludes the first output. Overall rate counts all outputs over
request time. Peak allocated GiB includes the cache and cold trial.

| Order | Case | In+out | Cold s | Device prefill ms | TTFT ms | Decode tok/s | Overall tok/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F | english | 6+64 | 5.81 | 680.00 (679.68–680.25) | 694.04 (693.62–694.10) | 13.22 (13.22–13.22) | 11.72 (11.72–11.72) | 53.363 |
| F | code | 7+64 | 5.83 | 783.17 (780.55–785.40) | 797.06 (794.38–799.30) | 13.22 (13.21–13.22) | 11.50 (11.50–11.51) | 53.363 |
| F | weather | 18+64 | 5.54 | 373.17 (372.93–374.35) | 387.23 (386.96–388.54) | 13.22 (13.22–13.22) | 12.42 (12.42–12.42) | 53.363 |
| F | library | 19+64 | 5.44 | 387.35 (386.96–387.57) | 401.87 (401.25–402.02) | 13.22 (13.22–13.22) | 12.38 (12.38–12.38) | 53.363 |
| F | route | 26+1 | 0.65 | 472.77 (472.43–474.66) | 487.17 (487.15–733.62) | — | 2.05 (1.36–2.05) | 53.363 |
| F | passage | 265+64 | 10.19 | 4102.09 (4093.84–4106.19) | 4117.13 (4108.82–4121.52) | 11.29 (11.29–11.29) | 6.60 (6.60–6.61) | 53.700 |
| F | boundary | 4088+8 | 73.05 | 71439.72 (71418.83–71526.69) | 71522.99 (71502.04–71610.58) | 11.17 (11.17–11.17) | 0.11 (0.11–0.11) | 54.055 |
| F | sustained | 3968+128 | 81.07 | 69399.53 (69398.57–69435.81) | 69482.76 (69481.85–69519.49) | 11.15 (11.15–11.15) | 1.58 (1.58–1.58) | 54.055 |
| R | english | 6+64 | 5.99 | 840.07 (839.66–840.27) | 856.74 (856.45–857.07) | 13.13 (13.13–13.13) | 11.32 (11.31–11.32) | 53.363 |
| R | code | 7+64 | 6.12 | 973.64 (971.29–974.29) | 990.17 (987.91–990.81) | 13.12 (13.12–13.12) | 11.05 (11.05–11.06) | 53.363 |
| R | weather | 18+64 | 5.58 | 423.28 (423.15–423.60) | 439.80 (439.41–439.83) | 13.13 (13.13–13.13) | 12.22 (12.22–12.22) | 53.363 |
| R | library | 19+64 | 5.59 | 436.29 (435.67–436.43) | 452.68 (452.65–453.05) | 13.12 (13.12–13.12) | 12.18 (12.18–12.18) | 53.363 |
| R | route | 26+1 | 0.90 | 525.88 (524.75–527.78) | 544.12 (541.61–816.24) | — | 1.84 (1.23–1.85) | 53.363 |
| R | passage | 265+64 | 10.54 | 4522.68 (4514.40–4531.02) | 4541.37 (4532.59–4549.57) | 11.24 (11.24–11.24) | 6.31 (6.30–6.31) | 53.700 |
| R | boundary | 4088+8 | 76.59 | 75597.85 (75498.42–75617.60) | 75685.34 (75586.57–75705.61) | 11.14 (11.14–11.15) | 0.10 (0.10–0.10) | 54.055 |
| R | sustained | 3968+128 | 85.81 | 73055.38 (73031.42–73107.43) | 73141.72 (73118.64–73193.82) | 11.08 (11.08–11.08) | 1.51 (1.51–1.51) | 54.055 |

Long prefill dominates total request time. At 3,968+128 the two warm decode
medians differ by less than 1%, while TTFT changes by about 5%. Compare
both orders before attributing a gain to a change. The repeated passage
is the next test for a 512-position capture bucket.

## Medium graph bucket

Job 12213 at `f8d2e65fe9893a7e6badb1ff6850edd6c71a8d58` completed
0:0 in 19m37s on one MI210. Same image, model and target-only graph
settings, wheel SHA-256
`bcd97cd98ca29d102a88d35c12640e8e29f4b3322b3ab87210cf32396105c3ab`.
M2.34 trace replay predicted 32,256 padded key positions instead of
129,024 across the passage's 63 decode steps. Only the graph width changed.

Set `VLLM_CDNA2_NANO_GRAPH_512=1` for the extra bucket. Unset for
128/2048/4096. Both candidate engines captured 128 and 512, both controls
128 and 2048. Each fresh engine first ran 510+8 against the first control.
The candidate used two warmups across the 512 boundary. The control used
one. Both scored prompts matched IDs and stops. Maximum score errors
were 0.000248 nat or less on English and zero on the passage.
Warm median (min–max) over three trials after cold capture per prompt.

| Engine | Case | Decode tok/s | Elapsed s | Peak GiB |
|---|---|---:|---:|---:|
| Base 1 | English | 13.147 (13.146–13.149) | 5.588 (5.587–5.588) | 53.285 |
| Base 1 | Passage | 11.208 (11.203–11.210) | 10.105 (10.103–10.108) | 53.622 |
| 512 1 | English | 13.130 (13.128–13.132) | 5.636 (5.634–5.637) | 53.285 |
| 512 1 | Passage | 12.649 (12.649–12.652) | 9.585 (9.582–9.586) | 53.622 |
| 512 2 | Passage | 12.653 (12.653–12.653) | 9.475 (9.467–9.476) | 53.622 |
| 512 2 | English | 13.133 (13.133–13.134) | 5.598 (5.597–5.598) | 53.285 |
| Base 2 | Passage | 11.196 (11.196–11.197) | 10.148 (10.141–10.150) | 53.622 |
| Base 2 | English | 13.118 (13.115–13.118) | 5.601 (5.599–5.604) | 53.285 |

Passage decode improved 12.9% and 13.0%. Total request time fell 5.2%
and 6.6%. English decode changed −0.13% and +0.12%. Keep this opt-in
for medium histories. Requests crossing the new boundary can pay another
capture. Do not extrapolate to mixed traffic or MTP.

## Independent vocabulary readout

Job 12217 at `a3e87fb558eb9397ab524bce8f33e127540f3885`, wheel SHA-256
`17612382b95b08b58d43e5cb23639ba6782977c82b35ec948ec36d41001e68df`,
captured actual TP1 graph BF16 outputs on MI210 before timing. The capture
checked each input ID, absolute position and row count. The CPU [audit](../../src/vllm_cdna2/models/mistral5_nano/history_audit.py)
projected the final prompt and 63 decode rows per prompt against the full
publisher head in FP64. It matched 320/320 sealed winners, five length
finishes and all scores within 0.000282 nat. This independently checks
readout given the GPU states, without independently regenerating them.

The independent five-worker CPU regeneration in 12209 on
`40c0dd73df595ba916f52a77a373145f5c54c954` used the same pinned runtime,
AVX2 and one OpenBLAS thread per worker. Wheel SHA-256
`fc7d08a2a6f04fb6d4e6f3dda8c84a31237093aa6f328754ce358a7980c2c290`.
It passed the original short gate but failed the extended greedy gate.
Each first divergence coincides with the smallest FP64 winner margin of
that GPU continuation. The cause of CPU drift is unresolved.

| Prompt | Minimum margin | Decision | First CPU token mismatch |
|---|---:|---:|---:|
| English | 0.028081 | 62 | 62 |
| French | 0.031868 | 34 | 34 |
| JSON | 0.024743 | 47 | 47 |
| Code | 0.059354 | 5 | None |
| Maths | 0.198087 | 3 | None |

Do not replace sealed inputs with regenerated output. Omit the offline
capture to return to the ordinary target check.

## Depth one at the context limit

Job 12217 above completed 0:0 in 48m20s with four fresh engines on one
MI210. The same ordered target and scored settings as M2.43 were used.
For MTP replace `VLLM_CDNA2_NANO_GRAPH_4K=1` with
`VLLM_CDNA2_NANO_MTP_GRAPH=1` and `VLLM_CDNA2_NANO_MTP_BATCH_GDP=1`
at depth one. Reverse those settings and disable speculation for rollback.

All four engines matched the eager IDs, stops and scores exactly for
4,088+8 and 3,968+128. Each MTP arm also passed five short serial cache
audits and verified 32 batched GDP layers during graph capture. The
sustained trials ran 67 warm verification replays versus 127 target-only
replays. Replay counts alone do not measure nonterminal acceptance.

Warm median (min–max) for three repetitions after a cold pass.

| Engine | TTFT s | Decode tok/s | Elapsed s | Overall tok/s | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Target 1 | 73.821 (73.748–73.828) | 11.067 (11.064–11.069) | 85.294 (85.226–85.303) | 1.501 (1.501–1.502) | 54.055 |
| MTP 1 | 70.960 (70.924–70.995) | 13.619 (13.619–13.621) | 80.285 (80.249–80.320) | 1.594 (1.594–1.595) | 55.659 |
| MTP 2 | 73.697 (73.624–73.771) | 13.592 (13.591–13.594) | 83.039 (82.967–83.116) | 1.541 (1.540–1.543) | 55.659 |
| Target 2 | 69.419 (69.366–69.500) | 11.089 (11.087–11.091) | 80.869 (80.819–80.954) | 1.583 (1.581–1.584) | 54.055 |

Decode improved 23.1% and 22.6%. Elapsed time changed −5.9% and +2.7%.
Prefill variation exceeded the roughly 2.1 seconds saved in decode.
MTP used another 1.604 GiB. The input repeats a token pattern and only
16 unique IDs appeared among the 128 outputs. Keep the gain specific to
this decode workload and check independent technical prose separately.

## CPU reproducibility follow-up

Offline job 12221 at `6079531ab560057b3f8cd7eca2bcaf6931f96073`
used the other compute node and wheel SHA-256
`9bb6f9136ee2dab8c628ed54e3369c9d82fb6580ac473b23be720a5cfe3e88ab`.
OpenBLAS identified the default dispatch as Zen and the explicit AVX2
choice as Haswell. Both matched the ordered GDP output and state on
one synthetic shape. The unchanged oracle with Haswell produced the same
reference SHA-256 as 12209,
`4961f1a838a7a12e13cf3a9e58b21a467de4e8fbac59f355370fc68056a8fe6f`.
Both runs matched the original eight decisions and scores exactly for
every prompt. Both failed the sealed 64-token comparison. The dispatch
change did not recover the [prior CPU history](2026-12-20-nano-mtp-replay.md).
Keep the CPU capture gate closed until a matching original capture or
a reproducible original environment is available.

### Transfer and admission follow-up

25 December, one MI210, same pinned image and scored ordered graph controls as above.
The loader shards routed experts only. The BF16 output matrix is replicated
(262144 × 3072, no shard axis). The official draft declares
`has_own_lm_head = False`. There is no vocabulary gather for a local argmax
to replace. Preserve full device logits and stock greedy, stop and score handling.

| Job | Commit | Plugin wheel SHA256 |
|---|---|---|
| 12215 | 3f9195d4c17d02868679a8b18ca9315ad64ab3c0 | 52be224bb3f29632ba40619dc5100494c6a9b7154ac784c0c7e3879b454b66d8 |
| 12223 | 968d2030c53c6647f39eb16008e29eccb018eb29 | 218a61baa8344c1a3b1371d6e3261b2f815c0b1f64b3dc6e0255be03b1454657 |
| 12222 | 968d2030c53c6647f39eb16008e29eccb018eb29 | 6e3dbf1ebacf41440674e0082f091cb8fa00864c9ec8cd7dc043f8d54334c113 |
| 12225 | 51c950f6256143c2a1c8b6b3eb662632960756ab | 54250d061d0ff8dcfb08d47a11c320ec599f7c4415a08bc6423350a8be5168ab |

12215 completed forward controls before the subsequent diagnostic failed.
12223 completed reverse controls with corrected asynchronous accounting.
Across English, code, library and weather (64 outputs), batching validation
reads reduced observed read calls from 631 to 127 and traced bytes from
7244 to 5732. Output copies remained 64 (65 after a pipelined terminal
on reverse library). Peak 53.363 GiB. Three warm samples per prompt.
Forward decode medians ranged from 13.154–13.156 to 13.177–13.182 tokens/s,
reverse from 13.122–13.128 to 13.168–13.169. Keep the default unchanged.
Unset `VLLM_CDNA2_NANO_BATCH_READS` to restore individual reads.

12222 used 3968 tokens of technical prose plus 128 generated tokens.
Depth one accepted 55/70 eligible proposals in each trace. Both orders
matched eager outputs. Three warm trial medians per arm follow.

| Order | Target decode t/s | MTP decode t/s | TTFT s, target / MTP | Elapsed s, target / MTP |
|---|---:|---:|---:|---:|
| Target first | 11.101 | 12.901 | 70.19 / 70.65 | 81.63 / 80.49 |
| MTP first | 11.129 | 12.892 | 74.97 / 70.48 | 86.38 / 80.34 |

12225 selected depth one before each fresh engine using only English and
code calibration. Library improved from 13.232 / 13.152 to 13.892 / 13.895
tokens/s. Weather regressed from 13.234 / 13.150 to 12.537 / 12.538.
This does not justify a global policy. Retain the target-only fallback
without speculative configuration. Test within-request adaptation separately.
