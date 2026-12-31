# Two-row native Nano verification on MI210, 29 December 2026

**Reject the convolution and RMS pair for this increment.** Applying
both kernels to verification raised decode by 7.85–7.89% over native
depth one. The gain against fused target-only was 1.79–1.98%.
[The rule fixed before timing](https://github.com/n1024829/vllm-mi250/issues/157)
required at least 3% over **both** controls on each case in both
orders. All four comparisons missed. The experiment is removed.

## Reproduction and correctness

Use [200d142](https://github.com/n1024829/vllm-mi250/commit/200d14201c0d664714c108cc74aaea7b7a3684f7)
with the official target and draft, one MI210 and one active request.
Keep the ordered TP1 graph, ordinary vocabulary head, 512 batched
tokens and no prompt optimization. A uses the original target-only
convolution/SiLU and gated RMS pair. B uses the native depth-one
graph with batched GDP. C differs from B only during warm-up and
capture of two-row target verification. Leave draft, eager, prefill,
proposal, correction and publication unchanged.

On 28 December, step 12703.1 completed in 8 min 21 s with exit zero.
The parent allocation failed and the other GPU ran a separate study.
Use only the verified step for correctness. Compare B and C on the
five short controls and the 64-output code and editing cases. Both
captures in each arm verified 32 convolution and 32 RMS calls.
Intermediate words, routes, convolution and recurrent snapshots,
sparse history, proposals, prefix decisions, scores, tokens and stops
matched. Check committed short histories against serial controls.
Restoring the original graph and returning to target-only passed.

Both longer cases used 37 rounds for 63 post-first tokens. Among
36 full nonterminal windows each accepted 27 proposals and corrected
nine before resuming. The independent position counter excludes
terminal progress and lookahead. It recorded 26 accepts in 35 steps
and 61 committed positions on both cases. These denominators refer
to different windows. Neither fusion changed the acceptance pattern.

## Fresh-worker timing

Job 12852 completed in 26 min 4 s on one MI210 without a visible
overlapping allocation. It replaced the original pending job 12707
to apply the [startup control](https://github.com/n1024829/vllm-mi250/blob/5116b8d/docs/research/2026-12-29-nano-host-placement.md)
from #73. The lower CPU pair covered startup and inference for all
six workers, with 37 verified startup threads each. Run ABC then CBA.
Reverse prompt order on the second pass. Check the five short controls,
a one-token natural stop and a warmup. Clear state before each of
three uninstrumented trials with identical scored outputs and no
capture in the measured loop. Recheck position progress separately.
The final fresh target-only rollback passed.

Code and editing prompts have 26 and 63 tokens. Report median
(minimum–maximum) with peak allocated bytes across trials. Divide
63 by elapsed seconds after first delivery. This is a separate
native speculation comparison. It cannot be combined with the
cached-head, short-prompt rates for #104 or #109.

| Arm | Input | Replays | First token s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | Code | 63 | 0.4872 (0.4870–0.4875) | 15.1331 (15.1288–15.1339) | 4.6504 (4.6503–4.6512) | 57,298,495,488 |
| A1 | Edit | 63 | 1.0272 (1.0231–1.0315) | 15.1265 (15.1256–15.1318) | 5.1923 (5.1866–5.1964) | 57,346,296,320 |
| B1 | Code | 37 | 0.5053 (0.5051–0.5057) | 14.3026 (14.3006–14.3046) | 4.9101 (4.9093–4.9111) | 59,020,241,920 |
| B1 | Edit | 37 | 1.0436 (1.0434–1.0436) | 14.3006 (14.3004–14.3021) | 5.4490 (5.4484–5.4490) | 59,068,170,752 |
| C1 | Code | 37 | 0.5055 (0.5023–0.5066) | 15.4312 (15.4307–15.4330) | 4.5881 (4.5844–4.5894) | 59,020,241,920 |
| C1 | Edit | 37 | 1.0431 (1.0418–1.0441) | 15.4266 (15.4225–15.4288) | 5.1274 (5.1257–5.1281) | 59,068,170,752 |
| C2 | Code | 37 | 0.5055 (0.5048–0.5059) | 15.4338 (15.4324–15.4400) | 4.5867 (4.5862–4.5879) | 59,020,241,920 |
| C2 | Edit | 37 | 1.0461 (1.0437–1.0466) | 15.4379 (15.4372–15.4416) | 5.1265 (5.1248–5.1270) | 59,068,170,752 |
| B2 | Code | 37 | 0.5065 (0.5058–0.5069) | 14.3109 (14.3098–14.3152) | 4.9080 (4.9078–4.9091) | 59,020,241,920 |
| B2 | Edit | 37 | 1.0480 (1.0475–1.0490) | 14.3147 (14.3098–14.3175) | 5.4501 (5.4482–5.4501) | 59,068,170,752 |
| A2 | Code | 63 | 0.4863 (0.4863–0.4865) | 15.1581 (15.1562–15.1655) | 4.6426 (4.6404–4.6432) | 57,298,495,488 |
| A2 | Edit | 63 | 1.0256 (1.0255–1.0271) | 15.1661 (15.1601–15.1674) | 5.1811 (5.1793–5.1811) | 57,346,296,320 |

C beat both controls with disjoint ranges. Relative to B, time to
first token changed by −0.20% to +0.03%, elapsed fell 5.90–6.56%
and peak allocation was identical. Those pass the separate 5% time
limits and zero extra peak requirement. A future MTP attempt would
need a matched comparison with the then-current target graph.

## Build evidence

Both jobs used the revision above and runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Step 12703.1 wheel SHA-256
`3808a60089e92bbb3da2e7d548657e7afd1130cf70a68db13d6303898dd1e3e9`.
Job 12852 wheel SHA-256
`76d4fdaf7f8ab0e3ca791e13a2e9f70c0cd213f0ca453fc1041bb1c132a27591`.
