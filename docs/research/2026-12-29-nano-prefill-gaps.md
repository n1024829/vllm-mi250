# Nano delivery gaps while four requests share one MI210

29 December 2026 · [Experiment #173](https://github.com/n1024829/vllm-mi250/issues/173)

## One long prompt and three short decodes

Reducing the scheduled token budget from 512 to 256 cut the longest
gap for a request already decoding from 8.752 to 4.559 seconds in
the mixed screen. Restoring 512 gave 8.207 seconds. The long
request got its first token slightly later under 256. These are
single instrumented observations. The change passed the screen for
a four-long-request comparison. Keep the 512-token default.

| Budget | Worst gap (s) | Long TTFT (s) | Burst (s) | Replays at 4 / 1 rows |
| --- | --- | --- | --- | --- |
| 512 | 8.752 | 65.881 | 88.813 | 55 / 70 |
| 256 | 4.559 | 66.076 | 87.261 | 47 / 78 |
| 512 restored | 8.207 | 62.792 | 85.549 | 55 / 70 |

| Budget | Peak allocated (B) | Peak reserved (B) | Committed blocks | Mapped cache (B) |
| --- | --- | --- | --- | --- |
| 512 | 58,041,497,600 | 59,024,343,040 | 663 | 4,930,404,352 |
| 256 | 57,646,273,536 | 58,342,768,640 | 794 | 5,903,482,880 |
| 512 restored | 58,041,497,600 | 59,024,343,040 | 663 | 4,930,404,352 |

The smaller budget reduced peak allocation by 395,224,064 bytes.
Mapped cache increased by 973,078,528 bytes at the same memory
fraction. Peak allocation alone does not establish a capacity gain.

### Reproduce the mixed screen

Job 12738 completed 0:0 in 17m34s with no other visible allocation on
the host. Use [73d7637](https://github.com/n1024829/vllm-mi250/commit/73d76374121261231e092bcbf7569d5b03010cf5),
the locked Nano checkpoint and tokenizer, runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel SHA-256
`6050b07dea502f2b4666eb0b58d9f80d9ab945a8cd6345158c60b61076c6f2fd`.
The measurement wrapper and raw receipts remain private.

Use one MI210, TP1, 4,096 context, four slots, scalar index, memory
fraction 0.94, target only, prefix reuse off. Enable C4 eager and graph
execution and the 4K graph. Keep the [#144 wide kernel
configuration](https://github.com/n1024829/vllm-mi250/pull/206)
in all three workers. Select `wide16_expert128` at both kernel
selection sites in the isolated worker. Leave recurrent and sparse
prefill disabled. Vary only `max_num_batched_tokens` and use a
fresh worker each time.

1. Check short states against single-request execution, separate
   active slots, cancel three requests, refill and verify all four.
   Save the empty padding slot fingerprints for all 72 pools.
2. Submit the short English, code and French fixtures followed by the
   3,968-token maths fixture from `isolation.capacity_prompts`.
   Use a private copy of `isolation.timed_overlap` with expected lengths
   64, 64, 64 and 128. Return the per-request delivery timestamps
   relative to submission from the existing clock samples.
   For each short request take successive differences through the
   step delivering the first maths token. Take the maximum across
   these three sets. Require it to fall below both 512 observations.
3. Check every scheduled allocation against rows at the worker.
   The short prompts used 20 rows together. The long request received
   492 then six lots of 509 then 422 rows at 512, and 236 then
   fourteen lots of 253 then 190 at 256. Each schedule covered 3,968
   prompt rows. Verify the actual wide projections and streamed
   expert calls, no spills, matched body and head replay counts and
   the transition from four to one active row.
4. Require the expected IDs, scores, stops and unchanged padding.
   Clear state, rerun the simultaneous short requests and verify the
   original inputs. Finally restore 512 and repeat the screen.

All three workers passed. The worst gap fell by 47.92% and 44.45%
against the original and restored controls. The 256 worker took
5.23% longer to deliver the first long-request token than the
restored control. Apply the separate per-user 5% bound to the
declared long-request trials. This mixed diagnostic gives no verdict
on that gate.
