# Nano delivery gaps while four requests share one MI210

29 December 2026 · [Experiment #173](https://github.com/n1024829/vllm-mi250/issues/173)

## Decision for four long requests

Keep the 512-token budget. Halving it cut the median worst gap from
8.19–8.35 seconds to 4.95–5.19 seconds. Three of four comparisons
missed the predeclared limits on completion time, first-token delay
and aggregate output rate. Only reverse arrival with B launched
first passed. Peak allocation fell by 372.14 MiB in every pair.

The benefit depended on arrival position. The first user received
14–15 tokens in the first minute of their response at 256, up from
eight. The third received only 14, down from 36–40. More frequent
deliveries helped the earliest user while the longer prefill delayed
the point when all four could decode together. A smaller worst gap
alone would have missed that trade.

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

## Four simultaneous 3,968 + 128 requests

MI210 job 12775 completed with exit 0 in 2 h 53 min 55 s. Slurm
showed no overlapping allocation. The worker used the same 73d7637
source and image as the mixed screen and wheel SHA-256
`c9499a3f2ab1a36c798c56ebf1e5cf653d629e25eeb502ea0b315eb412b4603f`.
The four audits in each arrival order and all 24 clean trials
passed the execution and output checks. The final worker restored
512 in both orders. The private timing wrapper leaves no deployed
change. The case names in the tables identify the original prompts
regardless of arrival order.

### Reproduce the four-long-request comparison

Use the same image, source, locked inputs, TP1 configuration and
ordered kernels as in 12738. Vary only the scheduled token budget.
The experiment uses the private wide selector from #144. The later
installed plugin in #270 needs a separate check.

1. Start four independent workers in sequence. A runs with 512
   tokens and B with 256. Launch A, B, B, A. The suffixes `a` and
   `b` identify the first and second pair. The final A restores
   the original budget. For every worker run forward (F, English,
   code, French, maths) then reverse (R, maths, French, code,
   English) arrival order.
2. Repeat serial and four-way state comparisons, cancel and refill
   three requests and check the short controls. Use the four
   distinct prompts from `isolation.capacity_prompts()`, each
   with 3,968 prompt tokens. Submit all four before stepping the
   engine. Generate exactly 128 greedy tokens per request with EOS
   ignored and two log probabilities requested. Require the exact
   input, output IDs, length stop and every chosen-token natural
   log probability within 0.10 of its isolated control.
3. For each arrival order invalidate prior graphs, reset state and
   run one instrumented warm-up. Check step by step which request
   rows entered each batch. Verify tiled projection and streamed
   expert counts, zero reported spills, both graph widths and
   matching body and head replay counts. Check the padding digest
   over 72 cache tensors. The expected four-row and one-row replay
   counts are 102 and 7 for 512, and 79 and 15 for 256.
4. Remove the audit hooks. Repeat the same reset and delivery
   protocol for three timed bursts. Use host timestamps immediately
   after each engine step that returns tokens. Include queueing from
   before submission. Each user contributes 127 inter-token gaps.
   An interval starting before the last first token belongs to the
   overlap phase. The rest form the tail. Per-user decode rate is
   127 divided by the time between first and last delivery.
   Aggregate rate is 512 output tokens divided by elapsed time from
   before submission to final delivery. These rates include
   competing prompt work and cannot qualify single-request decode.
5. Compare B with A separately in both launch and arrival orders.
   Require at least 25% lower median worst gap, at most 5% longer
   median first-token or completion time for **each** user, at most
   5% lower median aggregate rate and at most 256 MiB higher maximum
   allocated memory. The worst gap in a burst is the longest
   interval across all four users. All four comparisons must pass.

### Paired results

Three of four pairs failed.

| Arrival | Launch | Worst gap | Output rate | Largest TTFT change | Largest finish change | Peak Δ MiB | Rejected checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward | AB | -39.50% | -5.66% | +6.26% | +6.00% | -372.14 | output_tps, maths-ttft, french-finish, maths-finish |
| forward | BA | -38.05% | -5.13% | +5.64% | +5.41% | -372.14 | output_tps, maths-ttft, french-finish, maths-finish |
| reverse | AB | -36.67% | -7.22% | +8.34% | +7.78% | -372.14 | output_tps, english-ttft, english-finish, code-finish, french-finish, maths-finish |
| reverse | BA | -40.57% | -2.58% | +3.08% | +2.65% | -372.14 | pass |

Three trials per arm. Times in seconds, rates in output tokens/s. Parentheses give the minimum and maximum. Memory columns report maxima.

| Run | Last TTFT | Worst gap | Elapsed | Output rate | Peak MiB | Reserved MiB | Mapped MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | 249.351 (248.632–249.598) | 8.190 (8.161–8.192) | 284.952 (284.215–285.433) | 1.797 (1.794–1.801) | 55356.56 | 55934.00 | 4702.00 |
| F 256a | 264.954 (261.294–266.582) | 4.955 (4.931–5.131) | 302.056 (296.975–302.326) | 1.695 (1.694–1.724) | 54984.41 | 55476.00 | 5630.00 |
| F 256b | 267.958 (267.556–268.156) | 5.158 (5.127–5.159) | 305.184 (304.817–305.391) | 1.678 (1.677–1.680) | 54984.41 | 55476.00 | 5630.00 |
| F 512b | 253.642 (253.152–253.644) | 8.326 (8.304–8.328) | 289.528 (289.023–289.540) | 1.768 (1.768–1.771) | 55356.56 | 55934.00 | 4702.00 |
| R 512a | 249.419 (249.388–249.559) | 8.196 (8.186–8.197) | 285.216 (285.059–285.396) | 1.795 (1.794–1.796) | 55276.56 | 55774.00 | 4702.00 |
| R 256a | 270.228 (266.232–270.633) | 5.190 (4.911–5.194) | 307.409 (303.348–307.859) | 1.666 (1.663–1.688) | 54904.41 | 55316.00 | 5630.00 |
| R 256b | 261.911 (261.736–263.600) | 4.961 (4.959–4.963) | 297.739 (297.555–299.429) | 1.720 (1.710–1.721) | 54904.41 | 55316.00 | 5630.00 |
| R 512b | 254.090 (254.009–254.276) | 8.347 (8.341–8.352) | 290.054 (289.966–290.250) | 1.765 (1.764–1.766) | 55276.56 | 55774.00 | 4702.00 |

Each gap column gives the median of the three per-burst statistics. The p99 uses the nearest rank.

| Run | User | TTFT | Finish | Decode | Median gap | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 69.102 (68.895–69.161) | 278.642 (277.914–279.105) | 0.606 (0.605–0.608) | 0.275 | 8.182 | 8.190 |
| F 512a | code | 133.722 (133.278–133.839) | 281.823 (281.091–282.297) | 0.858 (0.855–0.859) | 0.275 | 8.182 | 8.190 |
| F 512a | french | 198.675 (198.096–198.911) | 284.110 (283.374–284.590) | 1.487 (1.482–1.489) | 0.275 | 8.182 | 8.190 |
| F 512a | maths | 249.351 (248.632–249.598) | 284.952 (284.215–285.433) | 3.567 (3.544–3.569) | 0.275 | 0.550 | 1.088 |
| F 256a | english | 67.428 (67.230–69.287) | 288.139 (284.425–289.707) | 0.576 (0.575–0.585) | 0.277 | 4.374 | 4.955 |
| F 256a | code | 135.131 (134.857–138.807) | 295.498 (290.995–296.316) | 0.806 (0.792–0.813) | 0.277 | 4.365 | 4.374 |
| F 256a | french | 200.149 (198.590–203.742) | 300.485 (295.413–300.761) | 1.309 (1.266–1.312) | 0.277 | 4.326 | 4.328 |
| F 256a | maths | 264.954 (261.294–266.582) | 302.056 (296.975–302.326) | 3.553 (3.423–3.559) | 0.277 | 0.561 | 1.085 |
| F 256b | english | 68.950 (68.783–68.977) | 291.184 (290.787–291.420) | 0.572 (0.570–0.572) | 0.277 | 4.444 | 5.158 |
| F 256b | code | 138.044 (137.997–138.191) | 298.594 (298.229–298.825) | 0.792 (0.790–0.793) | 0.277 | 4.441 | 4.444 |
| F 256b | french | 203.467 (203.227–203.474) | 303.605 (303.239–303.814) | 1.268 (1.266–1.270) | 0.277 | 4.441 | 4.444 |
| F 256b | maths | 267.958 (267.556–268.156) | 305.184 (304.817–305.391) | 3.411 (3.408–3.412) | 0.277 | 0.625 | 1.114 |
| F 512b | english | 70.279 (70.180–70.283) | 283.114 (282.640–283.142) | 0.597 (0.597–0.598) | 0.277 | 8.321 | 8.326 |
| F 512b | code | 135.986 (135.761–135.988) | 286.359 (285.869–286.377) | 0.845 (0.844–0.846) | 0.277 | 8.321 | 8.326 |
| F 512b | french | 202.102 (201.730–202.107) | 288.685 (288.177–288.696) | 1.467 (1.467–1.469) | 0.277 | 8.321 | 8.326 |
| F 512b | maths | 253.642 (253.152–253.644) | 289.528 (289.023–289.540) | 3.539 (3.538–3.540) | 0.277 | 0.559 | 1.088 |
| R 512a | maths | 69.111 (69.097–69.119) | 278.895 (278.731–279.068) | 0.605 (0.605–0.606) | 0.277 | 8.190 | 8.196 |
| R 512a | french | 133.725 (133.702–133.788) | 282.091 (281.931–282.267) | 0.856 (0.855–0.857) | 0.277 | 8.190 | 8.196 |
| R 512a | code | 198.720 (198.688–198.834) | 284.376 (284.219–284.552) | 1.482 (1.482–1.485) | 0.277 | 8.190 | 8.196 |
| R 512a | english | 249.419 (249.388–249.559) | 285.216 (285.059–285.396) | 3.545 (3.544–3.563) | 0.277 | 0.554 | 1.093 |
| R 256a | maths | 69.643 (69.557–69.702) | 293.451 (289.426–293.850) | 0.567 (0.566–0.578) | 0.277 | 4.480 | 5.190 |
| R 256a | french | 139.400 (138.113–139.559) | 300.873 (296.809–301.286) | 0.787 (0.785–0.800) | 0.277 | 4.479 | 4.480 |
| R 256a | code | 205.200 (202.216–205.498) | 305.838 (301.777–306.285) | 1.262 (1.260–1.276) | 0.277 | 4.479 | 4.480 |
| R 256a | english | 270.228 (266.232–270.633) | 307.409 (303.348–307.859) | 3.416 (3.412–3.422) | 0.277 | 0.626 | 1.101 |
| R 256b | maths | 67.351 (67.189–68.994) | 285.079 (284.887–286.766) | 0.583 (0.583–0.583) | 0.277 | 4.333 | 4.961 |
| R 256b | french | 135.177 (134.968–136.923) | 291.712 (291.526–293.401) | 0.811 (0.811–0.812) | 0.277 | 4.331 | 4.333 |
| R 256b | code | 199.081 (198.791–200.807) | 296.169 (295.986–297.857) | 1.308 (1.307–1.309) | 0.277 | 4.331 | 4.333 |
| R 256b | english | 261.911 (261.736–263.600) | 297.739 (297.555–299.429) | 3.545 (3.545–3.546) | 0.277 | 0.564 | 1.106 |
| R 512b | maths | 70.463 (70.421–70.504) | 283.621 (283.552–283.808) | 0.596 (0.595–0.596) | 0.277 | 8.343 | 8.347 |
| R 512b | french | 136.244 (136.214–136.364) | 286.883 (286.805–287.075) | 0.843 (0.843–0.844) | 0.277 | 8.343 | 8.347 |
| R 512b | code | 202.427 (202.407–202.586) | 289.211 (289.123–289.407) | 1.463 (1.463–1.465) | 0.277 | 8.343 | 8.347 |
| R 512b | english | 254.090 (254.009–254.276) | 290.054 (289.966–290.250) | 3.531 (3.530–3.532) | 0.277 | 0.563 | 1.095 |

Intervals starting before the last first token count as overlap, including an interval ending at that token. Empty sets have no gap statistics.

| Run | User | Overlap n | Median | p99 | Maximum | Tail n | Median | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 24 | 8.103 | 8.190 | 8.190 | 103 | 0.275 | 0.550 | 1.088 |
| F 512a | code | 16 | 8.130 | 8.190 | 8.190 | 111 | 0.275 | 0.550 | 1.088 |
| F 512a | french | 8 | 8.172 | 8.190 | 8.190 | 119 | 0.275 | 0.550 | 1.088 |
| F 512a | maths | 0 | — | — | — | 127 | 0.275 | 0.550 | 1.088 |
| F 256a | english | 47 | 4.317 | 4.955 | 4.955 | 80 | 0.277 | 1.085 | 1.085 |
| F 256a | code | 31 | 4.325 | 4.374 | 4.374 | 96 | 0.277 | 1.085 | 1.085 |
| F 256a | french | 16 | 4.320 | 4.328 | 4.328 | 111 | 0.277 | 0.561 | 1.085 |
| F 256a | maths | 0 | — | — | — | 127 | 0.277 | 0.561 | 1.085 |
| F 256b | english | 47 | 4.344 | 5.158 | 5.158 | 80 | 0.277 | 1.114 | 1.114 |
| F 256b | code | 31 | 4.412 | 4.444 | 4.444 | 96 | 0.277 | 1.114 | 1.114 |
| F 256b | french | 16 | 4.429 | 4.444 | 4.444 | 111 | 0.277 | 0.625 | 1.114 |
| F 256b | maths | 0 | — | — | — | 127 | 0.277 | 0.625 | 1.114 |
| F 512b | english | 24 | 8.249 | 8.326 | 8.326 | 103 | 0.277 | 0.559 | 1.088 |
| F 512b | code | 16 | 8.278 | 8.326 | 8.326 | 111 | 0.277 | 0.559 | 1.088 |
| F 512b | french | 8 | 8.311 | 8.326 | 8.326 | 119 | 0.277 | 0.559 | 1.088 |
| F 512b | maths | 0 | — | — | — | 127 | 0.277 | 0.559 | 1.088 |
| R 512a | maths | 24 | 8.110 | 8.196 | 8.196 | 103 | 0.277 | 0.554 | 1.093 |
| R 512a | french | 16 | 8.135 | 8.196 | 8.196 | 111 | 0.277 | 0.554 | 1.093 |
| R 512a | code | 8 | 8.180 | 8.196 | 8.196 | 119 | 0.277 | 0.554 | 1.093 |
| R 512a | english | 0 | — | — | — | 127 | 0.277 | 0.554 | 1.093 |
| R 256a | maths | 47 | 4.379 | 5.190 | 5.190 | 80 | 0.277 | 1.101 | 1.101 |
| R 256a | french | 31 | 4.448 | 4.480 | 4.480 | 96 | 0.277 | 1.101 | 1.101 |
| R 256a | code | 16 | 4.467 | 4.480 | 4.480 | 111 | 0.277 | 0.626 | 1.101 |
| R 256a | english | 0 | — | — | — | 127 | 0.277 | 0.626 | 1.101 |
| R 256b | maths | 47 | 4.253 | 4.961 | 4.961 | 80 | 0.277 | 1.106 | 1.106 |
| R 256b | french | 31 | 4.299 | 4.333 | 4.333 | 96 | 0.277 | 1.106 | 1.106 |
| R 256b | code | 16 | 4.320 | 4.333 | 4.333 | 111 | 0.277 | 0.564 | 1.106 |
| R 256b | english | 0 | — | — | — | 127 | 0.277 | 0.564 | 1.106 |
| R 512b | maths | 24 | 8.258 | 8.347 | 8.347 | 103 | 0.277 | 0.563 | 1.095 |
| R 512b | french | 16 | 8.292 | 8.347 | 8.347 | 111 | 0.277 | 0.563 | 1.095 |
| R 512b | code | 8 | 8.336 | 8.347 | 8.347 | 119 | 0.277 | 0.563 | 1.095 |
| R 512b | english | 0 | — | — | — | 127 | 0.277 | 0.563 | 1.095 |

### Tokens visible during the first minute of each response

This additional diagnostic counts the first token and all tokens delivered within the next 60 seconds. It starts at each user’s first token, excludes that user’s initial wait and does not change the decision. Columns refer to arrival position. Values are medians with minimum and maximum across three trials.

| Run | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| F 512a | 8 (8–8) | 8 (8–8) | 40 (40–40) | 128 (128–128) |
| F 256a | 15 (14–15) | 14 (14–15) | 14 (14–14) | 128 (128–128) |
| F 256b | 15 (15–15) | 14 (14–14) | 14 (14–14) | 128 (128–128) |
| F 512b | 8 (8–8) | 8 (8–8) | 37 (37–37) | 128 (128–128) |
| R 512a | 8 (8–8) | 8 (8–8) | 40 (39–40) | 128 (128–128) |
| R 256a | 14 (14–15) | 14 (14–15) | 14 (14–14) | 128 (128–128) |
| R 256b | 15 (15–15) | 15 (15–15) | 14 (14–14) | 128 (128–128) |
| R 512b | 8 (8–8) | 8 (8–8) | 36 (36–36) | 128 (128–128) |
