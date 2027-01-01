# Where Nano spends time after fused convolution

31 December 2026 UTC · [#406](https://github.com/n1024829/vllm-mi250/issues/406) · MI210 job 13216

Experts remain the largest cost. Convolution now takes under 0.1 s per request. Even eliminating the entire streamed expert tail and GDP key projection together would leave over two seconds to find on each input to reach 500 prompt tokens/s.

## Diagnostic replay

Rechecked the [13149 B evidence](https://github.com/n1024829/vllm-mi250/blob/391d562/docs/research/2026-12-31-nano-combined-prefill-conv.md) for output, state, dispatch and rollback. Rebuilt the same source with the same image. The wheel digest differs from the original, so this is a source replay. The original state and rollback checks belong to 13149. No new qualification or change to the reference.

- Revision `e47ab351b38c2caae1cb6ae089904aa1c4994687`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `7388cca968e6e0fdf205353ec5d64b0ec8e425ab5e0268d015904e09c3a39979`

Use TP1, one request, 4,096 context, 512 rows per chunk, grouped repaired experts, packed softmax and ordered fused convolution. Disable speculation and prefix reuse. Fresh workers B1 and B2 start with 4,088 and 3,968 respectively. After warm-up per fixture, alternate three clean requests with two traces between them. Both orders matched the original token decisions and length stops, graph identity and replay counts (7 or 127 warm replays).

Use the [previous event boundaries](2026-12-31-nano-grouped-profile.md) on prefill only. Each trace covers seven full chunks and one 504 or 384 row tail, 256 fused convolution calls, 640 signed panels and 56 streamed tail projections. Charge each interval once to the innermost region. Sums agree with outer events within the larger of 1 ms and 0.2% per chunk. The observer rejected 128 malformed traces.

## Clean samples and observer cost

Medians (minimum–maximum). Times in seconds, rates in tokens/s, allocator peaks in GiB. Overhead compares the two traced TTFTs with the three clean TTFTs in that worker.

| Input + output | Order | Clean TTFT | Prompt rate | Decode rate | Elapsed | Allocated | Reserved | Traced TTFT | Overhead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3968 + 128 | B1 | 12.237 (12.237–12.244) | 324.254 (324.082–324.271) | 16.190 (16.189–16.191) | 20.082 (20.080–20.088) | 53.592 (53.592–53.592) | 53.984 (53.984–53.984) | 12.374 (12.373–12.374) | +1.12% |
| 3968 + 128 | B2 | 12.225 (12.225–12.227) | 324.581 (324.538–324.593) | 16.187 (16.186–16.189) | 20.071 (20.070–20.072) | 53.592 (53.592–53.592) | 53.832 (53.832–53.832) | 12.357 (12.356–12.359) | +1.08% |
| 4088 + 8 | B1 | 12.401 (12.396–12.404) | 329.642 (329.573–329.786) | 16.233 (16.231–16.239) | 12.833 (12.827–12.835) | 53.592 (53.592–53.592) | 53.832 (53.832–53.832) | 12.542 (12.541–12.543) | +1.14% |
| 4088 + 8 | B2 | 12.399 (12.392–12.402) | 329.691 (329.615–329.882) | 16.200 (16.198–16.210) | 12.832 (12.824–12.834) | 53.592 (53.592–53.592) | 53.984 (53.984–53.984) | 12.533 (12.531–12.535) | +1.08% |

## Ranked prefill intervals

Seconds across four traces per input. Sum chunks before taking medians. Stream time includes launch gaps. Rest covers unnamed target intervals. Outside target is traced TTFT less all target intervals. No overhead correction.

### 3968 inputs

Clean median 12.232 s, target 7.936 s, gap 4.296 s. GDP keys alone account for 1.067 (1.066–1.067) s within GDP linear.

| Region | Seven full | Tail | Total |
| --- | --- | --- | --- |
| experts | 3.192 (3.191–3.193) | 0.650 (0.650–0.650) | 3.842 (3.841–3.843) |
| GDP linear | 2.440 (2.437–2.441) | 0.262 (0.262–0.262) | 2.702 (2.699–2.704) |
| attention | 1.805 (1.804–1.805) | 0.259 (0.259–0.259) | 2.064 (2.064–2.064) |
| other linear | 1.838 (1.838–1.839) | 0.209 (0.208–0.209) | 2.047 (2.046–2.047) |
| recurrence | 0.786 (0.785–0.786) | 0.085 (0.085–0.085) | 0.870 (0.870–0.870) |
| rest | 0.235 (0.230–0.240) | 0.032 (0.031–0.033) | 0.267 (0.261–0.273) |
| residual | 0.204 (0.204–0.205) | 0.023 (0.023–0.023) | 0.227 (0.227–0.228) |
| router | 0.177 (0.177–0.177) | 0.019 (0.019–0.019) | 0.196 (0.196–0.196) |
| convolution | 0.064 (0.064–0.064) | 0.007 (0.007–0.007) | 0.071 (0.070–0.071) |
| Outside target | — | — | 0.080 (0.079–0.080) |

### 4088 inputs

Clean median 12.400 s, target 8.176 s, gap 4.224 s. GDP keys alone account for 1.101 (1.100–1.103) s within GDP linear.

| Region | Seven full | Tail | Total |
| --- | --- | --- | --- |
| experts | 2.901 (2.900–2.902) | 0.850 (0.850–0.851) | 3.752 (3.751–3.753) |
| GDP linear | 2.440 (2.438–2.441) | 0.348 (0.348–0.349) | 2.788 (2.786–2.790) |
| attention | 1.803 (1.801–1.805) | 0.341 (0.341–0.342) | 2.145 (2.143–2.146) |
| other linear | 1.838 (1.837–1.838) | 0.262 (0.262–0.262) | 2.100 (2.099–2.100) |
| recurrence | 0.785 (0.785–0.786) | 0.111 (0.110–0.111) | 0.896 (0.896–0.897) |
| rest | 0.236 (0.230–0.244) | 0.035 (0.034–0.035) | 0.271 (0.264–0.279) |
| residual | 0.204 (0.204–0.204) | 0.029 (0.029–0.029) | 0.233 (0.233–0.233) |
| router | 0.177 (0.176–0.177) | 0.025 (0.025–0.025) | 0.201 (0.201–0.201) |
| convolution | 0.064 (0.063–0.064) | 0.009 (0.009–0.009) | 0.073 (0.072–0.073) |
| Outside target | — | — | 0.080 (0.079–0.080) |

Keep [tail repair](https://github.com/n1024829/vllm-mi250/issues/402) and [key projection](https://github.com/n1024829/vllm-mi250/issues/403) separate. Prior exact failures still stand. Any broader linear or expert reduction change needs its own numerical checks before a speed claim.
