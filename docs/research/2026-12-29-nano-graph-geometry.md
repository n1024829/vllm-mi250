# Single-request Nano launch geometry, 29 December 2026

**Keep the control for general decode.** On MI210, the selected
wave counts improved decode from 11.08 to 11.72 tokens/s after a
3,968-token prompt in both orders. The four short comparisons were
within 0.14% of control. First-token latency rose 11.89% in one
English comparison. The [registered screen](https://github.com/n1024829/vllm-mi250/issues/152)
failed. Remove the experimental graph hook. The earlier eager-only
selector is unchanged.

## Comparison

Use [ac06099](https://github.com/n1024829/vllm-mi250/commit/ac06099697ac2b189a2ae3277dbeafb9564cb780)
for both arms. One TP1 request, scalar index, original ordered
prefill and 4K graph, 512 batched tokens, no fusion, speculation or
prefix reuse. A keeps the original one-wave launches with 16-wide
expert tiles. B keeps one wave on the recurrent step, uses eight
on attention scoring and four on mixing. Both expert kernels use
two waves, with W1 tile 32 and W2 tile 8. Only the graph body changes.

Verify the five short controls, then compare English, code, the
4,088 + 8 boundary, 3,968 + 128 and English again. The two short
histories matched the sealed controls for 64 decisions each with
EOS enabled. Only the long timing probe ignored EOS. Both arms
matched IDs, scores, stops, expert order, residual and recurrent
records, sparse selections and outputs exactly. Three warmups and
captures returned to the original width with identical English
results. Each arm recorded 320 replays in the audit. Each warmup
and capture checked 128 recurrent launches, eight scores and mixes
each and 28 calls per expert projection. Reinitializing the stock
graph in the same worker passed all short controls and all three
timed histories after removing the hooks.

Job 12698 ran on one MI210 in 39 min 11 s. Use new graphs within
one worker in A1 B1 B2 A2 order. Warm each case once then time
three scored requests with no new capture. Decode divides 63
or 127 intervals by elapsed seconds after first delivery. Values
are medians with minimum and maximum. Peak allocated bytes cover
all three inputs in each arm.

| Arm | Input | First token s | Decode tokens/s | Elapsed s | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | English | 0.7814 (0.7798–0.7820) | 13.1400 (13.1398–13.1418) | 5.5753 (5.5744–5.5765) | 58,039,036,928 |
| A1 | Code | 1.0092 (1.0087–1.0111) | 13.1244 (13.1234–13.1285) | 5.8094 (5.8074–5.8117) | 58,039,036,928 |
| A1 | Long | 73.7598 (73.7323–73.7670) | 11.0799 (11.0775–11.0820) | 85.2198 (85.1945–85.2317) | 58,039,036,928 |
| B1 | English | 0.8744 (0.8734–0.8785) | 13.1225 (13.1211–13.1240) | 5.6748 (5.6748–5.6794) | 58,039,036,928 |
| B1 | Code | 1.0087 (1.0076–1.0097) | 13.1231 (13.1173–13.1235) | 5.8093 (5.8083–5.8125) | 58,039,036,928 |
| B1 | Long | 73.8427 (73.8312–73.8539) | 11.7176 (11.7128–11.7194) | 84.6811 (84.6679–84.6967) | 58,039,036,928 |
| B2 | English | 0.8708 (0.8701–0.8727) | 13.1243 (13.1242–13.1305) | 5.6704 (5.6688–5.6730) | 58,039,036,928 |
| B2 | Code | 1.0071 (1.0060–1.0079) | 13.1220 (13.1217–13.1240) | 5.8082 (5.8072–5.8082) | 58,039,036,928 |
| B2 | Long | 73.7972 (73.7599–73.9275) | 11.7190 (11.7173–11.7196) | 84.6343 (84.5985–84.7640) | 58,039,036,928 |
| A2 | English | 0.8646 (0.8638–0.8653) | 13.1187 (13.1165–13.1214) | 5.6669 (5.6666–5.6669) | 58,039,036,928 |
| A2 | Code | 1.0004 (0.9996–1.0019) | 13.1171 (13.1151–13.1177) | 5.8041 (5.8025–5.8046) | 58,039,036,928 |
| A2 | Long | 73.7500 (73.7267–73.7838) | 11.0803 (11.0792–11.0810) | 85.2110 (85.1885–85.2467) | 58,039,036,928 |

Both short prompts needed at least 3% higher median decode and
disjoint ranges in each order. Long decode could regress at most 1%.
All cases required no more than 5% regression in first-token or
elapsed time, and no extra peak allocation. Neither short prompt
passed. Long decode improved 5.76% in each order, with unchanged
peak allocation. Overall elapsed fell only 0.63–0.68% because
prefill took about 74 seconds.

## Follow-up and limits

Preserve the long observation separately. Isolate score and mix
geometry on the wider attention graph, hold expert geometry fixed
and compare against the fastest eligible fused control. This run
varied more than one kernel. It cannot attribute the improvement
to a single change, predict performance with faster prefill or
establish a gain against a fused graph.

Runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256
`749bed3be8d48d7da22fbe0ff7d502ecd166563a0fffe01f3d14c807e68c814b`.
