# Nano single-request decode on MI210, 24 December 2026

M2.42 and M2.2, #55. One MI210, TP1, ordered 4K target, scalar index,
AVX2, one request at a time. Checkpoint revision
`734979ee6f2e51b194a223139ce58b00f7a6dde2` and sealed Nano 4K fixtures.
Runtime SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Both paired jobs used `f70a76d581da2330f1da53645f1d314db1f883e9`.

Job 12169 matched the 12167 target on 40 short and 320 extended greedy
decisions with depth-one MTP. Short traces matched committed state through
seven rejections. Ten of 17 nonterminal proposals were accepted. Exclude
terminal windows because the token cap censors the bonus token.

Each arm started a fresh engine. Job 12170 checked the two timed prompts at 64 tokens.
Job 12179 checked all five prompts at eight and 64 tokens
before timing. Require matching greedy tokens and finishes and maximum
chosen-token error at most 0.10 nat. Time three unscored 64-token requests
per prompt with a cache reset before each. Report median (min–max).
Prompt tokens/s divides input length by first-token latency, including host
overhead. Peak is PyTorch allocated memory in GiB. These short prompts do
not establish long-context prefill throughput, serving capacity or TP2 speed.

## Job 12170 in launch order

Wheel SHA-256 `e4cf757c3ca68005ceec250b82822e798fb9f50614bb7df52fd956b37dd048d8`.

| Arm | Prompt | Decode tokens/s | TTFT s | Prompt tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| target-1 | english | 5.660 (5.652–5.663) | 0.954 (0.951–0.965) | 6.286 (6.219–6.307) | 54.161 |
| target-1 | code | 5.660 (5.639–5.666) | 1.075 (1.073–1.075) | 6.514 (6.514–6.525) | 54.161 |
| mtp-1 | english | 5.102 (5.092–5.109) | 1.099 (1.098–1.104) | 5.460 (5.434–5.467) | 55.842 |
| mtp-1 | code | 5.236 (5.235–5.249) | 1.222 (1.216–1.226) | 5.727 (5.712–5.758) | 55.842 |
| mtp-2 | code | 5.249 (5.249–5.857) | 1.221 (1.088–1.223) | 5.732 (5.723–6.437) | 55.842 |
| mtp-2 | english | 5.116 (5.105–5.489) | 1.095 (0.982–1.105) | 5.478 (5.432–6.107) | 55.842 |
| target-2 | code | 5.778 (5.773–5.778) | 1.054 (1.053–1.054) | 6.639 (6.639–6.647) | 54.161 |
| target-2 | english | 5.778 (5.768–5.782) | 0.937 (0.936–0.938) | 6.406 (6.394–6.409) | 54.161 |

## Job 12179 in launch order

Wheel SHA-256 `e2876932a471955531f8254ad80a81d84736fe11fc2dd67762ecdc99bdd449ba`.

| Arm | Prompt | Decode tokens/s | TTFT s | Prompt tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| graph-1 | english | 13.213 (13.211–13.216) | 0.682 (0.682–0.682) | 8.801 (8.797–8.802) | 54.239 |
| graph-1 | code | 13.211 (13.208–13.214) | 0.783 (0.782–0.784) | 8.941 (8.929–8.948) | 54.239 |
| eager-1 | english | 5.162 (5.160–5.165) | 1.047 (1.047–1.051) | 5.729 (5.710–5.729) | 54.161 |
| eager-1 | code | 5.164 (5.156–5.174) | 1.178 (1.177–1.180) | 5.941 (5.934–5.948) | 54.161 |
| eager-2 | code | 5.822 (5.793–5.822) | 1.049 (1.048–1.051) | 6.670 (6.663–6.677) | 54.161 |
| eager-2 | english | 5.784 (5.774–5.826) | 0.935 (0.931–0.941) | 6.415 (6.376–6.442) | 54.161 |
| graph-2 | code | 13.193 (13.192–13.196) | 0.791 (0.786–0.792) | 8.844 (8.836–8.901) | 54.239 |
| graph-2 | english | 13.195 (13.194–13.197) | 0.689 (0.688–0.690) | 8.710 (8.698–8.718) | 54.239 |

Depth-one eager MTP lost throughput in both orders and added 1.68 GiB.
Keep it experimental. Graph replay delivered 2.27–2.56× the paired eager
decode rate. Graph-only trials required 63 replayed decode calls
per request. Restore the ordered eager control by disabling speculation and
unsetting `VLLM_CDNA2_NANO_GRAPH_4K`.
