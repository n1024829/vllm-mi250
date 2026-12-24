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

## Job 12185 in launch order

Wheel SHA-256 `d4dd5ec071b6685a3c10dd5624a05d59cad57f82de8f598f6114d7b91b14e7be`.

| Arm | Prompt | Decode tokens/s | TTFT s | Prompt tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| graph-1 | english | 13.178 (13.177–13.180) | 0.781 (0.781–0.784) | 7.678 (7.656–7.682) | 54.239 |
| graph-1 | code | 13.177 (13.175–13.179) | 0.904 (0.902–0.906) | 7.742 (7.722–7.759) | 54.239 |
| mtp-1 | english | 11.703 (11.698–11.705) | 0.714 (0.714–0.714) | 8.405 (8.398–8.406) | 55.922 |
| mtp-1 | code | 12.300 (12.299–12.302) | 0.818 (0.817–0.819) | 8.559 (8.548–8.566) | 55.922 |
| mtp-2 | code | 12.262 (12.261–12.263) | 0.921 (0.920–0.928) | 7.602 (7.546–7.611) | 55.922 |
| mtp-2 | english | 11.669 (11.667–11.670) | 0.805 (0.804–0.806) | 7.449 (7.440–7.461) | 55.922 |
| graph-2 | code | 13.203 (13.199–13.203) | 0.901 (0.901–0.902) | 7.772 (7.761–7.773) | 54.239 |
| graph-2 | english | 13.205 (13.203–13.206) | 0.781 (0.781–0.782) | 7.682 (7.677–7.687) | 54.239 |

Job 12185 completed in 23m08s on one MI210 at
`83a0e62336eadcef2bc372e4da4ec855620695ee`. Same runtime and checkpoint as
above. Both depth-one arms used two-row verification graphs with an eager
draft. All four arms passed short and extended parity before timing.
Both MTP arms matched the serial control's committed convolution, recurrent
memory, KV, keys and scales after replay on all five short prompts. The
audit ran separately from timing and handled terminal lookahead.

English and code took 39 and 38 verification replays respectively, down
from 63 single-token replays. The cost of the wider verification and draft
outweighed the saved calls. Median decode fell 6.7–11.6% and peak allocation
rose 1.68 GiB. First-token latency changed direction between orders.
Disable speculation, unset `VLLM_CDNA2_NANO_MTP_GRAPH` and set
`VLLM_CDNA2_NANO_GRAPH_4K=1` for the faster target-only control.

## Job 12192 in launch order

Wheel SHA-256 `bbfb2391b4251fb9855ca29305533080328aa65a2ec3f5f79f87188d5835e1e1`.

| Arm | Prompt | Decode tokens/s | TTFT s | Prompt tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| batch-1 | english | 13.263 (13.262–13.267) | 0.717 (0.715–0.718) | 8.367 (8.354–8.390) | 55.922 |
| batch-1 | code | 13.935 (13.935–13.936) | 0.821 (0.819–0.821) | 8.522 (8.522–8.544) | 55.922 |
| mtp-1 | english | 11.674 (11.673–11.677) | 0.806 (0.802–0.812) | 7.443 (7.391–7.485) | 55.922 |
| mtp-1 | code | 12.267 (12.265–12.268) | 0.930 (0.922–0.933) | 7.530 (7.504–7.589) | 55.922 |
| mtp-2 | code | 12.291 (12.289–12.296) | 0.917 (0.916–0.922) | 7.636 (7.589–7.641) | 55.922 |
| mtp-2 | english | 11.698 (11.696–11.702) | 0.798 (0.798–0.802) | 7.514 (7.481–7.515) | 55.922 |
| batch-2 | code | 13.865 (13.862–13.867) | 0.910 (0.909–0.912) | 7.695 (7.671–7.702) | 55.922 |
| batch-2 | english | 13.203 (13.201–13.205) | 0.798 (0.794–0.802) | 7.521 (7.484–7.553) | 55.922 |

Job 12192 completed in 25m26s on one MI210 at
`83a0e62336eadcef2bc372e4da4ec855620695ee`. Same runtime and checkpoint.
Both variants used depth-one graph verification. The batched variant
enabled `VLLM_CDNA2_NANO_MTP_BATCH_GDP=1` for all 32 recurrent blocks
during capture. Both variants passed the five-prompt post-replay state
audit and short and extended parity in both orders.

Batching raised median decode throughput by 12.8–13.6% relative to serial
graph MTP, at the same peak allocation. First-token latency was sensitive
to order. This comparison does not measure a gain over graph-only decode.
Unset the batch flag to restore serial projections.

## Job 12195 in launch order

Wheel SHA-256 `a077247dc1aef2c4ee3810f44b71fbf60c40322f2f7fa4cb236c206ea04ed150`.

| Arm | Prompt | Decode tokens/s | TTFT s | Prompt tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| graph-1 | english | 13.188 (13.187–13.189) | 0.781 (0.780–0.782) | 7.680 (7.672–7.691) | 54.239 |
| graph-1 | code | 13.189 (13.186–13.189) | 0.903 (0.900–0.906) | 7.754 (7.729–7.778) | 54.239 |
| batch-1 | english | 13.183 (13.177–13.183) | 0.809 (0.805–0.812) | 7.419 (7.392–7.451) | 55.922 |
| batch-1 | code | 13.843 (13.842–13.844) | 0.928 (0.925–0.934) | 7.541 (7.497–7.566) | 55.922 |
| batch-2 | code | 13.881 (13.880–13.881) | 0.923 (0.922–0.927) | 7.583 (7.552–7.592) | 55.922 |
| batch-2 | english | 13.212 (13.208–13.214) | 0.803 (0.803–0.810) | 7.468 (7.403–7.473) | 55.922 |
| graph-2 | code | 13.275 (13.274–13.276) | 0.993 (0.993–0.995) | 7.047 (7.037–7.049) | 54.239 |
| graph-2 | english | 13.273 (13.273–13.277) | 0.860 (0.860–0.861) | 6.973 (6.970–6.977) | 54.239 |

Job 12195 completed in 22m48s on the same single-MI210 configuration at
`83a0e62336eadcef2bc372e4da4ec855620695ee`. Direct graph-only comparison
with depth-one MTP and batched recurrent verification. All arms passed
short and extended parity. Both batched captures exercised 32 recurrent
blocks and passed the committed-state audit for all five short prompts.

On code, median decode improved 4.96% and 4.57% in the two orders. On
English it fell 0.04% and 0.46%. Peak allocation increased by 1.68 GiB,
and the TTFT comparison reversed with order. Keep speculation opt-in.
This is evidence for one code prompt, not a general code workload.
For the graph-only control disable speculation, unset both MTP flags
and enable `VLLM_CDNA2_NANO_GRAPH_4K`. No TP2 speedup is implied.
