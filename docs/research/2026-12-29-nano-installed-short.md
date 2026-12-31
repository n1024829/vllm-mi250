# Installed short Nano graph on MI210, 29 December 2026

**Keep the installed implementation opt-in.** It matched the
[diagnostic worker](https://github.com/n1024829/vllm-mi250/pull/267)
within 0.2% on steady decode across both prompts and both orders.
This measures the cost of moving the selected kernels into the plugin.
The comparison uses scored diagnostics. The unscored #104 benchmark
and any change of defaults are independent decisions.

## Configuration

The integration at e497d54 has the same runtime source as 61a5c8d
with the [#262 guard](https://github.com/n1024829/vllm-mi250/pull/262)
at b370111 applied to main 8ef0b57. Until the dependency lands,
that main revision alone rejects the required combination.

Use TP1 with two slots, a 4,096 context, 512 batched tokens and one
live request for timing. No prefix reuse or speculation. Under
`VLLM_CDNA2_NANO_`, set `4K`, `PREFILL_4K`, `GRAPH_4K`,
`CONV_SILU`, `GATED_RMS` and `FUSED_ROUTER` to 1, `INDEX` to
`scalar` and `VOCAB_HEAD` to `cached_fp32`. H adds
`VLLM_CDNA2_NANO_SHORT_GRAPH=1`. G leaves it unset and uses the
previous private implementation for the timing comparison.

H groups six ordered recurrent input projections and uses the ordered
softmax only on the width-128 graph. It can replay the captured body
for a single eligible prompt of 2–16 tokens with cleared state.
First use and ineligible requests retain the ordinary path. To roll
back, unset the selector and start a fresh process without the
diagnostic hooks. Keep the existing decoder and numerical checks.

## Installed pilot

Job 12866 ran two independent MI210 workers for correctness only.
Both passed 21 consecutive requests with identical tokens, scores,
top two and stops. Both used 66 head replays. H added 140 prompt
rows to the original 64 body replays. Tests included the width
transition from 128 to 2,048 and back, two live requests,
cancellation, refill and rollback. Five device tests passed.

The uninstrumented plugin reproduced both 64-output histories.
A separate graph reproduced the state and probability records with
two stale-slot patterns. Warmup and capture each recorded 32 grouped
calls and eight softmax calls. Both workers peaked at 60,629,615,616
allocated bytes. Their free snapshots differed by 86 MiB across
devices. Compare peak allocation within the later single-device test.

## Matched timing

Job 12869 ran fresh G1, H1, H2, G2 workers in 17 min 49 s on one
MI210. All four verified placement of 37 startup threads and the same
inference pair. Warm once per input and take three clean trials.
English uses six input tokens and code seven. Divide 63 by the
seconds between first and last output. Each worker verified 562
body and 510 head replays including initialization, with 52 prompt
rows across eight requests. H recorded one warmup and one capture.
There was no new capture during measured replay. The final G2
worker restored the control.

Require at least 20 tokens/s and at least 99% of matched control
decode for each H median, at most 5% first-token and 1% elapsed
regression and at most 4 MiB additional peak allocation. Values
are medians with minimum and maximum. Memory is the maximum
allocated and minimum free snapshot in bytes.

| Arm | Input | First token ms | Decode tokens/s | Elapsed s | Peak | Free |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| G1 | English | 249.3169 (249.3129–249.8496) | 22.4471 (22.4462–22.4522) | 3.0559 (3.0553–3.0566) | 60,523,028,480 | 4,777,312,256 |
| G1 | Code | 289.1488 (289.0707–289.2672) | 22.4388 (22.4375–22.4463) | 3.0969 (3.0958–3.0969) | 60,523,028,480 | 4,777,312,256 |
| H1 | English | 249.0031 (248.8371–249.1597) | 22.4489 (22.4466–22.4514) | 3.0552 (3.0551–3.0558) | 60,523,028,480 | 4,777,312,256 |
| H1 | Code | 289.1920 (288.7967–289.2342) | 22.4469 (22.4433–22.4478) | 3.0958 (3.0954–3.0963) | 60,523,028,480 | 4,777,312,256 |
| H2 | English | 248.5753 (248.4651–248.5993) | 22.4799 (22.4746–22.4799) | 3.0511 (3.0510–3.0517) | 60,523,028,480 | 4,777,312,256 |
| H2 | Code | 288.5596 (287.8143–288.6023) | 22.4729 (22.4719–22.4749) | 3.0917 (3.0912–3.0921) | 60,523,028,480 | 4,777,312,256 |
| G2 | English | 249.0994 (248.9106–249.3529) | 22.4356 (22.4308–22.4377) | 3.0571 (3.0569–3.0577) | 60,523,028,480 | 4,777,312,256 |
| G2 | Code | 289.1538 (289.1068–289.2598) | 22.4305 (22.4274–22.4353) | 3.0978 (3.0973–3.0982) | 60,523,028,480 | 4,777,312,256 |

H passed all four comparisons. Decode changed by +0.008% to +0.197%
and peak allocation was identical. These differences support parity.
The original reverse-order softmax failure on an earlier graph remains
a rejection. These short measurements cannot establish performance
on long prompts, four requests or native MTP.

## Build evidence

Both jobs used runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Pilot wheel SHA-256
`54d560b8df5779b91ddad9efc757a3392ef814fcd0963eb0463370692392b19d`.
Timing wheel SHA-256
`33a51cade7eaa4271f1ec7a352852e77c0dede359bebfa7d2c7d7ee1bb2c90ee`.
