# Ordered TP2 requalification · 26 December 2026

Job 12340 completed 0:0 in 36m15s on two colocated MI210s at
`4567891fc2907766ce19bd8b2a851185e4725f27`. Image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `3a4f66b1f25f38ed66ae953af5608188e1bda78f5d2fe30f13bc26c307fd347b`.
Job 12339 passed 1,041 CPU, 599 draft and 380 runtime tests.

Repeated the [held-out comparison](2026-12-25-nano-tp2.md) with ordered
row-W2 eager execution. Both target traces matched the original digest.
All four launches passed short parity twice (maximum 0.057492 nat),
checked held-out output and released both GPUs. Each batched native MTP
launch accepted 20/34 eligible short proposals and recorded 50 short and
556 benchmark verification windows per rank. Peak allocation per rank
was 54.006 GiB target and 53.954 GiB with MTP.

Median (minimum–maximum) for 64 output tokens after warmup. CE runs code
then edit; EC reverses them. Inputs contain 26 and 63 tokens respectively.

| Arm | Order | Case | Decode (tokens/s) | TTFT (s) | Elapsed (s) |
| --- | --- | --- | ---: | ---: | ---: |
| target1 | CE | code | 5.072 (5.072–5.073) | 0.498 (0.496–0.499) | 12.919 (12.915–12.919) |
| target1 | CE | edit | 5.055 (5.053–5.057) | 1.021 (1.020–1.022) | 13.482 (13.481–13.489) |
| target1 | EC | edit | 5.047 (5.041–5.048) | 1.022 (1.021–1.023) | 13.507 (13.502–13.518) |
| target1 | EC | code | 5.066 (5.058–5.077) | 0.501 (0.497–0.503) | 12.932 (12.913–12.958) |
| mtp_batch1 | CE | code | 5.585 (5.575–5.589) | 0.826 (0.826–0.828) | 12.109 (12.099–12.126) |
| mtp_batch1 | CE | edit | 5.575 (5.573–5.575) | 1.358 (1.357–1.359) | 12.658 (12.658–12.664) |
| mtp_batch1 | EC | edit | 5.578 (5.573–5.581) | 1.356 (1.355–1.357) | 12.649 (12.645–12.660) |
| mtp_batch1 | EC | code | 5.586 (5.586–5.587) | 0.826 (0.825–0.827) | 12.104 (12.101–12.106) |
| mtp_batch2 | CE | code | 5.676 (5.668–5.677) | 0.815 (0.814–0.817) | 11.915 (11.911–11.933) |
| mtp_batch2 | CE | edit | 5.660 (5.660–5.661) | 1.338 (1.338–1.340) | 12.469 (12.468–12.470) |
| mtp_batch2 | EC | edit | 5.660 (5.655–5.661) | 1.341 (1.339–1.342) | 12.473 (12.468–12.482) |
| mtp_batch2 | EC | code | 5.668 (5.667–5.670) | 0.816 (0.815–0.816) | 11.932 (11.927–11.932) |
| target2 | CE | code | 5.038 (5.034–5.045) | 0.502 (0.502–0.503) | 13.008 (12.990–13.017) |
| target2 | CE | edit | 5.019 (5.014–5.032) | 1.030 (1.029–1.031) | 13.584 (13.549–13.595) |
| target2 | EC | edit | 5.030 (5.029–5.030) | 1.030 (1.029–1.030) | 13.555 (13.555–13.558) |
| target2 | EC | code | 5.042 (5.036–5.042) | 0.502 (0.501–0.503) | 12.998 (12.997–13.011) |

Compared with the adjacent target, depth one increased decode rates by
10.10–10.53% forward and 12.42–12.78% reverse. Elapsed time fell by
6.11–6.40% and 7.98–8.41%, while TTFT rose by 32.69–65.88% and
29.89–62.39%. Keep this opt-in. Omit depth and batched verification to
restore the target control. The subsequent #65 integration added prefill
measurement code and tests outside this TP2 execution path.

## Prefill test integration

Job 12348 at `8fc492d7fedad14cfc898961bda158d0c425d640` completed 0:0
in 12m42s with the pinned image above. Wheel SHA-256
`5183c86178e099712ab445d71a42eddc07f0b9a2a3a333f4fb10e4417d9a6561`.
Ruff and wheel build passed, along with 1,104 CPU, 600 draft CPU and
384 runtime CPU tests. This includes the #65 prefill tests and the TP2
grouped expert routing checks. The GPU evidence above remains tied to
`4567891`; the TP2 launcher and inference path are unchanged.

## Final integration checks

Both CPU jobs used the pinned image above and passed Ruff, formatting
and wheel build. Counts are CPU, draft CPU and runtime CPU respectively.

| Job | Revision | Tests passed | Wheel SHA-256 |
| --- | --- | --- | --- |
| 12352 | `f1c36e9` | 1101 / 600 / 384 | `80b568f9101f4a8289548a57f97f210826acd6b1e1cae2b3f2bce1044793c2db` |
| 12356 | `9ed666b` | 1108 / 600 / 384 | `2d507bf5408d00bfc443ce01c324d885c77b55e54b1b4d2542b7a6ac5608500f` |

The first removed the [adaptive wrapper](2026-12-26-nano-adaptive-depth.md).
The second incorporated the isolated #51 probe and its tests. Neither
changed fixed-depth TP2 inference. Job 12340 remains the GPU measurement.
