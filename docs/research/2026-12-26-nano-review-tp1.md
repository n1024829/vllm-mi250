# Nano TP1 after review · 26 December 2026

[PR #55](https://github.com/n1024829/vllm-mi250/pull/55) removed the
unmeasured scheduler cache at `5b2efb8`. [M2.65](../../ROADMAP.md)
defers it pending profiling. The tested integration with #82 is
`df2d2292d9f0dc5264e88e2cbd83691d7cc4cf1c`. Cached vocabulary projection
is limited to TP1 without speculation. These tests keep it off.
[Retired flags and depth limits](2026-12-25-nano-depth.md#current-qualification-limits)
apply to all current runs.

## Checks and artifacts

Pinned vLLM 0.35 image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
Both CPU jobs passed Ruff, formatting and installed-wheel testing.
Counts are CPU / draft CPU / runtime CPU.

| Job | Revision | Result | Wheel SHA-256 |
| --- | --- | --- | --- |
| 12365 | `59686ec` | 1113 / 595 / 400 | `e1b9123272e3e5c9dc0b77fbcc58e232bbdbc3eb38dfda8089603d4737838ba0` |
| 12367 | `59686ec` | Nine TP1 launches passed | `e30d69bf4ada20ed8b0c698dc8060b5ac9aa49ddc372910818e3afeaa56a4642` |
| 12373 | `df2d229` | 1132 / 612 / 407 | `2a4729cdccdbf0d585b19505e09f2182b15f68c101e95c59a6549b97b25be71d` |
| 12375 | `4e0f716` | Four eager controls | `2ce42816351840e07e69a007d855a1812ec74a3d8f3287cc28def0163245aea0` |
| 12375 | `df2d229` | Nine integrated launches | `bc78b2aa539949f710367be39bbcfffeac1e5d18c5691ba1b01ac7994ebb468d` |

Five draft tests disappeared with the cache (four duplicate snapshot
cases and one reuse-only test). The four uncached accepted snapshots and
synthetic depth-three sizing checks remain. The integration adds #82's
tests and three rejection cases for incompatible vocabulary modes.
TP2 job 12366 was withdrawn before allocation when #82 changed logits.

## Integrated TP1 comparison

Job 12375 completed 0:0 in 1h14m10s on one MI210. The table follows
launch order. Prior is the reviewed eager implementation with metadata
caching off. Eager and graph use the integrated commit. The first number
is native MTP depth. The last number indicates code then edit (1) or
edit then code (2). All launches used the 4K ordered target with scalar
index, publisher precision, no prefix cache and the default vocabulary
head. Target graphs used GRAPH_4K. Verification used MTP_GRAPH and
MTP_BATCH_GDP with the matching depth flag at two.

All 13 launches passed the five short greedy, stop and score checks
(maximum error 0.057492 nat, limit 0.10). Eager audits compared committed
states with job 12167. All four eager MTP workers accepted 13/22 eligible
short proposals and resumed after rejection. Each verification graph
worker recorded 384 batched layer windows through the short checks.
The 15 graph history audits compared all 40 state layers over seven
committed steps per prompt. Depth-one proposals and accepted prefixes
matched on repeat. Code and edit matched the held-out control. Prose
stopped after one token. All 13 workers released over 60 GiB free HBM
before the next launch or exit. Each logged the optional Mooncake EP
import warning. Expert parallelism was disabled.

Depth-one graph decode gained 8.82–8.85% forward and 9.05–9.06% reverse
over the corresponding target graph. Elapsed time fell 8.12–8.13% and
6.69–7.29%. TTFT fell 8.17–8.32% forward and rose 0.86–2.79% reverse.
Depth two is a single-order state and dispatch check only.

In job 12367 the final eager target ran about 11% slower than the first.
Job 12375 bracketed the integrated runs with the reviewed commit to
investigate. Candidate target decode was 24.39–24.57% faster forward
and 10.25–10.74% slower reverse than the reviewed target. The reviewed
target itself changed from 5.097 to 5.670 tokens/s on code. Eager MTP
was 10.41–10.53% faster forward and ranged from 1.90% slower to 4.89%
faster reverse. Fresh workers and order varied together. The direction
did not repeat and these runs cannot isolate the cause. No eager speedup
is claimed. Keep speculation opt-in. Clear the graph and MTP flags and
restart target-only for rollback.

Three warm 64-output trials after one warmup, median (minimum–maximum).
Peak is maximum allocated HBM. Replays are the per-trial count range.

| Arm | Case | Decode tokens/s | TTFT s | Elapsed s | Peak GiB | Replays |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prior-0-1 | code | 5.097 (5.094–5.106) | 0.742 (0.741–0.744) | 13.101 (13.081–13.111) | 53.206 | 0–0 |
| prior-0-1 | edit | 5.084 (5.076–5.085) | 1.340 (1.340–1.341) | 13.732 (13.731–13.751) | 53.251 | 0–0 |
| prior-1-1 | code | 5.388 (5.378–5.390) | 0.839 (0.838–0.842) | 12.530 (12.528–12.556) | 54.887 | 0–0 |
| prior-1-1 | edit | 5.369 (5.367–5.372) | 1.412 (1.411–1.412) | 13.146 (13.139–13.150) | 54.931 | 0–0 |
| eager-0-1 | code | 6.340 (6.340–6.365) | 0.640 (0.637–0.641) | 10.578 (10.536–10.578) | 53.206 | 0–0 |
| eager-0-1 | edit | 6.333 (6.331–6.334) | 1.176 (1.172–1.180) | 11.124 (11.118–11.131) | 53.251 | 0–0 |
| eager-1-1 | code | 5.949 (5.944–5.951) | 0.784 (0.783–0.786) | 11.374 (11.369–11.385) | 54.887 | 0–0 |
| eager-1-1 | edit | 5.934 (5.933–5.937) | 1.329 (1.329–1.331) | 11.945 (11.940–11.950) | 54.931 | 0–0 |
| graph-0-1 | code | 13.107 (13.105–13.111) | 0.551 (0.549–0.551) | 5.356 (5.356–5.358) | 53.363 | 63–63 |
| graph-0-1 | edit | 13.111 (13.111–13.114) | 1.145 (1.137–1.145) | 5.949 (5.942–5.950) | 53.408 | 63–63 |
| graph-1-1 | code | 14.266 (14.265–14.268) | 0.506 (0.505–0.509) | 4.921 (4.921–4.925) | 54.967 | 37–37 |
| graph-1-1 | edit | 14.267 (14.264–14.271) | 1.049 (1.049–1.050) | 5.465 (5.463–5.466) | 55.012 | 37–37 |
| graph-2-1 | code | 13.039 (13.036–13.039) | 0.561 (0.561–0.561) | 5.393 (5.393–5.394) | 54.972 | 29–29 |
| graph-2-1 | edit | 12.366 (12.355–12.367) | 1.443 (1.440–1.451) | 6.539 (6.538–6.545) | 55.016 | 26–26 |
| graph-1-2 | code | 14.327 (14.324–14.332) | 0.506 (0.505–0.506) | 4.902 (4.902–4.904) | 54.967 | 37–37 |
| graph-1-2 | edit | 14.326 (14.321–14.327) | 1.045 (1.043–1.045) | 5.442 (5.440–5.445) | 55.012 | 37–37 |
| graph-0-2 | code | 13.138 (13.137–13.139) | 0.492 (0.492–0.493) | 5.288 (5.287–5.288) | 53.363 | 63–63 |
| graph-0-2 | edit | 13.136 (13.134–13.140) | 1.036 (1.035–1.038) | 5.832 (5.832–5.833) | 53.408 | 63–63 |
| eager-1-2 | code | 5.335 (5.330–5.336) | 0.845 (0.844–0.846) | 12.653 (12.653–12.663) | 54.887 | 0–0 |
| eager-1-2 | edit | 5.326 (5.326–5.331) | 1.418 (1.417–1.421) | 13.247 (13.235–13.251) | 54.931 | 0–0 |
| eager-0-2 | code | 5.089 (5.089–5.090) | 0.742 (0.741–0.745) | 13.120 (13.119–13.126) | 53.206 | 0–0 |
| eager-0-2 | edit | 5.050 (5.046–5.055) | 1.343 (1.338–1.344) | 13.814 (13.805–13.828) | 53.251 | 0–0 |
| prior-1-2 | code | 5.086 (4.911–5.432) | 0.835 (0.834–0.900) | 13.221 (12.432–13.729) | 54.887 | 0–0 |
| prior-1-2 | edit | 5.429 (5.425–5.430) | 1.396 (1.396–1.396) | 13.001 (12.997–13.010) | 54.931 | 0–0 |
| prior-0-2 | code | 5.670 (5.670–5.672) | 0.692 (0.690–0.693) | 11.803 (11.797–11.804) | 53.206 | 0–0 |
| prior-0-2 | edit | 5.657 (5.648–5.659) | 1.260 (1.258–1.263) | 12.396 (12.391–12.419) | 53.251 | 0–0 |
