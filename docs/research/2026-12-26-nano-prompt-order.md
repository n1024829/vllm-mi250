# Nano prompt order and runtime variation · 26 December 2026

Job 12341 on one MI210 at `85fe939a0c95a1c783c1e37cf491e7f23e37f6dc`.
Completed 0:0 in 1h08m21s. The [previous comparison](2026-12-26-nano-runtime-pair.md)
records the same wheels and runtime images. Workers ran 0.35, 0.36,
0.36, 0.35, each with a fresh target (depth 0) and native MTP (depth 1).
Each worker ran both prompt orders. The first two launches ran prose,
code, edit first; the second two started with edit, code, prose.
Prose stopped during warmup. Code and edit each used one warmup and
three measured 64-token requests per order.

All eight workers passed short and held-out parity. The four native MTP
workers matched the five verification histories and each accepted 13/22
eligible short proposals. The final target and MTP controls restored the
pinned wheel and image. This run covers Nano only.

## Matched decode rates

The first candidate target was 10.28–10.60% slower than the first pinned
target. The second was 0.41–0.99% faster than the final pinned target.
The candidate's target and MTP workers both changed by roughly 12% across
launches at fixed prompt order. The data do not identify the cause.
Native MTP on 0.36 exceeded pinned MTP by 0.80–1.10% in the first
comparison and 12.81–23.24% in the second. Target-only decoding remained
faster than MTP within each 0.36 launch. Reversing prompt order changed
decode medians by at most 0.14% within each 0.36 worker.

The final pinned MTP worker ran the reverse order first. Its three edit
trials fell from 5.496 to 5.372 to 4.945 tokens/s. The subsequent forward
edit trials ranged from 4.923 to 4.934 tokens/s. The 9.116% difference
between edit medians therefore includes variation within a single prompt
block. Prompt order alone cannot explain the observed spread. Across
both jobs the evidence does not establish a repeatable runtime advantage.
Keep 0.35 pinned while Mini qualification remains open.

| Depth | Prompt | Prompt order | First 0.36 vs 0.35 | Second 0.36 vs 0.35 | Change between 0.35 workers | Change between 0.36 workers |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | code | forward | -10.28% | +0.82% | -0.68% | +11.60% |
| 0 | code | reverse | -10.38% | +0.76% | -0.57% | +11.79% |
| 0 | edit | forward | -10.51% | +0.99% | -0.57% | +12.20% |
| 0 | edit | reverse | -10.60% | +0.41% | -0.25% | +12.04% |
| 1 | code | forward | +1.01% | +23.24% | -8.47% | +11.68% |
| 1 | code | reverse | +1.07% | +22.35% | -7.74% | +11.69% |
| 1 | edit | forward | +0.80% | +23.24% | -8.42% | +11.96% |
| 1 | edit | reverse | +1.10% | +12.81% | +0.13% | +11.73% |

## Within each worker

| Worker | Depth | Case | Reverse vs forward decode | Second vs first decode | Reverse vs forward elapsed |
| --- | --- | --- | ---: | ---: | ---: |
| old-1 | 0 | code | -0.029% | -0.029% | +0.028% |
| old-1 | 0 | edit | +0.206% | +0.206% | -0.190% |
| old-1 | 1 | code | -0.086% | -0.086% | +0.102% |
| old-1 | 1 | edit | -0.203% | -0.203% | +0.224% |
| new-1 | 0 | code | -0.136% | -0.136% | +0.121% |
| new-1 | 0 | edit | +0.098% | +0.098% | -0.083% |
| new-1 | 1 | code | -0.025% | -0.025% | +0.017% |
| new-1 | 1 | edit | +0.094% | +0.094% | -0.109% |
| new-2 | 0 | code | +0.036% | -0.036% | -0.025% |
| new-2 | 0 | edit | -0.046% | +0.046% | +0.042% |
| new-2 | 1 | code | -0.014% | +0.014% | +0.038% |
| new-2 | 1 | edit | -0.118% | +0.118% | +0.116% |
| old-2 | 0 | code | +0.091% | -0.091% | -0.091% |
| old-2 | 0 | edit | +0.534% | -0.531% | -0.473% |
| old-2 | 1 | code | +0.714% | -0.709% | -0.720% |
| old-2 | 1 | edit | +9.116% | -8.355% | -8.196% |

## Repeated launches versus job 12334

Each row compares the same runtime, depth, launch position and prompt
order. Job 12334 ran only the first order used by each worker here.
Decode values are median tokens per second.

| Worker | Depth | Case | Earlier decode | Repeat decode | Decode change | Prefill change | Elapsed change |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 6.289 | 6.362 | +1.17% | -0.33% | -1.12% |
| old-1 | 0 | edit | 6.276 | 6.336 | +0.97% | -0.39% | -0.93% |
| old-1 | 1 | code | 4.921 | 5.379 | +9.30% | -5.31% | -8.39% |
| old-1 | 1 | edit | 4.903 | 5.376 | +9.64% | -4.73% | -8.51% |
| new-1 | 0 | code | 6.422 | 5.708 | -11.11% | +5.87% | +12.19% |
| new-1 | 0 | edit | 6.399 | 5.671 | -11.38% | +5.16% | +12.14% |
| new-1 | 1 | code | 5.296 | 5.433 | +2.58% | -2.02% | -2.48% |
| new-1 | 1 | edit | 5.284 | 5.419 | +2.55% | -2.19% | -2.43% |
| new-2 | 0 | code | 6.454 | 6.373 | -1.25% | +1.10% | +1.27% |
| new-2 | 0 | edit | 6.447 | 6.360 | -1.36% | +0.81% | +1.31% |
| new-2 | 1 | code | 5.305 | 6.067 | +14.35% | -7.64% | -12.36% |
| new-2 | 1 | edit | 5.293 | 6.060 | +14.48% | -7.08% | -12.21% |
| old-2 | 0 | code | 5.642 | 6.325 | +12.10% | -6.79% | -10.62% |
| old-2 | 0 | edit | 5.628 | 6.334 | +12.54% | -6.29% | -10.72% |
| old-2 | 1 | code | 5.963 | 4.958 | -16.85% | +10.62% | +19.87% |
| old-2 | 1 | edit | 5.969 | 5.372 | -10.01% | +3.91% | +10.45% |

## Measurements

Median (minimum–maximum) and peak allocated memory. Old denotes 0.35;
new denotes 0.36. The numeric suffix identifies the launch per version.

### Forward prompt order

| Arm | Depth | Prompt | Decode t/s | TTFT s | Prefill ms | Elapsed s | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 6.362 (6.362–6.363) | 0.645 (0.644–0.646) | 477.745 (476.957–477.982) | 10.547 (10.546–10.548) | 53.206 |
| old-1 | 0 | edit | 6.336 (6.336–6.339) | 1.195 (1.193–1.196) | 1026.932 (1025.227–1027.427) | 11.135 (11.133–11.138) | 53.251 |
| old-1 | 1 | code | 5.379 (5.378–5.384) | 0.836 (0.834–0.836) | 499.471 (499.041–499.893) | 12.549 (12.536–12.550) | 54.887 |
| old-1 | 1 | edit | 5.376 (5.372–5.383) | 1.405 (1.403–1.408) | 1069.539 (1066.510–1070.341) | 13.124 (13.107–13.135) | 54.931 |
| new-1 | 0 | code | 5.708 (5.684–5.710) | 0.689 (0.689–0.689) | 501.803 (501.614–502.938) | 11.726 (11.724–11.773) | 53.204 |
| new-1 | 0 | edit | 5.671 (5.668–5.675) | 1.256 (1.255–1.260) | 1066.593 (1065.583–1069.917) | 12.365 (12.362–12.372) | 53.247 |
| new-1 | 1 | code | 5.433 (5.429–5.436) | 0.835 (0.835–0.836) | 498.659 (498.416–499.409) | 12.432 (12.424–12.440) | 54.883 |
| new-1 | 1 | edit | 5.419 (5.417–5.427) | 1.395 (1.393–1.399) | 1056.711 (1055.283–1060.323) | 13.025 (13.002–13.025) | 54.926 |
| new-2 | 0 | code | 6.371 (6.370–6.373) | 0.642 (0.642–0.643) | 473.511 (473.220–473.808) | 10.531 (10.527–10.532) | 53.204 |
| new-2 | 0 | edit | 6.363 (6.356–6.364) | 1.181 (1.180–1.181) | 1011.807 (1010.606–1012.322) | 11.082 (11.081–11.093) | 53.247 |
| new-2 | 1 | code | 6.068 (6.067–6.070) | 0.769 (0.768–0.769) | 469.344 (468.753–469.713) | 11.151 (11.147–11.154) | 54.883 |
| new-2 | 1 | edit | 6.067 (6.062–6.073) | 1.304 (1.303–1.304) | 1001.823 (1001.167–1002.659) | 11.687 (11.678–11.697) | 54.926 |
| old-2 | 0 | code | 6.319 (6.315–6.384) | 0.639 (0.637–0.639) | 471.092 (470.769–471.814) | 10.609 (10.506–10.615) | 53.206 |
| old-2 | 0 | edit | 6.300 (6.298–6.308) | 1.179 (1.178–1.179) | 1010.068 (1009.993–1010.880) | 11.177 (11.166–11.182) | 53.251 |
| old-2 | 1 | code | 4.923 (4.908–4.928) | 0.896 (0.896–0.899) | 527.914 (527.045–528.126) | 13.695 (13.680–13.731) | 54.887 |
| old-2 | 1 | edit | 4.923 (4.923–4.934) | 1.486 (1.484–1.486) | 1114.737 (1114.013–1115.443) | 14.281 (14.254–14.283) | 54.931 |

### Reverse prompt order

| Arm | Depth | Prompt | Decode t/s | TTFT s | Prefill ms | Elapsed s | Peak GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old-1 | 0 | code | 6.361 (6.360–6.361) | 0.645 (0.645–0.646) | 477.619 (477.219–478.241) | 10.550 (10.549–10.552) | 53.206 |
| old-1 | 0 | edit | 6.349 (6.345–6.354) | 1.192 (1.190–1.193) | 1023.769 (1022.572–1024.713) | 11.114 (11.108–11.119) | 53.251 |
| old-1 | 1 | code | 5.374 (5.374–5.376) | 0.841 (0.837–0.843) | 502.997 (501.221–504.443) | 12.562 (12.561–12.564) | 54.887 |
| old-1 | 1 | edit | 5.365 (5.363–5.373) | 1.410 (1.408–1.411) | 1071.375 (1069.518–1071.432) | 13.154 (13.134–13.158) | 54.931 |
| new-1 | 0 | code | 5.701 (5.699–5.703) | 0.689 (0.689–0.690) | 501.984 (500.958–502.487) | 11.740 (11.737–11.745) | 53.204 |
| new-1 | 0 | edit | 5.676 (5.675–5.682) | 1.255 (1.254–1.256) | 1065.649 (1065.010–1065.950) | 12.354 (12.342–12.358) | 53.247 |
| new-1 | 1 | code | 5.432 (5.428–5.432) | 0.836 (0.835–0.837) | 498.945 (498.524–499.504) | 12.434 (12.434–12.443) | 54.883 |
| new-1 | 1 | edit | 5.424 (5.424–5.425) | 1.395 (1.394–1.399) | 1055.612 (1055.436–1060.429) | 13.010 (13.010–13.012) | 54.926 |
| new-2 | 0 | code | 6.373 (6.367–6.376) | 0.643 (0.642–0.643) | 473.964 (473.506–474.324) | 10.528 (10.524–10.537) | 53.204 |
| new-2 | 0 | edit | 6.360 (6.358–6.365) | 1.181 (1.180–1.183) | 1011.962 (1011.035–1013.498) | 11.086 (11.079–11.091) | 53.247 |
| new-2 | 1 | code | 6.067 (6.064–6.067) | 0.770 (0.769–0.771) | 470.193 (469.283–470.893) | 11.156 (11.154–11.158) | 54.883 |
| new-2 | 1 | edit | 6.060 (6.059–6.067) | 1.305 (1.305–1.306) | 1004.177 (1003.423–1004.188) | 11.701 (11.689–11.703) | 54.926 |
| old-2 | 0 | code | 6.325 (6.324–6.326) | 0.637 (0.637–0.639) | 470.455 (470.150–471.385) | 10.600 (10.595–10.600) | 53.206 |
| old-2 | 0 | edit | 6.334 (6.321–6.347) | 1.178 (1.173–1.179) | 1010.332 (1007.260–1010.757) | 11.124 (11.100–11.146) | 53.251 |
| old-2 | 1 | code | 4.958 (4.958–4.962) | 0.891 (0.889–0.892) | 523.985 (522.339–524.679) | 13.597 (13.584–13.600) | 54.887 |
| old-2 | 1 | edit | 5.372 (4.945–5.496) | 1.383 (1.377–1.477) | 1051.269 (1045.209–1109.014) | 13.111 (12.839–14.218) | 54.931 |
