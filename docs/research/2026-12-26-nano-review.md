# Nano review qualification · 26 December 2026

[PR #55](https://github.com/n1024829/vllm-mi250/pull/55) tested
`e608f97aa531c69d4b07a98c160f802f0399ef51` after integrating #82 and #83.
The ordered TP2 loader still selects sharded weights. The vocabulary
cache and C1 finalist were off. No serving defaults changed.
[Earlier checks](2026-12-26-nano-review-tp1.md) cover the review fixes
before #83. Job 12374 was withdrawn before allocation to retest the
integrated loader. All jobs below completed 0:0 on MI210.

- Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Identity SHA-256 `993de2988cb14dff4f2ae785420d42eb828111454976397400159b65ecbabf0a`
- vLLM 0.35 image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`

| Job | Coverage | Duration | Wheel SHA-256 |
| --- | --- | --- | --- |
| 12394 | Ruff, format, wheel, 1234 CPU / 620 draft / 428 runtime | 12m00s | `68acff6278914f8873465212f7893d7501d5e841326560b8ffd7bccbdf53c846` |
| 12395 | Two colocated MI210s, four fresh TP2 launches | 36m17s | `db22c9174b95495076aeefcd8cc00b78070e912eb72109fd5b9c060aa47dd7c0` |
| 12396 | One MI210, nine fresh TP1 launches | 50m00s | `e7565d6fd862eeb846344f542ffff2232135a953aedae7efa7b2e80c6e906f46` |

## TP2 comparison with job 12340

Reused [12340's procedure](2026-12-26-nano-tp2-integrated.md) with the
same launcher, Torch-first bootstrap, sealed references and ordered
row-W2 target. Run target, batched depth one, batched depth one, target.
Use `--ordered --row-w2 --benchmark --holdout` with the matched 12248
fixture. Add `--depth 1 --batch-verify` and the verified first target
control and digest for native MTP. Both target serial traces matched
`87c9b79934db57d83a5c64aa02b0348a63b1165a286050cd48b4be7a5c6f946d`.

All launches verified both ranks and checkpoint shards, five short
prompts in both orders, exact greedy outputs and stops, and the held-out
controls including the immediate prose stop. Maximum short score error
was 0.057492 nat against the 0.10 limit. Both MTP workers passed committed
state and rejection checks, accepted 20/34 eligible short proposals and
recorded 50 short and 556 benchmark verification windows per rank.
Peak per rank was 54.006 GiB target and 53.954 GiB MTP, matching 12340.
All four shutdowns were clean with over 60 GiB free on each device.

| Launch order | Decode vs adjacent target | Elapsed vs target | TTFT vs target | MTP decode vs 12340 | Target decode vs 12340 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target then MTP | +11.26 to +11.85% | −7.63 to −7.04% | +32.03 to +64.62% | +1.35 to +1.42% | −0.11 to +0.56% |
| MTP then target | +18.01 to +20.00% | −13.37 to −12.25% | +27.33 to +58.15% | +3.22 to +4.64% | −1.85 to −1.66% |

Ranges compare corresponding medians for code and edit in each prompt
order. Job 12340 saw +10.10–10.53% and +12.42–12.78% paired decode.
The larger reverse gain includes a slower second target. Its elapsed
medians grew 1.55–1.81% versus 12340, while the first target changed
−0.57 to +0.08%. The slowdown did not repeat across orders. These runs
do not establish a speed change caused by removing a disabled switch.
The higher TTFT remains a cost. Keep batching opt-in.

CE runs code then edit and EC reverses them. Both tables show median
(minimum–maximum) across three 64-output requests after warmup.

| Arm | Order | Case | Decode (tokens/s) | TTFT (s) | Elapsed (s) |
| --- | --- | --- | ---: | ---: | ---: |
| target1 | CE | code | 5.067 (5.033–5.094) | 0.495 (0.495–0.499) | 12.929 (12.863–13.015) |
| target1 | CE | edit | 5.051 (5.045–5.080) | 1.016 (1.015–1.017) | 13.487 (13.418–13.504) |
| target1 | EC | edit | 5.075 (5.069–5.082) | 1.016 (1.015–1.016) | 13.430 (13.412–13.445) |
| target1 | EC | code | 5.091 (5.079–5.094) | 0.496 (0.496–0.496) | 12.869 (12.864–12.901) |
| mtp_batch1 | CE | code | 5.662 (5.661–5.682) | 0.815 (0.814–0.817) | 11.943 (11.903–11.944) |
| mtp_batch1 | CE | edit | 5.650 (5.649–5.653) | 1.342 (1.339–1.343) | 12.493 (12.484–12.494) |
| mtp_batch1 | EC | edit | 5.654 (5.649–5.655) | 1.341 (1.341–1.342) | 12.484 (12.481–12.494) |
| mtp_batch1 | EC | code | 5.665 (5.661–5.725) | 0.814 (0.814–0.817) | 11.935 (11.819–11.946) |
| mtp_batch2 | CE | code | 5.858 (5.852–6.045) | 0.795 (0.778–0.795) | 11.548 (11.200–11.560) |
| mtp_batch2 | CE | edit | 5.923 (5.847–5.959) | 1.313 (1.292–1.313) | 11.950 (11.865–12.088) |
| mtp_batch2 | EC | edit | 5.844 (5.843–5.847) | 1.311 (1.310–1.311) | 12.090 (12.086–12.094) |
| mtp_batch2 | EC | code | 5.851 (5.850–5.855) | 0.795 (0.794–0.795) | 11.562 (11.554–11.563) |
| target2 | CE | code | 4.945 (4.938–4.953) | 0.502 (0.501–0.504) | 13.244 (13.221–13.263) |
| target2 | CE | edit | 4.936 (4.922–4.940) | 1.030 (1.029–1.032) | 13.794 (13.784–13.832) |
| target2 | EC | edit | 4.942 (4.942–4.947) | 1.030 (1.029–1.030) | 13.777 (13.766–13.777) |
| target2 | EC | code | 4.958 (4.952–4.959) | 0.503 (0.502–0.503) | 13.210 (13.209–13.223) |

## TP1 repeat after integrating #83

Used the [same TP1 controls](2026-12-26-nano-review-tp1.md#integrated-tp1-comparison)
with the 4K ordered target, scalar index and native MTP. The first
number is depth and the second is order (1 forward, 2 reverse).
All nine launches passed short and held-out gates and freed over 60 GiB
each. Maximum short error was 0.057492 nat. The optional Mooncake EP
import warning persisted with expert parallelism disabled. Both eager
MTP workers accepted 13/22 short proposals and resumed after rejection.
Each MTP graph worker recorded 384 batched layer windows through the
short checks. All 15 audits matched committed serial state across 40
layers and seven steps. The repeated depth-one proposal and commit plans
matched exactly. Depth two covers correctness in one order only.

Depth-one graph decode gained 8.73–8.75% forward and 8.53–8.56% reverse
over target graph. Elapsed fell 4.41–5.78% and 6.77–7.20%. TTFT rose
12.41–16.37% forward and fell 1.23–2.24% reverse. Eager MTP gained
6.80–7.08% in forward decode but lost 14.69–14.70% in reverse. The
target rate changed from about 5.6 to 6.3 tokens/s across fresh workers.
This order sensitivity also occurred on the reviewed build in 12375.
Do not promote eager MTP on these timings.

| Arm | Case | Decode tokens/s | TTFT s | Elapsed s | Peak GiB | Replays |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| eager-0-1 | code | 5.600 (5.588–5.603) | 0.693 (0.691–0.694) | 11.942 (11.936–11.968) | 53.206 | 0–0 |
| eager-0-1 | edit | 5.582 (5.576–5.588) | 1.266 (1.265–1.266) | 12.553 (12.540–12.564) | 53.251 | 0–0 |
| eager-1-1 | code | 5.981 (5.605–5.988) | 0.779 (0.777–0.839) | 11.313 (11.297–12.078) | 54.887 | 0–0 |
| eager-1-1 | edit | 5.977 (5.974–5.980) | 1.321 (1.318–1.324) | 11.863 (11.856–11.864) | 54.931 | 0–0 |
| graph-0-1 | code | 13.115 (13.114–13.116) | 0.489 (0.489–0.492) | 5.292 (5.292–5.295) | 53.363 | 63–63 |
| graph-0-1 | edit | 13.115 (13.112–13.117) | 1.029 (1.028–1.029) | 5.833 (5.831–5.834) | 53.408 | 63–63 |
| graph-1-1 | code | 14.262 (14.261–14.262) | 0.569 (0.568–0.569) | 4.987 (4.985–4.987) | 54.967 | 37–37 |
| graph-1-1 | edit | 14.261 (14.256–14.261) | 1.157 (1.155–1.158) | 5.576 (5.573–5.576) | 55.012 | 37–37 |
| graph-2-1 | code | 13.140 (13.138–13.142) | 0.522 (0.522–0.522) | 5.316 (5.316–5.317) | 54.972 | 29–29 |
| graph-2-1 | edit | 12.502 (12.500–12.510) | 1.333 (1.332–1.335) | 6.373 (6.368–6.374) | 55.016 | 26–26 |
| graph-1-2 | code | 14.243 (14.242–14.244) | 0.546 (0.545–0.547) | 4.969 (4.968–4.971) | 54.967 | 37–37 |
| graph-1-2 | edit | 14.240 (14.239–14.240) | 1.118 (1.118–1.121) | 5.543 (5.542–5.545) | 55.012 | 37–37 |
| graph-0-2 | code | 13.120 (13.119–13.120) | 0.553 (0.550–0.553) | 5.355 (5.352–5.355) | 53.363 | 63–63 |
| graph-0-2 | edit | 13.121 (13.119–13.121) | 1.144 (1.144–1.147) | 5.945 (5.945–5.949) | 53.408 | 63–63 |
| eager-1-2 | code | 5.402 (5.398–6.033) | 0.838 (0.814–0.839) | 12.502 (11.256–12.509) | 54.887 | 0–0 |
| eager-1-2 | edit | 5.397 (5.388–5.400) | 1.410 (1.409–1.411) | 13.084 (13.075–13.102) | 54.931 | 0–0 |
| eager-0-2 | code | 6.333 (6.332–6.335) | 0.642 (0.642–0.643) | 10.591 (10.587–10.592) | 53.206 | 0–0 |
| eager-0-2 | edit | 6.326 (6.321–6.331) | 1.184 (1.182–1.186) | 11.142 (11.133–11.153) | 53.251 | 0–0 |

## Rollback and limits

For TP2 retain ordered row-W2 and omit depth and batch verification to
restore the final target control. For TP1 clear MTP and graph switches,
then restart the target-only worker as in the final eager launch.
[Unsupported combinations and retired flags](2026-12-25-nano-depth.md#current-qualification-limits)
remain blocked. The vocabulary cache requires TP1 without speculation.
No claim extends to other checkpoints, concurrent serving, MI250 or
combined finalist optimisations.
