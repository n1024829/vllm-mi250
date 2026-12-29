# Nano eager TP2 communication and overlap · 28 December 2026

[Issue #63](https://github.com/n1024829/vllm-mi250/issues/63) follows the
[ordered eager controls](2026-12-26-nano-tp2-integrated.md). This study
uses two colocated MI210s on gfx90a. No graph, prefix reuse or proposals.
All requests are greedy, with one active sequence and scoring enabled.
The multi-GPU tasks differ from the single-GPU #104 short benchmark.

## Reproduce the comparison

Use the locked Nano checkpoint, private identity and held-out control
receipts from the original study. Run the existing
`scripts.nano_tp2_eager` module with the identity file, its SHA-256,
`--ordered --row-w2 --control` and a fresh trace file, then
`--benchmark --holdout` and the sealed expected-output file. Add
`--phases` for job 12643 alone. The phase probe uses the stock ordering.
The two diagnostic variants below can be reproduced from the historical
commit. Keep the two ranks on one host. Use a fresh engine and separate
cache directories per arm.

All three jobs used runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The original trace seal on the five short controls in both prompt orders
was `87c9b79934db57d83a5c64aa02b0348a63b1165a286050cd48b4be7a5c6f946d`.
Check IDs, scores, stops and both rank traces before each benchmark.
Require an immediate natural EOS on prose. Warm code (26 input tokens)
and edit (63 input tokens) once each, then time three trials per prompt
in each prompt order with 64 generated tokens. Keep the additional
instrumented request outside the latency sample.

## Where the time went

Job 12643 at `966a132a0b81831ec4e8be6cc5116d4996eb22a4` completed
in 16m20s, wheel SHA-256
`e55a930d17a33f57583282ac14cd2e937a573afbd36465dc4c43e23046aac1dc`.
The short controls had maximum chosen-score difference 0.057492 nat.
Both ranks peaked at 57,988,942,848 allocated bytes and released both
devices on exit. Values are median (min–max). The last field in the
first column identifies the measured prompt.

| Prompt order and case | TTFT s | Decode t/s | Elapsed s |
| --- | --- | --- | --- |
| code-edit-code | 0.507 (0.502–0.509) | 4.920 (4.906–4.976) | 13.311 (13.164–13.351) |
| code-edit-edit | 1.041 (1.035–1.048) | 4.899 (4.897–4.928) | 13.894 (13.826–13.913) |
| edit-code-edit | 1.047 (1.045–1.051) | 4.890 (4.885–4.891) | 13.934 (13.928–13.941) |
| edit-code-code | 0.509 (0.508–0.509) | 4.900 (4.899–4.904) | 13.367 (13.355–13.370) |

The separate code probe took a pair of GPU events around each call,
then synchronized at the end. Count input bytes to each operation on
one rank. These counts omit output writes and protocol overhead. The
89 input rows are the 26-token prefill and 63 single-token forwards.
The one batched prefill and 63 decode steps each visit 28 expert layers.
Each step has 72 residual writes and 101 reads, including shortcuts and
the final readout.

| Operation | Calls per rank | Input bytes per rank | Rank 0 ms | Rank 1 ms |
| --- | ---: | ---: | ---: | ---: |
| W1 activation all-gather | 1,792 | 102,072,320 | 391.5 | 1,942.2 |
| W2 output all-reduce | 1,792 | 76,554,240 | 167.4 | 339.0 |
| Residual read | 6,464 | 165,685,248 | 1,425.8 | 884.5 |
| Residual write | 4,608 | 118,112,256 | 486.0 | 327.3 |

These intervals include waits. The ranks overlap, so adding their times
would overstate exposed cost. The larger reduction interval alone is
about 2.5% of the 13.311 s uninstrumented code median. The larger
gather and reduction total on one rank is 17.1%. Either ratio can
include synchronization with work on the other rank. Neither gives
the speedup available from changing the network. At 4.92 tokens/s,
a 3% gain requires saving about 5.9 ms per decision, or 211 µs per
expert layer if savings are confined there.

## Two isolated trials

[Predeclared comparison](https://github.com/n1024829/vllm-mi250/issues/63#issuecomment-8147799685).
A is the stock ordered target with row-sharded W2. Both experiments
keep the input gather, FP32 reduction, BF16 rounding and original
expert order. Only single-row blocks use the changed path.

* B (`--study post`) folds the FP32 to BF16 conversion of ten reduced
  slots into the existing gain loop. Compare every mixture bit during
  traced parity and check for zero spills.
* C (`--study overlap`) routes the pre-attention shortcut on a side
  stream. Make the stream wait for the shortcut, retain the input and
  output allocations, and join before the addition to the shared branch.

Job 12661 at `1172994895a51b34590584f601fb041870e8fc08`, wheel
`536e8f6383c77944917bedd277d8d7e7c426ba4b8a643e0e67006c8f6c61a83d`,
failed the aggregate B benchmark dispatch check after passing 3,640
parity calls per rank. The actual count was unavailable. The final A
reproduced the trace and passed teardown. Discard these candidate
timings. Slurm recorded 1:0 after 26m28s.

Job 12668 completed in 51m22s at `d0fcc6f1da76cafbb107dd06910cec961c1e3a75`, wheel
`e96b24686940c85102cbf9c2467e41815028a584b84fdd820054892f7b7dbafc`.
[Separate the stop probe](https://github.com/n1024829/vllm-mi250/issues/63#issuecomment-8149067282)
before timing. Check every ID and absolute position during the prose
request. Require both ranks to agree on whether a final forward consumed
EOS. Only this verified step may add 28 calls per rank. Remove the hook
and start a separate count for the two timed workloads. With two warmups,
12 timed requests and one collective probe, require 15 × 63 × 28 =
26,460 calls on each rank. The original short parity totals are 3,640
for B and 1,960 for C. B visits individual expert rows within the short
prompts. C overlaps the single-row decode blocks only.

## Matched decode results

Compare B1 and C1 to A1, then C2 and B2 to the restored A2. Require
at least 3% higher median decode for each case in both prompt orders
and both arm orders with no peak increase on either device. Each cell
gives tokens/s as median (min–max). The arrows give prompt order.

| Arm | Code→edit, code | Code→edit, edit | Edit→code, edit | Edit→code, code |
| --- | --- | --- | --- | --- |
| A1 | 5.105 (5.099–5.107) | 5.094 (5.088–5.094) | 5.084 (5.081–5.229) | 5.100 (5.096–5.222) |
| B1 | 5.072 (5.030–5.093) | 5.048 (5.032–5.050) | 5.038 (4.928–5.067) | 4.978 (4.943–5.075) |
| C1 | 4.931 (4.891–4.933) | 4.925 (4.919–4.935) | 4.784 (4.780–4.910) | 4.787 (4.787–4.820) |
| C2 | 4.925 (4.922–4.929) | 4.918 (4.915–4.918) | 4.921 (4.831–4.921) | 4.931 (4.929–4.931) |
| B2 | 4.895 (4.890–4.899) | 4.882 (4.879–4.898) | 5.046 (4.896–5.090) | 5.096 (4.917–5.098) |
| A2 | 5.085 (5.083–5.086) | 5.064 (5.063–5.069) | 4.885 (4.876–5.074) | 4.896 (4.892–4.990) |

All six arms reproduced the sealed serial trace, both rank checks and
the original 0.057492 nat maximum chosen-score difference on short
controls. B passed bitwise mixture comparison and the no-spill check.
Both ranks consumed EOS once at the expected position in **all four**
trial arms. Each then recorded exactly 26,460 trial calls. This explains
why the earlier count could fail. Job 12661 did not record its actual
count, so the cause there remains unconfirmed. The extra forward did
not produce an extra output token. All four scored cases per arm
passed the token, stop and score checks. The separate reduction probe
recorded 1,792 calls per rank in each arm.

### Latency

Each row gives first-token and elapsed seconds as median (min–max).
The first order runs code then edit and the second runs edit then code.
The columns identify the request being measured.

| Arm | Order | Code first token | Code elapsed | Edit first token | Edit elapsed |
| --- | --- | --- | --- | --- | --- |
| A1 | code-edit | 0.495 (0.494–0.496) | 12.835 (12.831–12.851) | 1.016 (1.015–1.017) | 13.385 (13.381–13.398) |
| A1 | edit-code | 0.494 (0.493–0.495) | 12.847 (12.557–12.857) | 1.017 (1.010–1.019) | 13.410 (13.058–13.416) |
| B1 | code-edit | 0.500 (0.494–0.501) | 12.914 (12.871–13.025) | 1.026 (1.013–1.029) | 13.505 (13.493–13.546) |
| B1 | edit-code | 0.501 (0.500–0.504) | 13.156 (12.914–13.251) | 1.029 (1.028–1.036) | 13.534 (13.462–13.820) |
| C1 | code-edit | 0.501 (0.500–0.501) | 13.278 (13.271–13.381) | 1.025 (1.023–1.032) | 13.816 (13.798–13.833) |
| C1 | edit-code | 0.506 (0.506–0.509) | 13.667 (13.577–13.670) | 1.027 (1.013–1.040) | 14.197 (13.845–14.218) |
| C2 | code-edit | 0.498 (0.498–0.500) | 13.291 (13.282–13.297) | 1.025 (1.024–1.026) | 13.838 (13.835–13.843) |
| C2 | edit-code | 0.499 (0.499–0.500) | 13.276 (13.275–13.280) | 1.025 (1.024–1.026) | 13.827 (13.826–14.068) |
| B2 | code-edit | 0.504 (0.504–0.505) | 13.377 (13.365–13.387) | 1.034 (1.033–1.036) | 13.939 (13.898–13.946) |
| B2 | edit-code | 0.493 (0.492–0.504) | 12.856 (12.850–13.315) | 1.031 (1.010–1.037) | 13.516 (13.386–13.905) |
| A2 | code-edit | 0.496 (0.495–0.497) | 12.885 (12.884–12.891) | 1.018 (1.017–1.020) | 13.458 (13.448–13.461) |
| A2 | edit-code | 0.504 (0.496–0.505) | 13.373 (13.121–13.381) | 1.025 (1.018–1.032) | 13.921 (13.434–13.953) |

### Decision

* Post-collective fusion changed median decode by −2.38% to −0.64% in the first arm order and −3.74% to +4.09% in reverse.
* Overlap changed median decode by −6.14% to −3.32% in the first arm order and −3.15% to +0.73% in reverse.

Neither trial reached the required gain. The trials include their runtime
guards and integer dispatch counters. The GPU event and input-history
probes were outside the timed requests. This comparison cannot isolate
bare kernel latency or establish how much work ran concurrently on the
side stream. Residual calls also include host dispatch and waits.

Peak allocation stayed at 57,988,942,848 bytes on each device. After
every arm both workers shut down cleanly and each GPU had more than
60 GiB free. A2 restored the stock execution path with a fresh engine.
The rejected implementations were removed at `0b02392`. Keep the stock
collectives and use `--phases` only for a separate diagnostic request.
Omit it to restore the previous benchmark. No serving changes follow.

The retained change adds phase measurement and validation to the
diagnostic script only. On `6c8ba03` and its integration with main
`1dac937`, all 44 focused TP2 CPU tests passed and the stricter
validator accepted both original 12643 rank receipts. The new
four-slot and tiled prefill profiles are disabled in ordered eager TP2.
No new model or multi-GPU profile is enabled.
