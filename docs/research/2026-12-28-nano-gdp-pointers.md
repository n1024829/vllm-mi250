# Six existing Nano GDP weight pointers · 28 December 2026

[Issue #158](https://github.com/n1024829/vllm-mi250/issues/158)
follows the packed decode experiment in [job 12283](2026-12-25-nano-decode-fusion-round-1.md).
The earlier design kept an additional 3.44 GiB of weights and gained
about 1.5–1.7% in decode. Test the original addresses to avoid that
allocation. The six matrices still contain 113,836,032 BF16 bytes per
layer, roughly one weight byte per floating-point operation for one
row. The savings must come from fewer launches, casts or intermediate
buffers. There are 32 recurrent layers. Saving 40 µs per layer would
remove 1.28 ms per token if the component savings transferred in full.

## Reproduction

The [retained revision](https://github.com/n1024829/vllm-mi250/tree/ef4663d016e1ea0c0be7067c450ab613f8748fd2)
contains the projection helper and the two GPU exactness tests.
To repeat those checks on one MI210, use the GPU tier on
`tests/gpu/test_nano_gdp_pointers.py`. Each test seeds its CUDA
generator with `158 + offset`. For each operand it draws
`rows * 3072 + offset` values and drops the first `offset` BF16
elements. The one-element offset therefore also changes the seed to 159.

Job 12655 used runtime
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `459b8efa59ce41f6ba50b96a2145e9c4e7673214377e608a82c78ebaa32e2402`.
Both GPU tests at offsets zero and one passed. Compare raw FP32
words to six ordered products and rounded BF16 words after splitting
the output. Reject spills, wrong weight order and multi-row inputs.

The following timing and assembly protocol used a separate private
harness. The eight-bank generator, graph measurements, instruction and
address checks, and raw receipts are outside the retained revision.

A uses six one-row ordered projections and concatenates Q, K and V.
B passes all six original pointers to one kernel. Each program computes
eight rows from exactly one weight, then the combined FP32 result is
converted to BF16 and viewed as QKV, beta, decay and gate. Preserve
the original eight accumulation lanes, reduction and separate rounding.
The loaded kernel reported 31 registers, 256 B LDS
and zero spills. Check FP32 multiply and add instructions and reject
MFMA and fused multiply-add. The assembly SHA-256 digest was
`87b50dae22c899788aaa7e44d2ccf08e290c034ce700a29ff41cc44c762c62ee`.

The timing harness used Torch CUDA generator seed 158 and drew
eight independent banks of contiguous operands, each
with one 3,072-element input and six matrices of widths 3,072 and
heights 3,072, 9,216, 4,608, 72, 24 and 1,536. Draw standard normals in
FP32 and round to BF16. Check 56 distinct addresses. Warm three times,
capture each arm, replay, then negate the first input in place. Require
the changed replay to match all six independent computations. Restore
the input, replay eight times and require the original answers.

Use nine paired HIP event samples per order. Divide the elapsed time
of 32 replays by 256 bank calls per sample. Show median (min–max) µs
per layer and the additional peak allocated bytes for an eight-bank
graph above the live allocation before its capture. Both orders must
save at least 40 µs at median with disjoint ranges. Check the original
operand addresses and hashes and rerun A after releasing both graphs.

| Order | A µs | B µs | Saved µs | A bytes | B bytes | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| AB | 351.407 (351.184–352.175) | 238.220 (238.117–238.406) | 113.187 | 337,920 | 374,272 | yes |
| BA | 349.006 (348.632–349.315) | 238.580 (238.454–238.826) | 110.426 | 337,920 | 374,272 | yes |

## Full model

The component cleared both gates. The 110–113 µs savings would remove
about 3.5–3.6 ms from decode at 32 layers with perfect transfer.
The [new comparison](https://github.com/n1024829/vllm-mi250/issues/158#issuecomment-8153499144)
starts at the measured D configuration from
[#168](https://github.com/n1024829/vllm-mi250/pull/168).
Jobs 12696 and 12700 each used one MI210 with runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and locked Nano revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
Job 12696
used private integration `63bace4d4d31d2d8129ad36979019b799a8518c1`,
the D build `035b58d` plus the two files from `ef4663d`. Wheel SHA-256
`b7c8dc01ac9c0f97d1140557cb60f110052a7ec28e1cc2217be6a6a91c6c55cc`. The two GPU offset tests, 33 draft tests and
63 runtime CPU tests passed.

Follow [#104](https://github.com/n1024829/vllm-mi250/issues/104).
Keep the 4K kit, TP1, 512-token chunk limit, scalar index, ordered
prefill and graph decode. Use one active request with two admitted
slots. Disable speculation and prefix reuse. Enable convolution/SiLU,
gated RMS, the fused router and the 3 GiB FP32 vocabulary cache for
both arms. Only E changes the one-row graph body. Wrap each GDP window
at warmup and capture, passing the six original weight pointers to
`launch` once. Present views of the combined BF16 result in the
original order, including a view of the first 16,896 columns instead of
the original QKV concatenation. Keep the dependent output projection
and the rest of each layer unchanged. The combined tensor holds the
current activation only. No weights are copied or repacked by E.

Job 12692 failed in 6m38s on D1 before any E measurement. After five
additional setup requests, the two 32-entry physical slot vectors for
English and code were exchanged at both the first and last steps.
Every other field, including the route, residual and recurrent digests,
matched 12680. Retain the failed receipt. For the retry run the
instrumented comparison in the original order, before any setup
requests. Require the complete 12680 digest including slots and the
12692 per-step history digest. Then run all five sealed controls plus
one English refill before constructing a new graph for timing.

Start fresh workers D1, E1, E2, D2. Compare the six-token English
and seven-token code fixtures at cap 64 with
natural EOS. Require the sealed IDs, finishes and selected scores within
0.10 nat. Compare exactly across all four workers, including the top two.
For each of 63 steps per prompt, compare residuals, convolution history,
recurrent memory, sparse selections and attention outputs. Compare
ordered expert assignments across the full trajectories. Require
the same output, route and endpoint state digest as in job 12680.
The combined history digest was `a253105741a059e51d29c638c719093cdae880c314a7db9ce70c1459754f5a0d`.

Discard the instrumented graph and all evidence hooks. Check graph
dispatch separately at warmup and capture. There are 32 recurrent
windows, 192 projection sites, 32 dependent projections and eight
attention layers. D uses the original projections. E replaces the 192
with 32 grouped calls and 32 QKV views. Both use 32 fused convolutions,
32 gated normalizations, 28 routing calls and one cached vocabulary
projection. The cache matches the FP32 conversion of its BF16 source
bit for bit. Check both tensors and their identities after timing.
The last worker restores D with no grouped calls.

Warm once per prompt and time three unprofiled requests. All reached
64 decisions. The new body and head each replayed 503 times per worker,
including 63 replays per measured request. Report median (min–max)
for decode over the 63 intervals after the first token. Peak allocation
starts after the state checks. Minimum free device memory uses readings
after each prompt warmup and after its three trials. Require at least
2% faster median decode with nonoverlapping ranges, at most 5% median
first-token and elapsed-time regression, and at most 1 MiB extra peak
allocation per order. Evaluate each prompt independently.

| Prompt | Arm | Decode t/s | TTFT s | Elapsed s | Peak B | Minimum free B |
| --- | --- | --- | --- | --- | --- | --- |
| English | D1 | 19.4882 (19.4786–19.4905) | 0.7600 (0.7595–0.7625) | 3.9943 (3.9922–3.9948) | 60523028480 | 4592762880 |
| English | E1 | 21.0002 (20.9970–21.0035) | 0.8053 (0.8039–0.8070) | 3.8053 (3.8035–3.8075) | 60523028480 | 4590665728 |
| English | E2 | 20.9531 (20.9518–20.9535) | 0.7889 (0.7888–0.7890) | 3.7957 (3.7955–3.7957) | 60523028480 | 4590665728 |
| English | D2 | 19.5111 (19.5101–19.5119) | 0.7546 (0.7541–0.7546) | 3.9834 (3.9831–3.9837) | 60523028480 | 4592762880 |
| Code | D1 | 19.4833 (19.4833–19.4927) | 0.8778 (0.8769–0.8810) | 4.1104 (4.1098–4.1145) | 60523028480 | 4592762880 |
| Code | E1 | 20.9995 (20.9959–21.0046) | 0.9296 (0.9278–0.9317) | 3.9297 (3.9272–3.9323) | 60523028480 | 4590665728 |
| Code | E2 | 20.9558 (20.9516–20.9586) | 0.9085 (0.9078–0.9090) | 3.9149 (3.9138–3.9159) | 60523028480 | 4590665728 |
| Code | D2 | 19.5145 (19.5053–19.5164) | 0.8689 (0.8687–0.8691) | 4.0972 (4.0970–4.0988) | 60523028480 | 4592762880 |

Report E/D minus one on medians. Time saved per token uses the difference of the reciprocal median decode rates.

| Prompt | Order | Decode | TTFT | Elapsed | Saved ms | Extra peak B | Pass | ≥20 t/s | >50 t/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | DE | +7.76% | +5.97% | -4.73% | 3.6944 | 0 | no | yes | no |
| English | ED | +7.39% | +4.55% | -4.71% | 3.5273 | 0 | yes | yes | no |
| Code | DE | +7.78% | +5.91% | -4.40% | 3.7057 | 0 | no | yes | no |
| Code | ED | +7.39% | +4.56% | -4.45% | 3.5244 | 0 | yes | yes | no |

## Decision

**Reject the decode-only candidate.** On one MI210, E exceeded
20 tokens/s separately for English and code in both orders. It
saved 3.52–3.71 ms per token at unchanged peak allocation, close
to the isolated component estimate. Total request time fell by
4.40–4.73%. All checks passed in E2 against D2. E1 against D1
failed both first-token checks, increasing the median by 5.97%
and 5.91% against a 5% maximum. The job completed in 19m18s.
Slurm accounting showed no other visible allocation on that host
during 12696. The last worker recovered the original D graph.

Keep D as the experimental control. Remove the helper and tests
from this branch. Their [tested source](https://github.com/n1024829/vllm-mi250/commit/ef4663d016e1ea0c0be7067c450ab613f8748fd2)
remains available. No change to serving, precision or defaults.
These are target-only measurements. They do not qualify the
production baseline or native MTP. Reaching 50 tokens/s would
require another 27.6 ms per token even from the fastest measured
median here.

### Investigating the first-token delay

Both prompts run the eager path before any one-row decode replay.
The D medians in 12680 varied between 0.7710 and 0.8065 s for English
and between 0.8910 and 0.9343 s for code across workers. The D medians
in 12696 are below those ranges. The measurements alone cannot
distinguish a worker effect from an interaction with the captured graph.

The [separate diagnostic](https://github.com/n1024829/vllm-mi250/issues/158#issuecomment-8155521661)
holds the worker fixed while rebuilding the graph for D and E. The
original failure stands regardless of that result.

**Follow-up on one MI210, job 12700.** The two workers used the same
source, runtime image and inputs as 12696. The rebuilt wheel had SHA256
`b9b4324e8c93ea693159c8f7985e97d23c97e9978997d4e3e46266e3ec549afb`.
Slurm recorded 15m14s and no overlapping visible allocation on that host.
The worker running D1, E1, E2, D2 held the model fixed and rebuilt the
decode graph at each change. A second worker ran E1, D1, D2, E2. Each
period used one warm-up followed by three 64-token requests per prompt.
The table reports median TTFT in milliseconds with the min–max range.
Changes compare E with D of the same index within the same worker.

| Worker | Pair | Prompt | D (ms) | E (ms) | TTFT change | Decode change |
|---|---|---|---:|---:|---:|---:|
| 1 | 1 | English | 788.5 (788.0–790.7) | 792.7 (789.7–793.0) | +0.53% | +7.73% |
| 1 | 1 | Code | 911.9 (910.6–913.8) | 914.8 (914.8–915.3) | +0.32% | +7.77% |
| 1 | 2 | English | 790.1 (789.4–790.3) | 790.3 (789.8–791.7) | +0.02% | +7.72% |
| 1 | 2 | Code | 911.6 (910.3–912.4) | 915.1 (914.5–915.7) | +0.39% | +7.73% |
| 2 | 1 | English | 775.1 (774.7–776.5) | 775.4 (775.0–776.5) | +0.04% | +7.75% |
| 2 | 1 | Code | 895.8 (895.5–897.6) | 896.5 (894.5–896.7) | +0.08% | +7.71% |
| 2 | 2 | English | 777.2 (775.5–777.7) | 778.1 (777.2–778.9) | +0.12% | +7.70% |
| 2 | 2 | Code | 895.8 (895.4–897.2) | 897.4 (895.7–898.6) | +0.18% | +7.71% |

For the full requests the paired TTFT changes ranged from +0.02% to +0.53%.
All eight paired differences were below 1% in magnitude. The size of
the original delay did not reproduce within either worker. The test
cannot determine what caused that earlier delay. Decode medians
were 19.515–19.533 tokens/s for D and 21.020–21.048 for E.

As a check, each period also included four one-token requests per prompt.
Discard the first of four and compare medians of the next three,
pairing E with D by worker, period index and prompt. Across eight pairs,
time to first token changed by -0.404% to +0.601%. Wall time through
the final stream event changed by -0.404% to +0.601% at the same rounding.
Thread CPU time changed by -0.387% to +0.587%. The graph body, head
and replay counts stayed fixed. All requests returned the expected
first ID and score.

Across the 24 measured requests per arm, D recorded 3,630 voluntary
and 55 involuntary thread context switches. E recorded 4,072 and 61.
The sampled CPU matched at entry and exit for every measured request.
These endpoint checks cannot rule out migration during a request.
Thread CPU time excludes time waiting off CPU. The stream interval
can include gaps between host submissions. Neither measures the
duration of the projection kernels alone.

Both workers reproduced the original state and history digests. The five
controls and refill passed. Each period verified 503 replays. Both workers
then rebuilt D and checked 125 replays against the original outputs.
Peak allocation was 60,523,028,480 bytes in every period.
Minimum sampled free memory was 4,271,898,624 bytes. These observations leave
the original rejection and D rollback unchanged.
