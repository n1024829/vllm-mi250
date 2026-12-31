# Mini full attention on one MI210 · 29–30 December 2026

**Take Q8 into a separate model-quality study for dense long histories.
Include explicit-FMA KQ16 for four readers sharing a long prefix.** In the
[matched comparison](#matched-schedules-on-30-december), Q8 cut diagnostic
component time by 42–57% against Q16 across the four long fixtures. KQ16
cut a further 16.8% with 8,192 shared pages but cost 21.0% more with private
pages. The one- and two-reader differences fell below 2%. Reject KQ32 for
this study. Keep Q16 as the reference.

Natural KQ16 failed exactness. The
[historical 79.39 / 50.05 ms result](2026-12-19-mini-readers.md) remains
a failed comparison. We cannot establish what caused that earlier failure.

This is synthetic, target-only component evidence for [#151](https://github.com/n1024829/vllm-mi250/issues/151).
No model load, speculation, serving or defaults changed. Teacher gap
(strictly below 0.02 nat), recurrent drift, model parity, capacity and
throughput remain unmeasured. Keep the existing deployment gates.

## What diverged

The [predeclared experiment](https://github.com/n1024829/vllm-mi250/issues/151#issuecomment-8145057786)
kept BF16 operands and probability casts, FP32 accumulation, the original
merger and exact checks. Q8 uses eight queries with the original grid.
KQ16 also changes row mapping and transposes the score product.
The reduced fixtures from [#146](2026-12-28-mini-reader.md) covered five
request shapes, two four-KV-head slices and original, replaced and restored
pages. The two primary passes produced identical stage comparisons.

* Q8 and explicit-FMA KQ16 matched Q16 bitwise, including partials, masses,
  merged outputs, LSE and gated BF16. Each pass checked 80 reduced comparisons
  including the control. Traced and plain outputs agreed. The independent
  dense FP64 checks passed. Poison, wrong-page, stale-result, cross-request,
  replay and restoration checks passed, including shrunk batches on schedule variants.
* Natural KQ16 agreed on Q/K/V, raw dot, bias and validity. The first
  divergence was the scaled score after adding bias. Q16 and Q8 round
  bias × log2(e) first, then fuse dot × scale into it. KQ16 rounds dot ×
  scale first and fuses bias × log2(e). Packed multiply and FMA operands in
  the assembly agree with this. Both score predictions were checked against
  the device using FP64 products and explicit FP32 rounding. Forcing Q8 to
  the opposite order reproduced the KQ16 partials and masses. Forcing KQ16
  to the Q16 order restored the reference. This isolates a contraction
  difference in this build. No threshold changed.
* Across the reduced captures 88,851 initial scores and 88,738 on page
  replacement changed. The rounded BF16 probabilities and unnormalised PV
  numerators stayed identical. Denominators changed 1,135 and 1,117 times,
  respectively. The final BF16 changed 13 and 14 times. The first such flip
  was C1 on replacement, second slice, token 7, local head 6, channel 24,
  from 0.01416015625 to 0.01409912109375. Maximum reduced BF16 error was
  0.000244140625.

First C1 capture, original map and first slice. Errors use changed entries
only with relative divisor max(abs(reference), 1e-6). Indices are zero-based
in tile, token, local head, key or channel order where applicable.

| Stage | First index | Reference → KQ16 | Absolute p50 / p99 / max | Relative p99 / max |
|---|---|---|---|---|
| Score | 0,0,0,2 | −0.052455958 → −0.052455969 | 2.98e-8 / 1.19e-7 / 2.38e-7 | 2.17e-6 / 1.55e-4 |
| Local max | 0,0,1 | 1.92839789 → 1.92839777 | 1.19e-7 / 2.38e-7 / 2.38e-7 | 3.78e-7 / 6.54e-7 |
| Probability | 0,0,0,7 | 0.077434406 → 0.077434413 | 2.98e-8 / 1.19e-7 / 3.58e-7 | 3.36e-7 / 3.80e-7 |
| Sum before division | 0,0,1 | 20.1807308 → 20.1807327 | 1.91e-6 / 4.63e-6 / 5.72e-6 | 2.65e-7 / 2.84e-7 |
| Partial | 0,0,1,0 | 0.15808803 → 0.15808801 | 7.45e-9 / 4.47e-8 / 1.19e-7 | 2.98e-7 / 3.48e-7 |
| Log2 mass | 0,0,1 | 6.26330376 → 6.26330423 | 4.77e-7 / 9.54e-7 / 9.54e-7 | 5.18e-7 / 6.54e-7 |
| Merged | 0,1,0 | 0.09474613 → 0.09474612 | 4.66e-9 / 2.98e-8 / 4.47e-8 | 6.09e-6 / 2.09e-4 |
| LSE | 0,1 | 4.96759510 → 4.96759558 | 4.77e-7 / 4.77e-7 / 4.77e-7 | 9.73e-8 / 9.74e-8 |

Natural KQ16 failed the partial comparison even when BF16 matched. Across
the [six gate shapes](../../tests/helpers/mini_reader_gate.py) in file order,
private C4 and shared C4 the BF16 mismatch counts were 2, 16, 2, 0, 0,
6, 6, 3 per pass. The largest absolute error was on short2, with
p50 / p99 / max of 1.43e-6 / 3.05e-5 / 3.05e-5 and relative p99 / max
of 0.0281 / 0.0303 there. The exact failures remain recorded.

## Initial diagnostic timings on 29 December

One allocation, two independent processes per comparison, separate compiler
caches. Synchronised device events after warm-up, 12 paired sets of five
graph replays per pass, alternating AB and BA. Values below are medians of
the four pass-by-order medians. Ranges span those medians. Times in ms are
reader alone / total including scratch preparation, merge and gating.
Control times are from the Q8 pair. Ratios use the direct paired measurements.
A screen requires at least nine wins per pass, at least 5% median saving
in both orders on both passes and separated ranges of order medians.

| Long shape | Q16 | Q8 | KQ16 | Explicit-FMA KQ16 |
|---|---:|---:|---:|---:|
| One | 2.702 / 3.312 | 1.871 / 2.483 | 1.501 / 2.121 | 1.501 / 2.115 |
| Two | 5.379 / 6.596 | 3.735 / 4.955 | 2.992 / 4.213 | 2.990 / 4.212 |
| Four private | 12.021 / 14.513 | 9.331 / 11.838 | 11.605 / 14.059 | 11.595 / 14.072 |
| Four shared | 12.018 / 14.513 | 9.323 / 11.819 | 11.574 / 14.074 | 11.543 / 14.039 |

| Total ratio range | One | Two | Four private | Four shared |
|---|---:|---:|---:|---:|
| Q8 / Q16 | .7493–.7502 | .7502–.7522 | .8145–.8183 | .8134–.8155 |
| KQ16 / Q16 | .6393–.6412 | .6382–.6406 | .9685–.9717 | .9650–.9756 |
| KQ16 / Q8 | .8512–.8531 | .8495–.8524 | 1.1822–1.1944 | 1.1849–1.1954 |
| Explicit / Q16 | .6385–.6401 | .6377–.6416 | .9669–.9736 | .9661–.9697 |
| Explicit / Q8 | .8529–.8543 | .8493–.8514 | 1.1825–1.1910 | 1.1813–1.1954 |

Every ratio above one lost all 24 pairs. Every ratio below one won all
24, but the four-reader KQ improvements over Q16 fell below 5%. Order
did not reverse any of those results. Explicit / natural KQ16 was within
0.9% of parity by order median. The common merge alone took 0.311–0.312
ms for one, 0.616 ms for two and 0.613–0.615 ms per slice for four,
plus 0.017 ms for the separate C4 gate. Scalar-fill graph medians ranged
from 11.1 to 16.4 µs, with no subtraction. ROCm reported using a system
memory queue ring for interception. All named reader binaries were verified.

The two scheduling passes retained exactness. C1/C2 started at 208 workgroups,
C4 at 2,048 per slice. Both C4 shapes repeat the two-reader burst twice.
Shared C4 aliases the first 8,192 pages across requests. Candidate / base
Q8 total ratios include all cases, with variants measured independently.

| Case | Clear only unwritten suffix | Double physical splits | Adjacent requests |
|---|---:|---:|---:|
| short1 | 1.294 | 1.011 | — |
| short2 | 1.749 | 1.000 | — |
| solo | .883 | .860 | — |
| burst | .882 | .854 | — |
| padded | .988 | .842 | — |
| late | .881 | .853 | — |
| private4 | .900 | — | .808 |
| shared4 | .901 | — | .626 |

Doubling splits gave 2.135 and 4.233 ms on solo and burst, close to the
original-grid explicit KQ16. Adjacency gave 9.547 and 7.390 ms on private
and shared C4. Both gains held in all 24 pairs per case. Private C4 also
improved, so shared-page reuse alone cannot explain this. Reject unconditional
suffix clearing on short histories. Peak allocated during timing was 1.49,
2.97 and 5.12 GB for one, two and four. Validation with extra copies peaked
at 7.35 GB. Reused partial scratch including masses was at most 814,173,696
bytes per slice.

For the two exact comparisons below, each cell gives baseline-first /
candidate-first medians of total candidate time divided by baseline time.
The last column spans individual ratios in both passes.

| Baseline → candidate | Shape | Pass 1 | Pass 2 | All 24 |
|---|---|---:|---:|---:|
| Q16 → Q8 | One | .7493 / .7494 | .7495 / .7502 | .7480–.7523 |
| Q16 → Q8 | Two | .7515 / .7522 | .7512 / .7502 | .7483–.7544 |
| Q16 → Q8 | Four private | .8183 / .8156 | .8157 / .8145 | .8103–.8218 |
| Q16 → Q8 | Four shared | .8155 / .8148 | .8139 / .8134 | .8095–.8220 |
| Q8 → explicit KQ16 | One | .8543 / .8537 | .8529 / .8533 | .8482–.8590 |
| Q8 → explicit KQ16 | Two | .8503 / .8493 | .8496 / .8514 | .8462–.8556 |
| Q8 → explicit KQ16 | Four private | 1.1825 / 1.1862 | 1.1910 / 1.1886 | 1.1672–1.2080 |
| Q8 → explicit KQ16 | Four shared | 1.1813 / 1.1880 | 1.1954 / 1.1896 | 1.1728–1.2048 |

## Compiler and dispatch

Job 12706 at 0b1c73f failed after 69 s. The trace guard compared compiler
aliases that were renumbered between builds. Resolving each dot's layout
preserves the guard and accepts both saved pairs. Job 12804 at
`98b99c3ca7f5f718b864f6d5222d5cdf673a1269` completed in 336 s on 29 December
(405 GPU seconds cumulative). Default buffer lowering passed the reduced
Q16/Q8 retry but used 221/173 VGPRs and spilled 71/2 SGPRs respectively.
The Q8 device IR marked pointers as fitting in 32 bits. Reproducing those
attributes offline also gave 173 VGPRs and two spills. All timed arms and
their common merge used the opt-in global-memory build below. The default
compiler configuration has no performance result here.

| Timed reader | BF16 MFMA × static count | VGPR / SGPR / SGPR spills | Global dwordx4 loads / stores | HSACO SHA-256 prefix, 24 / 12 heads |
|---|---|---|---|---|
| Q16 | 32×32×8 × 48 | 205 / 100 / 23 | 12 / 8 | 509184da652b / 509184da652b |
| Q8 | 16×16×16 × 48 | 126 / 86 / 0 | 10 / 4 | a37101d2adae / d598d9ede05a |
| KQ16 | 16×16×16 × 32 | 128 / 61 / 0 | 10 / 4 | 697f00868a33 / e59922b4b0ec |
| Explicit KQ16 | 16×16×16 × 32 | 128 / 68 / 0 | 10 / 4 | da3a93e584cc / 9e8c71206e8f |

Four wave64s per workgroup, one stage, FP fusion enabled, score layout
[4,1], PV [2,2], 16 KiB LDS, zero VGPR spills and zero fixed private
scratch in the timed readers. The laptop used a different Triton build
and reported 235/140/128 VGPRs on aligned Q16/Q8/KQ16. The Linux global
build matches its own offline predictions. KQ16's small-width win cannot
be attributed to fewer VGPRs than Q8 here. Instrumented builds use more
registers. Only uninstrumented readers were timed. All 32 distinct saved
code objects passed digest checks. No fallback was used.

## Reproduce

Use the tested commit, one Slurm MI210 with four CPUs, the pinned image and
a private installation of the wheel built from that commit. Preserve the
checkout on PYTHONPATH for scripts and test helpers. The device was gfx90a
with 104 CUs and 68,702,699,520 bytes. HIP 7.16.26385, torch 2.13.0+rocm10.1.0,
Triton 3.8.0+git669b31ac.rocm10.1.0, vLLM 0.35.0+rocm101.

- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`
- SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Plugin wheel SHA-256 `0b37eba8d40cd74dccecf516b5934dd86a6dac4d38afd479d1adea4174f6d67d` with SOURCE_DATE_EPOCH=1798416000
- Installed site `ca790135b0d66d3f923f9bf51a19f617809d338e29ca880afbc244c9bfee45b7`

In a full clone stage the archived file with the following command and
mount the result in the private job as INPUTS. The probe verifies its
digest and compares the syntax trees to the installed parity kernels.

~~~bash
git show 9aefc3d0e7c9b8ec497bd8c2406138d0fb639452:plugin/profiles/mini_parity/ops/attention.py > "$INPUTS/attention.py"
~~~

Inside the allocation use a fresh OUT and private caches. Each invocation
emits per-stage deltas, identities and paired samples to its own JSONL file.

~~~bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_CDNA2_ENABLE=0
probe() {
    label=$1
    shift
    TRITON_CACHE_DIR="$OUT/cache-$label" python -m scripts.mini_reader_device \
        "$INPUTS" "$OUT/code-$label" "$@" > "$OUT/$label.jsonl"
}
export AMDGCN_USE_BUFFER_OPS=1
probe original-small --stage small --arms control q8
export AMDGCN_USE_BUFFER_OPS=0
probe primary1 --stage diagnostic
probe primary2 --stage diagnostic
~~~

Verify matching per-case output digests before the schedule comparison.
Explicit KQ16 did not beat Q8 by the declared margin on all four long
shapes, so repeat with `probe schedule1 --stage diagnostic --schedule q8`
and `probe schedule2 --stage diagnostic --schedule q8`. Roll back by discarding
the process, graph, private cache and scratch and replaying Q16.

## Matched schedules on 30 December

[Job 12895 plan](https://github.com/n1024829/vllm-mi250/issues/151#issuecomment-8199967292)
at [41abf57](https://github.com/n1024829/vllm-mi250/tree/41abf57d487ce024c35cb47fe97250b8d0bf1239).
Slurm recorded COMPLETED 0:0 in 393 s, bringing study use to 798 GPU
seconds (13.30 minutes) including the failed first job. Same MI210, image,
wheel, installed site, compiler settings and timing protocol as 12804.
Run the reproduction setup above on this revision using a new OUT, then

~~~bash
export AMDGCN_USE_BUFFER_OPS=0
for study in schedule mfma; do
    probe "${study}1" --stage diagnostic --matched "$study"
    probe "${study}2" --stage diagnostic --matched "$study"
done
~~~

Both comparisons completed two clean passes. The matched KQ arms explicitly
round the bias term first. All eight shapes matched Q16 bitwise, including
the partial and mass comparisons, both C4 slices, padding, graph replay,
remap, shrink and rollback checks. The eight final output hashes matched
the original 12804 controls in all four processes. Reduced trace deltas,
generated code records and per-slice results repeated within each pair
of passes. Timing covered only the four dense long shapes.

All candidates below clear only the unwritten suffix. One and two readers
use 416 workgroups. Four readers use adjacent requests and 2,048 groups
per slice. Q16 retains its original grid and full clear. Each cell gives
reader / total component ms using the same median method as above. Q16
is from the Q8 pair. Each candidate is from its direct Q16 comparison,
with KQ32 in the separate MFMA experiment.

| Long shape | Q16 | Q8 | Explicit KQ16 | Explicit KQ32 |
|---|---:|---:|---:|---:|
| One | 2.705 / 3.311 | 1.528 / 1.843 | 1.525 / 1.842 | 1.866 / 2.186 |
| Two | 5.388 / 6.595 | 3.035 / 3.656 | 2.956 / 3.598 | 3.580 / 4.229 |
| Four private | 12.020 / 14.519 | 7.079 / 8.445 | 8.794 / 10.201 | 7.515 / 8.855 |
| Four shared | 12.021 / 14.521 | 5.038 / 6.272 | 3.965 / 5.243 | 4.680 / 5.954 |

Total candidate-to-baseline ratios follow. Each pass gives baseline-first
/ candidate-first medians. Ranges span all individual paired ratios.
Each displayed candidate beat Q16 in 24/24 pairs per shape.

| Baseline → candidate | Shape | Pass 1 | Pass 2 | All 24 |
|---|---|---:|---:|---:|
| Q16 → Q8 | One | .5573 / .5562 | .5571 / .5565 | .5547–.5591 |
| Q16 → Q8 | Two | .5542 / .5543 | .5541 / .5558 | .5522–.5570 |
| Q16 → Q8 | Four private | .5823 / .5816 | .5816 / .5816 | .5790–.5838 |
| Q16 → Q8 | Four shared | .4311 / .4326 | .4314 / .4332 | .4309–.4349 |
| Q8 → KQ16 | One | 1.0017 / .9932 | 1.0007 / .9951 | .9919–1.0098 |
| Q8 → KQ16 | Two | .9819 / .9822 | .9817 / .9831 | .9734–.9922 |
| Q8 → KQ16 | Four private | 1.2093 / 1.2118 | 1.2101 / 1.2092 | 1.1987–1.2197 |
| Q8 → KQ16 | Four shared | .8332 / .8313 | .8347 / .8312 | .8252–.8402 |
| KQ16 → KQ32 | One | 1.1900 / 1.1822 | 1.1895 / 1.1867 | 1.1769–1.2008 |
| KQ16 → KQ32 | Two | 1.1793 / 1.1743 | 1.1730 / 1.1748 | 1.1679–1.1820 |
| KQ16 → KQ32 | Four private | .8681 / .8673 | .8700 / .8670 | .8604–.8726 |
| KQ16 → KQ32 | Four shared | 1.1314 / 1.1251 | 1.1331 / 1.1325 | 1.1106–1.1457 |

- **Q8** is the simpler general candidate. Doubling physical splits
  removed most of KQ16's original advantage at one and two readers.
  The one-reader ordering reversed with launch order. KQ16 won all two-reader
  pairs but saved only 1.8%. Selective clearing alone on the matched Q8
  grids saved 12–15% across these dense cases. Retain the short-history
  rejection above.
- **Explicit KQ16** won all 24 shared four-reader pairs against Q8 and
  lost all 24 private pairs. The shared saving ranged from 1.00 to 1.10 ms,
  the private penalty from 1.68 to 1.85 ms. This supports investigating
  the shared case only. The endpoints establish neither a crossover
  threshold nor a cache-hit mechanism. Natural KQ16 stays rejected for
  exact use and remains a numerical control.
- **KQ32** beat KQ16 only on private C4, where Q8 had a lower measured
  time in the separate schedule experiment. KQ32 and Q8 were not directly
  paired. KQ32 showed no reason to carry a third candidate forward.
  Reducing the adjacent C4 grid from 2,048 to 416 groups cost Q8 2.6%
  private and 6.6% shared. It saved KQ16 1.1% private and cost 7.0%
  shared. Retire that grid and KQ32 from the active probe. Use the pinned
  job revision above to reproduce both. A CPU comparison after removal
  verified identical arguments and grids on 96 retained reader launches.
  The generated kernel sources, clear and merge code are unchanged.
  All GPU timings refer to the pinned revisions before removal.

Merge medians were 0.311–0.313 ms for one, 0.616–0.617 ms for two and
0.613–0.615 ms per C4 slice. The C4 gate took 0.016–0.018 ms. Scalar-fill
medians ranged from 8.1 to 17.5 µs. Peak allocation during timing was 1.49,
2.97 and 5.12 GB respectively, with 7.35 GB during validation.

All 29 distinct code objects passed SHA-256 verification. Timed HSACO
prefixes for 24 heads / 12 heads with adjacency in the schedule experiment
were Q8 `6c077e126040` / `39c244facc21` and KQ16 `5cdc80356284` /
`7ea47e9d425c` with Q16 `7b33b86b2c97`. The MFMA experiment used KQ16
`aa85e2adf8df` / `d8fe123dae78`, KQ32 `bd3d95bcb847` / `d51b1073f517`
and Q16 `79d218f16d93`. Q8 and KQ16 retained the register counts and
wave layouts above. KQ32 used 24 BF16 32×32×8 instructions, PV [1,4],
150 VGPRs and 68 SGPRs versus KQ16's 128 and 68. Both had zero spills,
16 KiB LDS, wave64 and ten global dwordx4 loads and four such stores.
Fewer static MFMA instructions did not predict lower elapsed time.

**Boundary for the next study.** The cheapest transfer check is to replay
the two finalists on a small set of held-out, model-derived page maps and
operands before any larger [ADR 0002](../decisions/0002-numerical-qualification.md)
evaluation. Budget roughly 3–6 GPU minutes for two paired passes once
fixtures exist. The synthetic shared case suggests about 1 ms per component
is at stake in choosing KQ16 over Q8. Partial sharing, short or sparse
queries, default compiler lowering and real model errors could change the
decision. Revert to Q16 and discard private scratch and graphs on any
unexplained difference. No production dispatch rule follows from these data.
