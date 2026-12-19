# Mini decode with one or four readers

**Four readers sharing a cached 256K prefix are the first performance priority.** Keep a one-reader control. The [fresh prefill study](MINI-CHUNKS.md) follows with a 3,000 tokens/s target and 5,000 stretch at 1K–4K. No serving defaults have changed. A device session requires separate authorisation.

## What the MI210 delivered

The [reducer](scripts/mi210/reader_history.py) verifies the December closeout and all 14 compact sidecars before reading the two greedy packed starts and the separate long diagnostic. All rates below are output tokens/s. Per-reader decode excludes the first token. Aggregate includes startup of each request and the final drain of each cohort, so multiplying a per-reader median by four gives a different number.

| Workload | Per reader, 1 → 4 | Aggregate, 1 → 4 | TTFT seconds, 1 → 4 | Elapsed seconds, 1 → 4 |
|---|---:|---:|---:|---:|
| 256K cached, changed 32, forced 256 | 40.61 → 16.47 | 36.79 → 57.98 | 0.677 → 1.642 | 6.98 → 17.39 |
| 4K window, applications | 77.81 → 46.54 | 58.56 → 128.30 | 0.300 → 0.321 | 1.25 → 2.04 |
| 4K window, fresh 1,024, forced 256 | 72.91 → 39.28 | 61.80 → 127.20 | 0.708 → 0.934 | 4.18 → 7.46 |

The long run used target temperature 1 and seven greedy draft proposals. All ten changed turns got 262,144 hits. Four-reader individual decode ranged from 14.99 to 19.24. The two C4 cohort medians were 15.84 and 17.07. C1 used different suffixes, with just two samples. These are diagnostic medians across requests and two aggregate observations per load. They cannot isolate the concurrency penalty or qualify sustained service. The 463.86 s cold retrieval belongs to a separate phase.

Short results are medians of four seed/start summaries at greedy target settings. In the refill interval four requests were in flight for over 99.9% of the time, yet all four were simultaneously decoding for only 62.1% on applications and 58.8% on fixed requests. This leaves open admission, prefill and service interactions. It does not establish GPU idle time. See [load controls](MINI-LOAD.md) for workload details.

## Why test full attention first

Under the [parity implementation](plugin/profiles/mini_parity/ops/attention.py), a 262,928-token window with 8,217 pages gives 4,109 logical key tiles. Eight full visits with 8 KV heads, 128 dimensions and BF16 K and V imply 8 GiB of distinct shared prefix data. Four independent readers address 32 GiB per full verification step before cache reuse. Neither number measures HBM traffic. The other 40 visits use sliding attention.

The FP32 output and mass buffers per full visit grow from 388 MiB for eight query rows to 1,553 MiB for 32. At the existing 1 GiB limit C4 takes two four-KV-head launches per visit, with 128 physical splits per head and request. C1 fits one eight-head launch. Confirm those paths on the actual graph. Each experiment changes one factor in a [private derived wheel](scripts/mi210/reader_sites.py) with the original headroom and shared draft-tail repairs.

| Experiment | Hypothesis and CPU evidence | Decision on hardware |
|---|---|---|
| `control` | Named reader kernel with the baseline arithmetic. Eight full launches at C1, 16 at C4 expected. | Run first. Verify graph shapes, dispatch, clock joins, memory and the share of time in readers, merge, experts and fills. |
| `q8` | Eight query rows fit each verification lane. Halving the 16-row query tile cuts static MFMA instructions from 48 to 40. Generic occupancy estimate rises from 1 to 2. Aligned stays at 2. | First candidate when full reader dominates and register spills are absent on device. Check actual register use, per-reader speed and output parity. |
| `mfma16` | Keep 16 query rows. Specialize the actual query and bias strides and use 16×16 BF16 MFMA. Static MFMA instructions increase from 48 to 64. | Keep as the spill-free reference for the [device comparison](#reader-instruction-and-spill-comparison). |
| `kq16` | Eight queries per tile. Group rows by head and form scores as (K × Qᵀ)ᵀ. With 16×16 MFMA, the reader issues 32 static MFMA instructions and uses 128 VGPRs in the aligned case. | Screen first if full attention dominates and the control spills. Verify the occupancy estimate on hardware. |
| `kq32` | Same tile, addressing and score product as `kq16`. With 32×32 MFMA, the count falls to 24 and aligned VGPR use rises to 150. | Compare component time and parity with `kq16`. Larger instructions can do more work per wave. |
| `adjacent` | Schedule neighbouring requests for the same head and split. At C4 the x-fastest grid distance falls from 512 programs to one. All 2,048 assignments per group are preserved. Each owner still reads its own page table. | Test if full reads remain expensive. Actual execution order and cache locality are unknown. |
| `empty` | Skip clearing FP32 output partials. Keep the negative-infinity mass fill and positive-weight load mask. CPU poison replay passed. Removes about 3.01 / 12.04 GiB of logical clears per verification at C1 / C4. | Move up if fills matter. Verify device parity including private pages, padding and slot reuse. |
| `wide` | At 24 and 32 verifier rows use 64 output columns for packed NVFP4 W13 and W2. Both compiled instruction streams match the earlier real-weight replay. | Prefer if experts dominate. Require 88 marked launches at C4 and original packed kernels at C1. |

Only full target split attention at eight query tokens per owner, 1–4 active lanes and at least 4,096 tiles can select the reader changes. Shrinking from four users can pass through intermediate widths. No independent two-user benchmark is scheduled. Sliding, draft, larger query, short-table and unsupported shapes keep the original reader.

**Sizing example.** Reaching 25 tokens/s per reader from 16.47 would require 34.1% less decode time. A component made twice as fast would need to account for 68.3% of the original time to deliver that alone. This is a planning example. No candidate has measured device gains yet.

## Reproduce offline

Use a fresh ignored work directory and the exact December controller matching the cached load sites. The [eight-build package](runs/mini-reader-mfma/HANDOFF.md) uses `aa274c5` with the updated reader scripts and [stride specialization](scripts/mini_reader.py). The [six-build package](runs/mini-reader-spills/HANDOFF.md) predates the two KQ candidates. Use the same verified package for both control and candidate. If other controller work is in progress, use that clean source combination or rebuild and requalify the parent sites. Keep stale-site checks enabled.

```powershell
$prior = 'runs/decision-audit-20261218T183609Z/cpu'
$work = 'runs/<fresh-reader-directory>'
$py = '.venv/Scripts/python.exe'
New-Item -ItemType Directory -Path $work
& $py -B -m scripts.mi210.reader_history runs/mi210-combined "$work/history.json"
& $py -B -m scripts.mi210.reader_sites "$prior/sites" "$work/readers"
wsl.exe -d Ubuntu -- bash scripts/reader-offline.sh "$work/readers" "$work/final"
wsl.exe -d Ubuntu -- bash scripts/reader-offline.sh "$work/readers" "$work/analytical" boundary
& $py -B -m scripts.mi210.reader_package freeze $work "$work/package" --prior $prior
& $py -B -m pytest --tier cpu -q tests/tiers/cpu/test_shared_readers.py
```

The compiler and interpreter use cached Triton 3.9.0 with device visibility disabled. The 24 gfx90a wave64 objects cover generic and aligned readers, both merges and both wide projections. The KQ checks include 24-head C1 and 12-head C4 partials. All passed the vector spill and scratch checks. The [interpreter](scripts/reader_offline.py) uses the existing BF16 adapters and fixed FP32 dot order. It compares partials, masses, raw and gated outputs on small paged fixtures, including unrelated tables, an empty lane, 67 reduction tiles and NaN poison.

The [independent boundary check](scripts/reader_boundary.py) uses 8,192 shared pages in reverse physical order followed by different private pages for each reader. It verified 4,055,040 FP32 output entries and their tile masses against analytical means at one and four readers across all eight builds. This samples one KV head and one of 128 splits, spanning 33 tiles from key zero through the first private tile. Actual MFMA accumulation, cache traffic and long device execution remain unverified.

Use [extract_archive](scripts/mini_study_package.py) with the independently recorded archive digest and filename `mini-readers.zip`. Keep inputs and outputs outside the clean extraction. From its root use `python -B -m scripts.mi210.reader_package dry "$inputs" "$out" --manifest "$manifest" --arm control --order 0`. Synthetic receipts test validation and slot reuse. They cannot enter the speed comparison.

## Reader instruction and spill comparison

| 32-token pages | Static MFMA | Scalar spills | VGPRs | Compiler occupancy estimate |
|---|---:|---:|---:|---:|
| `control` | 48 | 326 / 23 | 268 / 235 | 1 / 2 |
| `q8` | 40 | 210 / 17 | 255 / 225 | 2 / 2 |
| `mfma16` | 64 | 0 / 0 | 157 / 144 | 3 / 3 |
| `kq16` | 32 | 0 / 0 | 160 / 128 | 3 / 4 |
| `kq32` | 24 | 0 / 0 | 154 / 150 | 3 / 3 |

Pairs show generic / aligned dynamic strides. The aligned build marks remaining K, V and partial tensor strides as multiples of 16. All three spill-free readers specialize the query and bias strides. KQ also specializes K and FP32 output strides. The four-wave grid, physical splits and ordered 64-key partials stay fixed. For eight-query verification the KQ readers halve the padded query tile. Both C1 and C4 compiled to the counts shown above. A 32×32×8 instruction covers twice the multiply-adds of a 16×16×16 instruction, so compare measured time and power alongside instruction counts.

1. Run R2 first. If the full reader dominates and the control spills, screen `kq16` then `kq32` against `mfma16` on the pinned runtime. Check both graph widths, private tails, empty lanes and the second four-KV-head slice. Require matching FP32 partials, log masses, raw and gated outputs before timing. Investigate any device rounding difference.
2. Retain the actual code objects, launch parameters, hashes and disassembly. Require four waves, the expected BF16 MFMA shape, fewer static MFMA instructions than the spill-free reference, zero scalar and vector spills and zero private scratch. Reconcile any count change with the offline table before proceeding. Measure reader time, occupancy and HBM traffic separately. If neither KQ reader passes, retain `mfma16` as a separate candidate.
3. Choose one passing candidate by reader time and pass its name as `arm` to the supervised entry for R3. Match the packed BF16 KV `control` using the same eight-build manifest. Confirm the selected symbol (`_reader_kq16`, `_reader_kq32` or `_reader_mfma16`) appears eight times at C1 and 16 at C4, only on eligible full layers. Apply the stream, cache, graph, retrieval and performance rules below.

## Smallest useful paid experiment

1. Require a new authorised supervisor, the pinned stock image and runtime Triton 3.8.0+git669b31ac.rocm10.1.0, verified weights and draft, private input digest, immutable checkout and a fresh output path. Use the [existing mount convention](MINI-LOAD.md) and [supervised entry](scripts/mi210/reader_study.py) with `inputs, out, manifest=manifest, end=end, arm="control", order=0`. The supervisor owns shutdown. Each start requires 165 minutes available plus the protected 75 minutes and external overhead. A pair needs up to 405 minutes before overhead. Reassess remaining time before each start. Four full ceilings plus reserve need 735 minutes. Never assume the reverse pair fits a single booking.
2. Require admission, recovery, shrinking graph replay, 16K smoke, one cold fill, scored retrieval hits 0 / 262,144 / 262,144 / 262,624 and the warm 512 suffix. Keep the 4,096 scheduler budget, 16,384 retention, packed BF16 KV and target temperature 1. Run the same four 32-token suffixes singly and together at each of two seeds, reversing load order between seeds. Force 256 outputs. Time 16 further turns in groups of four and the same 16 with immediate refill. The refill window excludes ramp and final drain. Both are finite tests.
3. Profile only after timing, on the fifth pure verification in a new C1 and C4 phase. Require both graph launches, replay ownership, kernel counts and full hits. Audit all 58 long lookups including 53 changed-turn admissions. Report queue, admission-to-first-token, TTFT, elapsed, decode, accepted positions, emitted tokens per step, aggregate, refill overlap and peak HBM. The host clock starts immediately before HTTP submission after request encoding. Kernel sums can overlap. Inspect interval unions and gaps. Keep observer costs in mind.
4. Stop for any miss, clipped lane, mismatched stream, trace gap, wrong dispatch, retrieval or memory failure. From the verified extraction run `python -B -m scripts.mi210.reader_package review "$inputs" "$summary" --manifest "$manifest" --runs "$control0"`. Append one selected candidate directory at order 0. Require prompt, seed and complete output agreement between builds. A sampled divergence needs separate investigation before drawing speed conclusions.
5. Proposed screen for a reverse pair requires at least 5% higher median paired C4 decode and refill throughput, at most 5% loss of decode or aggregate and at most 5% higher median paired TTFT or elapsed at each load and queue mode. For a passing pair append candidate then control at order 1, reversing both the load and queue order. Both pairs must pass independently. Require clean uninstrumented confirmation, independent accuracy and sustained service checks before changing a default. No win leaves the incumbent in place.

Keep wave64 and direct-four deferred until stable controls identify a bottleneck they can address. The old wave64 reversal precludes a router promotion. The four-proposal short build needs a distinct control and long graph and headroom validation before long use. Keep the [sampler repeat and 768-token isolation](MINI-CHUNKS.md) separate. Mixed KV stays deferred until other development finishes.
