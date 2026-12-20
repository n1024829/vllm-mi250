# Mini decode at 256K

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**The production plan uses two independent chats per MI250 die.** The [single MI210 run](PROBABILISTIC-DSPARK-SERVING.md#one-final-mi210-check-for-one-replica) covers one and two active users. The older four-reader protocol below documents the earlier shared-prefix experiment.

## Shared KV tiles for two or four readers

The [experimental reader](scripts/mini_prefix_kernel.py) targets concurrent requests for the same long document. The [builder](scripts/mini_prefix_reader.py) creates a separate diagnostic wheel from a packed BF16 parent. It leaves the independent-chat replica and its startup comparison unchanged.

Each program handles one KV head and one physical split for the whole group. It checks **both 32-token physical page IDs for every reader** before loading a complete 64-token history tile once. Each query retains its own sheared bias, softmax, FP32 partial and log mass. The original merge still visits logical tiles in order. After the first mismatch in a split, the program finishes that split separately for each owner, starting at the mismatching tile. This also covers partial tiles and causal tails. An empty lane disables sharing. No page identities survive a graph replay.

The candidate requires full target attention, BF16, a table covering at least 4,096 tiles, eight reserved rows per request, two or four requests, three query heads per KV head and 128 dimensions. Other shapes, sliding layers and draft attention retain the parent launch. A four-reader group requires agreement across all four. Independent histories can cost more because their private reads run sequentially within a program.

| 262,144 shared tokens plus one private tile per reader, one KV head | Two readers | Four readers |
|---|---:|---:|
| Independent logical KV tile reads, calculated | 8,194 | 16,388 |
| Grouped logical KV tile reads, counted in the interpreter | 4,098 | 4,100 |
| Physical splits checked | 13 | 128 |
| FP32 partial output values checked | 25,171,968 | 50,343,936 |
| Offline gfx90a VGPRs per thread | 186 | 202 |
| Shared memory per program | 16 KiB | 32 KiB |

The offline compilation used Triton 3.9.0, eight wave64 waves, BF16 16×16 MFMA and the interleaved cache strides. Both objects had zero scalar spills, vector spills and scratch. The interpreter comparison checks partials, log masses, raw outputs, log-sum-exp and gated BF16 output bit for bit against the parent. It covers either page disagreeing, private histories, empty and ragged lanes, fully masked scores, different bias origins, the second C4 head slice and poisoned padding. The 256K check uses shuffled pages, uniform scores and distinct private tails to check every split for one KV head against analytical values.

To reproduce with an existing padded parent from the [reader builds](#reproduce-offline), choose fresh output directories.

```powershell
$parent = 'runs/shared-probability/verified/readers/padded'
$out = 'runs/mini-prefix-new'
& .venv/Scripts/python.exe -B -m scripts.mini_prefix_reader $parent $out
wsl.exe -d Ubuntu -- bash scripts/mini-prefix-offline.sh $out "$out/final"
& .venv/Scripts/python.exe -B -m pytest --tier cpu -q tests/tiers/cpu/test_shared_readers.py
```

All 20 differential cases matched. The full-length checks also verified merged FP32 outputs and log-sum-exp within relative tolerance 1e-6 and the rounded BF16 gated result exactly. The CPU tier passed 1,732 tests on the first run. The Git fixture passed separately in a fresh temporary repository, and three skipped Nano cases passed with cached CPU PyTorch.

The interpreter restores BF16 values and fixes FP32 dot order. Logical load counts do not establish HBM savings or throughput. Before use, compare the parent, `q8local` and this candidate on identical frozen pages on the pinned device runtime. Check exact partials and outputs, graph replay after page replacement, actual spills, attention time and HBM traffic at both widths. Include disjoint histories to measure the fallback cost.

## What could improve solo decode

The qualification used temperature 1 and greedy drafting. Short application requests reached 65.93 tokens/s and warm 256K requests reached 40.43. They used different prompts and stopping rules. The long run emitted slightly more tokens per verification step (2.73 versus 2.60). Dividing those pooled counts by median rates suggests roughly 67 ms per long step and 39 ms per short step. These are estimates.

The solo trace sampled one step. Full attention took 21.10 of 71.33 ms of summed kernel time (29.6%). The merge across attention types took another 3.06 ms. The estimates hold acceptance and all other costs fixed.

| Change in isolation | Projected warm solo tokens/s |
|---|---:|
| Fuse the W13 activation if the 4K saving of about 2.2–2.7 ms per step carries over | 41.8–42.1 |
| Reduce full attention time by 20% | 43.0 |
| Reduce full attention time by 30% | 44.4 |
| Reduce full attention time by 50% | 47.5 |

The W13 estimate uses the difference in approximate step times for the fixed and application workloads across both orders of the 4K greedy comparison. The reader estimate uses `40.43 / (1 - 0.296 × fraction_saved)`. Neither assumes a sampler improvement. The rejected KQ16 variant reached 12.93 ms in its solo reader trace but changed outputs.

The [CPU replay](scripts/reader_offline.py) checks two private histories with both 8+8 and 8+1 live verification rows. The [256K check](scripts/reader_boundary.py) uses disjoint page tables and 42- and 40-token suffixes. It inspects 33 logical tiles on one physical split per head with an analytical answer. These checks cover indexing and arithmetic within the interpreter. The `q8local` reader retains the original score multiplication order and compiled without register spills using offline Triton 3.9.0. The [final MI210 startup check](PROBABILISTIC-DSPARK-SERVING.md#one-final-mi210-check-for-one-replica) requires exact reader output and at least 5% lower median paired attention time at both widths before using it with fused W13 and probabilistic drafting.

## Updated assessment · 19 December

All three MI210 runs used a shared BF16 prefix, seven greedy proposals, target temperature 1, 32-token turns and 256 capped outputs. Rates are tokens/s.

| Device evidence | Solo decode | Four readers, decode each | Four readers, aggregate |
|---|---:|---:|---:|
| 18 December diagnostic | 40.61 | 16.47 | 57.98 |
| 18–19 December matched prompts | 41.18 | 17.16 | 58.73 |
| 19 December qualification | 40.43 | 16.22 | 57.79 |

The matched run used the same prompts and seeds at both loads. Its slowest four-reader request decoded at 15.66. Immediate refill on a separate set reached 17.30 per reader and 60.63 aggregate, with the slowest at 10.60. Scheduling alone did little for individual speed.

The [profile](scripts/mi210/reader_report.py) samples the fifth pure verification step at each load. Full attention rose from 21.10 to 79.39 ms while summed GPU work rose from 71.33 to 162.79 ms. That makes the full reader **48.8% of four-user GPU time and 63.7% of the increase**. The separate merges across attention types used 10.89 ms, packed experts 19.07 ms and fills 0.60 ms. Direct HBM traffic is unknown.

### Conditional estimates

For a fractional reader time saving `r`, use `baseline / (1 - 0.488 × r)`. Hold tokens per step and other costs fixed. For aggregate, apply that time reduction to the qualification group's estimated duration after its 1.62 s first token. The range uses two observed baseline medians. It is not a confidence interval. Calculation.

| Reader time saved | Decode per user | Aggregate from qualification |
|---|---:|---:|
| None | 16.22–17.16 | 57.79 |
| 20% | 17.97–19.02 | 63.41 |
| 30% | 19.00–20.10 | 66.65 |
| 50% | 21.45–22.69 | 74.23 |
| 75% | 25.57–27.06 | 86.55 |

Reaching 20 tokens/s per reader takes a 29–39% reduction in full-reader time alone. Reaching 25 takes 64–72%. The rejected KQ16 trace recorded 50.05 ms on different outputs. A correct reader matching that time would imply about 20–21 per reader. The transposed versions changed numerical results and are excluded.

The [paired 4K screen](PROBABILISTIC-DSPARK-SERVING.md#what-the-comparison-showed) showed a 5.6% difference between aggregate medians with different output lengths. If that relative gain carried over to individual long decode, the 30% row would become about 20–21 per reader. Budget no sampler gain until measured. The later 53.96 per reader at 4K was unpaired.

### Earlier four-reader test plan

The final two-chat run replaces this proposed experiment. The steps below document the shared-prefix study only.

1. Test the original reader, Q8 and the two new BF16 variants on identical frozen pages before a cold fill. Check partials, masses, gated outputs, private tails, actual register spills and elapsed time. The older device probe matched Q8 and MFMA16 separately. The combinations need their own device check.
2. Compare the fastest correct reader against a fresh BF16 control at the same sampling settings. Require full hits and graph replay. Match verification work and compare the slowest reader as well as medians. Run the [probabilistic pair](PROBABILISTIC-DSPARK-SERVING.md#four-readers-at-256k) separately to isolate changes in acceptance.
3. Revisit [frozen-prefix compression](MINI-KV.md#compressing-a-frozen-prefix) after validating retrieval. Shared BF16 reads and compression can both save memory traffic. Do not add their projected gains.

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

### Additional BF16 candidates

The [reader builder](scripts/mi210/reader_sites.py) adds two variants to the eight historical ones. `q8adjacent` runs eight query positions and places requests for the same head and split next to each other. `q8local` also uses 16×16 MFMA and specialises query, bias, key and output strides. Both keep the original Q × Kᵀ order and follow each reader's page table. Neither assumes identical pages.

In the offline gfx90a compilation, the generic and aligned q8adjacent readers reported 204 and 16 scalar spills. All four q8local builds for 12 and 24 query heads reported 155 vector registers, zero spills, zero scratch and 48 static MFMA instructions. The earlier version specialised only the query and bias strides and still spilled. Recheck the binaries on the pinned runtime. Register counts do not predict speed.

## Reproduce offline

For the new variants build a fresh packed parent with the [BF16 staging commands](PROBABILISTIC-DSPARK-SERVING.md#four-readers-at-256k), then run `python -m scripts.mini_load_sites "$builds" --create`. Pass that directory as the first argument to `reader_sites` below and run both offline checks. The older eight-build package and its cached load sites need the matching historical controller. The package freeze step needs a separately requalified load study with matching parent and compiler receipts.

```powershell
$builds = 'staging/mini-shared-256k'
$work = 'runs/<fresh-reader-directory>'
$py = '.venv/Scripts/python.exe'
New-Item -ItemType Directory -Path $work
& $py -B -m scripts.mi210.reader_history runs/mi210-combined "$work/history.json"
& $py -B -m scripts.mi210.reader_sites "$builds" "$work/readers"
wsl.exe -d Ubuntu -- bash scripts/reader-offline.sh "$work/readers" "$work/final"
wsl.exe -d Ubuntu -- bash scripts/reader-offline.sh "$work/readers" "$work/analytical" boundary
# Freeze a device package separately after requalifying the matching parent.
& $py -B -m pytest --tier cpu -q tests/tiers/cpu/test_shared_readers.py
```

The compiler and interpreter use cached Triton 3.9.0 with device visibility disabled. The 30 gfx90a wave64 objects cover generic and aligned readers, both merges and both wide projections. The KQ and q8local checks include 24-head C1 and 12-head C4 partials. All passed the vector spill and scratch checks. The [interpreter](scripts/reader_offline.py) uses the existing BF16 adapters and fixed FP32 dot order. It compares partials, masses, raw and gated outputs on small paged fixtures, including unrelated tables, an empty lane, 67 reduction tiles and NaN poison.

The [independent boundary check](scripts/reader_boundary.py) uses 8,192 shared pages in reverse physical order followed by different private pages for each reader. It verified 5,068,800 FP32 output entries and their tile masses against analytical means at one and four readers across all ten builds. This samples one KV head and one of 128 splits, spanning 33 tiles from key zero through the first private tile. Actual MFMA accumulation, cache traffic and long device execution remain unverified.

Use [extract_archive](scripts/mini_study_package.py) with the independently recorded archive digest and filename `mini-readers.zip`. Keep inputs and outputs outside the clean extraction. From its root use `python -B -m scripts.mi210.reader_package dry "$inputs" "$out" --manifest "$manifest" --arm control --order 0`. Synthetic receipts test validation and slot reuse. They cannot enter the speed comparison.

## Reader instruction and spill comparison

| 32-token pages | Static MFMA | Scalar spills | VGPRs | Compiler occupancy estimate |
|---|---:|---:|---:|---:|
| `control` | 48 | 326 / 23 | 268 / 235 | 1 / 2 |
| `q8` | 40 | 210 / 17 | 255 / 225 | 2 / 2 |
| `q8adjacent` | 40 | 204 / 16 | 255 / 187 | 2 / 3 |
| `q8local` | 48 | 0 / 0 | 155 / 155 | 3 / 3 |
| `mfma16` | 64 | 0 / 0 | 157 / 144 | 3 / 3 |
| `kq16` | 32 | 0 / 0 | 160 / 128 | 3 / 4 |
| `kq32` | 24 | 0 / 0 | 154 / 150 | 3 / 3 |

Pairs show generic / aligned dynamic strides. The aligned build marks remaining K, V and partial tensor strides as multiples of 16. All four spill-free readers specialize the query and bias strides. KQ and q8local also specialize K and FP32 output strides. The four-wave grid, physical splits and ordered 64-key partials stay fixed. For eight-query verification the KQ readers halve the padded query tile. Both C1 and C4 compiled to the counts shown above. A 32×32×8 instruction covers twice the multiply-adds of a 16×16×16 instruction, so compare measured time and power alongside instruction counts.

1. The control and transposed-reader checks have run. Keep KQ16 and KQ32 paused. Use the [updated order](#earlier-four-reader-test-plan) for the next comparison. Check both graph widths, private tails, empty lanes and the second four-KV-head slice. Require matching FP32 partials, log masses, raw and gated outputs before timing.
2. Retain the actual code objects, launch parameters, hashes and disassembly. Verify four waves, MFMA shape and register use on the pinned compiler. Reconcile differences with the offline table and measure elapsed time and HBM traffic.
3. Choose one passing candidate by reader time. Use the same fresh manifest for both launches. Check the selected symbol appears eight times at C1 and 16 at C4, only on eligible full layers. Apply the stream, cache, graph, retrieval and performance rules below.

## Smallest useful paid experiment

1. Require a new authorised supervisor, the pinned stock image and runtime Triton 3.8.0+git669b31ac.rocm10.1.0, verified weights and draft, private input digest, immutable checkout and a fresh output path. Use the [existing mount convention](MINI-LOAD.md) and [supervised entry](scripts/mi210/reader_study.py) with `inputs, out, manifest=manifest, end=end, arm="control", order=0`. The supervisor owns shutdown. Each start requires 165 minutes available plus the protected 75 minutes and external overhead. A pair needs up to 405 minutes before overhead. Reassess remaining time before each start. Four full ceilings plus reserve need 735 minutes. Never assume the reverse pair fits a single booking.
2. Require admission, recovery, shrinking graph replay, 16K smoke, one cold fill, scored retrieval hits 0 / 262,144 / 262,144 / 262,624 and the warm 512 suffix. Keep the 4,096 scheduler budget, 16,384 retention, packed BF16 KV and target temperature 1. Run the same four 32-token suffixes singly and together at each of two seeds, reversing load order between seeds. Force 256 outputs. Time 16 further turns in groups of four and the same 16 with immediate refill. The refill window excludes ramp and final drain. Both are finite tests.
3. Profile only after timing, on the fifth pure verification in a new C1 and C4 phase. Require both graph launches, replay ownership, kernel counts and full hits. Audit all 58 long lookups including 53 changed-turn admissions. Report queue, admission-to-first-token, TTFT, elapsed, decode, accepted positions, emitted tokens per step, aggregate, refill overlap and peak HBM. The host clock starts immediately before HTTP submission after request encoding. Kernel sums can overlap. Inspect interval unions and gaps. Keep observer costs in mind.
4. Stop for any miss, clipped lane, mismatched stream, trace gap, wrong dispatch, retrieval or memory failure. From the verified extraction run `python -B -m scripts.mi210.reader_package review "$inputs" "$summary" --manifest "$manifest" --runs "$control0"`. Append one selected candidate directory at order 0. Require prompt, seed and complete output agreement between builds. A sampled divergence needs separate investigation before drawing speed conclusions.
5. Proposed screen for a reverse pair requires at least 5% higher median paired C4 decode and refill throughput, at most 5% loss of decode or aggregate and at most 5% higher median paired TTFT or elapsed at each load and queue mode. For a passing pair append candidate then control at order 1, reversing both the load and queue order. Both pairs must pass independently. Require clean uninstrumented confirmation, independent accuracy and sustained service checks before changing a default. No win leaves the incumbent in place.

Keep wave64 and direct-four deferred until stable controls identify a bottleneck they can address. The old wave64 reversal precludes a router promotion. The four-proposal short build needs a distinct control and long graph and headroom validation before long use. Keep the [sampler repeat and 768-token isolation](MINI-CHUNKS.md) separate. Keep compressed KV out of timed runs until the [accuracy checks](MINI-KV.md#compressing-a-frozen-prefix) pass.
