# M2.23 · Nano MI210 finalist runner · 21 December 2026

The [controller](../../src/vllm_cdna2/models/mistral5_nano/run_finalists.py)
prepares a self-contained wheel, search report and manifest for a bounded
component comparison on one remote MI210 or one MI250 GCD. Preparation and verification are
CPU-only. The [device results](#device-runs--22-december-2026) cover synthetic
components. Serving, checkpoint loading and plugin dispatch are unchanged.

## Prepare and verify

Use the exact M2.20 `verified.json` from
[the published search commit](https://github.com/n1024829/vllm-mi250/tree/f8e73491f7b4818179c58d32e8e3914a976b950d).
To reproduce that input, run the M2.20 module with `--verify --radeon --limit 12`
in its pinned CPU environment. Keep it outside Git. The CSV alone omits
resource evidence, parameter definitions, control settings and kernel hashes.
The runner checks the canonical report digest and shared source hashes.
Regenerating a different shortlist requires a fresh review.

Build from a clean M2.23 commit with `uv build`. Install that exact wheel.
From the checkout, point `REPORT` to the JSON and `KIT` to a new private
directory. The following commands do not access the GPU.

~~~sh
module=vllm_cdna2.models.mistral5_nano.run_finalists
python -m "$module" prepare --kit "$KIT" --wheel dist/*.whl \
    --report "$REPORT" --commit "$(git rev-parse HEAD)"
python -m "$module" verify --kit "$KIT" --sha256 "$MANIFEST_SHA256"
~~~

Use the manifest checksum printed by preparation as `MANIFEST_SHA256`.
Verify it independently at the destination. Verification checks all kit
members, installed wheel contents, workload definitions and the pinned image
identifier. The operator must use that image digest. The worker also checks
the vLLM, PyTorch and Triton builds, HIP, one visible gfx90a MI210 or MI250 GCD with 104
CUs and at least 6 GiB free for synthetic inputs and scratch.

## What the measurements cover

There are four independent [fixtures](../../src/vllm_cdna2/models/mistral5_nano/finalist_device.py).
Every finalist runs on every fixture, including plans nominated by the other
workload. This gives 96 comparisons. The four controls use the original
one-wave kernels and 16-row expert tiles on their own matched buffers.

| Workload | Selected-key width | Live lengths | Launches per arm |
|---|---:|---|---:|
| C1 | 512 | 512 | 7 |
| C1 | 2,048 | 2,048 | 7 |
| C4 | 512 | 256, 257, 511, 512 | 22 |
| C4 | 2,048 | 256, 257, 2,047, 2,048 | 22 |

Use deterministic synthetic inputs and full tensor dimensions. Each request
gets three ordered GDP updates across all 24 heads and both packed expert
projections with ten fixed routes from 512 experts. Routes partly overlap
across requests. Sparse score and mix each batch all requests over 16 heads.
Freeze the ordered softmax probabilities and prepared W2 activations from
the control. This isolates the five tuned kernels. Normalisation, GDP readout,
softmax, routing, preparation, expert combination and the rest of the model
are outside the timer. Repeated buffers may be cache-hot.

The [schedule](../../src/vllm_cdna2/models/mistral5_nano/finalists.py) checks
all four controls and all 96 candidate cases before any timing. It fills
scratch with NaNs and requires finite bitwise agreement for every GDP state,
score, mix, W1 and W2 output. Each pair gets three warm-ups per arm, then
21 interleaved AB and BA repetitions. A is the local control and B the
candidate. Repeat parity after each comparison. A mismatch, nonfinite time,
failed worker or timeout invalidates the run.

Time one prebound sequence with a synchronised host clock. Keep the two
orders separate, including raw batch milliseconds, component rows per
second, median, median absolute deviation (MAD), range, p95 and paired
speedup. Inspect C1 latency and C4 aggregate row rate separately. Within
each workload, require the median paired speedup above one by more than its
MAD and no p95 batch latency regression for **both** widths and orders.
Rank passing plans by their worst median speedup. An empty passing set is
valid. These rates do not measure generated tokens per second.

## Rehearsal and remaining work

The CPU rehearsal checked full schedule coverage and rejection of a mismatch
on the last C4 plan before timing. Reduced fixtures exercised all five kernel
bindings in the pinned Triton interpreter. A separate CPU cross-compilation
using stand-in reference outputs checked 1,450 bound calls across the four
controls and 96 candidate cases. The 33 distinct gfx90a objects with
16-byte-aligned pointers reported zero spills and private memory. In particular,
the one-wave score control compiled cleanly here. M2.20 saw two spills without
alignment hints. Keep the original 24 selections fixed and recheck actual
runtime specialisation before drawing conclusions from that difference.

Budget 30–45 minutes including compilation. The worker has a 45-minute
cutoff. The same runner accepts a single MI210 or one MI250 GCD (both 104 CUs);
the hardware record in `results.json` identifies the actual device. **Only after separate approval for this run**, use the
[pinned runtime](../guides/testing.md#pinned-runtime), install the exact kit
wheel without dependencies, mount the kit read-only, and verify again.
The device action is `run` with the same `--kit` and `--sha256`, a fresh
`--out` directory and the explicit `--approved-mi210` switch. The switch
records operator intent and cannot grant approval. No provider operations
are included.

Require `status.json` to say `complete`. Retain `events.jsonl` for failures
and `results.json` for the manifest, hardware, peak memory and paired results.
Preserve both launch orders and spread in the draft PR. Roll back by stopping
the isolated job and retaining the ordered baseline. No persistent settings
are changed. A later end-to-end trial still needs the independent four-slot
serving control, capacity checks, cache and route isolation, exact tokens
and stops, the existing 0.10 nat score bound, per-user tails and rollback
before any adaptive plugin selection.

## Device runs · 22 December 2026

**Current head validation.** Commit `f0c328c` built with the pinned base and current `main`; wheel `vllm_cdna2-0.2.0-py3-none-any.whl` SHA-256 `824066c9840f7996c8a16bdb290557f10c27c0ec9dc3bdd6402f742782e89a7b`, kit manifest `983ccfd6df5420ce81692e394950fe1100009f4182d6e30cda449f18f3a2abab`. Slurm job `11844` ran on one MI250 GCD (`electra018`, AMD Instinct MI250X / MI250, 104 CUs, 68.7 GB visible memory, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0); `status.json` reports `complete`, peak allocated device memory 1,803,931,648 bytes. All 100 parity checks passed before timing; both orders, 21 interleaved repetitions per comparison, medians/MAD/ranges/p95 and paired speedups are in `runs/pr33/outroot/job-11844/results.json` outside Git. With a warm Triton cache this run finished in 35 s.

An earlier fresh-cache run on one MI210 (`electra025`, job `11804`, 13m01s) used the same code tree before the device-name gate was widened to allow MI250 GCDs (kit manifest `e10cebdbb699fe76039c87a3c90dd6af10ad477017d8a30ecaece01177c98d2e`). Its raw results are in `runs/pr33/outroot/job-11804/results.json`.

| Run | Workload | Plans advancing | Top plan | Worst median speedup | Second plan | Worst median speedup |
|---|---|---:|---|---:|---|---:|
| MI210 job 11804 | C1 | 24/24 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.780 | `gdp-w4/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.769 |
| MI210 job 11804 | C4 | 20/24 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | 1.327 | `gdp-w4/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.326 |
| MI250 job 11844 | C1 | 24/24 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.746 | `gdp-w4/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.737 |
| MI250 job 11844 | C4 | 20/24 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.323 | `gdp-w4/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | 1.318 |

The first column identifies the workload that selected the plan. Each plan ran on all four fixtures. Within each group of eight rows the AB/BA pairs follow the fixture order above (C1 at 512 and 2,048 keys, then C4 at 512 and 2,048 keys). Only the two pairs for the selecting workload contribute to its ranking. Latencies are batch milliseconds. MAD is the median absolute deviation of paired speedup.

| Selected by | Plan | Order | Control median ms | Candidate median ms | Speedup median | MAD | Control p95 | Candidate p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | AB | 0.594 | 0.334 | 1.784 | 0.014 | 0.604 | 0.347 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | BA | 0.593 | 0.334 | 1.780 | 0.017 | 0.602 | 0.340 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | AB | 1.435 | 0.810 | 1.784 | 0.025 | 1.474 | 0.818 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | BA | 1.434 | 0.808 | 1.786 | 0.019 | 1.481 | 0.818 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | AB | 1.266 | 0.947 | 1.338 | 0.006 | 1.277 | 0.956 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | BA | 1.264 | 0.958 | 1.322 | 0.005 | 1.274 | 0.966 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | AB | 2.268 | 1.513 | 1.498 | 0.007 | 2.280 | 1.519 |
| C1 | `gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8` | BA | 2.269 | 1.512 | 1.500 | 0.007 | 2.286 | 1.520 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | AB | 0.595 | 0.338 | 1.763 | 0.010 | 0.610 | 0.343 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | BA | 0.593 | 0.337 | 1.760 | 0.015 | 0.603 | 0.343 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | AB | 1.431 | 0.814 | 1.766 | 0.013 | 1.461 | 0.819 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | BA | 1.429 | 0.809 | 1.765 | 0.006 | 1.470 | 0.814 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | AB | 1.267 | 0.953 | 1.330 | 0.006 | 1.275 | 0.963 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | BA | 1.268 | 0.955 | 1.327 | 0.005 | 1.276 | 0.962 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | AB | 2.274 | 1.525 | 1.491 | 0.005 | 2.287 | 1.534 |
| C4 | `gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8` | BA | 2.272 | 1.524 | 1.489 | 0.009 | 2.286 | 1.533 |

The MI250 run reproduced the same 24/24 C1 and 20/24 C4 advancing counts and the same C1 winner; C4's top two plans were within 0.005 worst-median speedup of each other (the MI210 run ranked the 16/16 W1 layout first at 1.327 and the 32/32 W1 layout second at 1.326; the MI250 run ranked the 32/32 W1 layout first at 1.323). Three C4 plans regressed at 0.75–0.77x and were excluded. These are synthetic component rates, not generated-token throughput and not serving qualification. Keep serving defaults and ordered control unchanged; the four-slot capacity, route/token parity, 0.10 nat score bound, per-user tails and end-to-end 4K model gates remain open.
