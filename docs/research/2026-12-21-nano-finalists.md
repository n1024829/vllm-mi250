# M2.23 · Nano MI210 finalist runner · 21 December 2026

The [controller](../../src/vllm_cdna2/models/mistral5_nano/run_finalists.py)
prepares a self-contained wheel, search report and manifest for a bounded
component comparison on one remote MI210 or one MI250 GCD. Preparation and verification are
CPU-only. No GPU was started. Serving, checkpoint loading and plugin dispatch
are unchanged.

## Prepare and verify

Use the exact M2.20 `verified.json` from
[the search commit](https://github.com/n1024829/vllm-mi250/tree/e267bb16e086bb37d97d14764dd89c47bfa00092).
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
