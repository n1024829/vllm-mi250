# M2.18 Â· Nano offline optimisation and adaptive fusion Â· 21 December 2026

Start with the ordered TP1 [residual writer](../../src/vllm_cdna2/models/mistral5_nano/ordered_writer.py).
Each of 72 writes combines an update with three residual streams. The fused kernel
shares the update and uses the existing FP32 gains. Both products must round before
addition, followed by the same BF16 store. Serving and qualification defaults stay unchanged.

## Run on a CPU

From a checkout with the wheel installed, run the first command on either machine.
Run the second in the [pinned CPU container](../guides/testing.md#pinned-runtime)
with no GPU devices passed through. Choose a fresh, private output path for each run.

~~~sh
python -m vllm_cdna2.models.mistral5_nano.offline_search --limit 6
python -m vllm_cdna2.models.mistral5_nano.offline_search --verify --limit 6
~~~

The first command needs only Python and the package. Its JSON is marked
`geometry_only`. The verified run uses the pinned ROCm Triton distribution,
an isolated CPU interpreter process and offline HIP compilation for gfx90a wave64.
Compile 12 specialisations per writer. Cross both layouts and update types
with generic pointers, aligned pointers and aligned small allocations with
a 32-bit pointer range. The report records source hashes, worst register and shared memory counts, exclusions,
both rankings and the comparison list. It fails if nothing survives. Keep the JSON
under ignored `runs/` and compare source and compiler identities before combining results.

Use the desktop to generate and compile the grid and the laptop to repeat the
numerical checks independently. Neither machine needs model weights for this screen.
Do not use Radeon timing to exclude a gfx90a candidate.

## How to read the rankings

Each candidate uses 64, 128, 256, 512 or 1,024 columns per workgroup with one,
two, four or eight waves. Blocks must exactly divide 3,072 and have enough columns
for all wave64 lanes. The [ranker](../../src/vllm_cdna2/models/mistral5_nano/offline_search.py)
recomputes the grid for one and four simultaneous, single-token decode rows.
It assumes even placement on 104 compute units with four SIMDs each. It minimises
estimated rounds of work per lane on the busiest compute unit, then workgroups on
that unit, then favours more active units, fewer vector registers and fewer waves.
This heuristic ignores memory latency, actual occupancy and scheduling. A score
cannot establish a speedup or imply that a change helps prefill.

| Workload | First three to measure | Workgroups for first choice | Objective |
|---|---|---:|---|
| C1 | `b64w1`, `b128w2`, `b256w4` | 48 | Lower per-token latency with stable first-token time |
| C4 | `b128w2`, `b256w4`, `b64w1` | 96 | More total output per second while protecting the slowest user and p95 latency |

Here `b128w2` means 128 columns and two waves. Six entries per list give
36 possible assignments. Measure 12 individual workload and kernel combinations
plus a control at each width before combining finalists. Keep the unfused baseline
and the original `b256w2` writer for calibration.

## Local evidence

On the pinned Triton 3.8.0 ROCm 10.1 build, all 14 configurations passed 112
interpreter cases and emitted 168 gfx90a code objects across the three
pointer specialisations. Every object reported zero
vector or scalar spills, private scratch and shared memory. Worst-case vector
register counts per configuration ranged from 12 to 136. The interpreter compared
BF16 bits with the ordered CPU expression at both widths for dense and expanded
streams and BF16 and FP32 updates. Small integer inputs and dyadic gains avoid the
interpreter's BF16 truncation difference. Hardware rounding near ties, compiler
specialisation, real residuals, memory fit and actual speed remain open.

## Plugin experiment

The [Nano binding](../../src/vllm_cdna2/models/mistral5_nano/integration.py) reads
the following options once per target. Use the experimental Nano 4K profile with
the plugin and Nano enabled, ordered arithmetic, BF16, TP1, eager execution,
no speculative tokens and no prefix caching. These settings are for a future
approved experiment. The screen never starts an engine or activates a winner.

| Setting | Behaviour |
|---|---|
| `VLLM_CDNA2_NANO_FUSION=off` | Default. Use the original ordered residual path throughout. |
| `VLLM_CDNA2_NANO_FUSION=c1=b64w1` | Try this writer only for a single decoding request. |
| `VLLM_CDNA2_NANO_C4=1` | Separately admit a four-slot diagnostic with `max_num_seqs=4`. Use fusion off for its matched control. |
| `VLLM_CDNA2_NANO_FUSION=c1=b64w1,c4=b128w2` | With the C4 opt-in, switch writers as demand changes. Either key may be omitted. |

The selector checks the sparse layer's prefill marker, request mapping, unique
live slots and causal ends before any cache write. The host check includes one
small device read per eligible eager forward. Include that cost in comparisons.
Missing metadata, mixed batches, one-token prompt tails, padding, C2/C3,
tracing and capture keep the control path. Check the deltas of
`target.fusion_calls` by row count. Expect 72 launches per fully fused forward
and zero on the fallback path. Do not infer dispatch from the configured slot ceiling.
The standard qualification controller explicitly disables both experiments.

## Four-slot payload estimate

The locked target config has 32 recurrent, eight attention and four MLP
layers. With TP1, no drafting and four 4,096-token requests, the raw live
payload is 190.875 MiB before padding and allocation overhead. The same
calculation gives 95.4375 MiB at two slots.

| Per request | Calculation in bytes | MiB |
| --- | --- | ---: |
| [Attention and index](../../src/vllm_cdna2/models/mistral5_nano/sparse.py) | 8 x 4,096 x 660 | 20.625 |
| [Recurrent state](../../src/vllm_cdna2/models/mistral5_nano/integration.py) | 32 x (3 x 16,896 x 2 + 24 x 64 x 128 x 4) | 27.09375 |

This counts one BF16 convolution history and one FP32 recurrent state per
layer per request. Pool reservation, hybrid block alignment, scratch space,
allocator fragmentation and concurrent prefill peaks require measurement.
A fixed cache pool may already reserve these bytes. Require the observed
block count, allocated and reserved peaks and minimum free memory at four
slots before claiming capacity.

## Remaining gates

This item is CPU-only. No device time is requested. Before a device screen,
complete combined 4K qualification, measure C4 capacity including scratch and
cache headroom, and establish the four-slot unfused reference. Keep multi-request
graph replay separate. Test 4 â†’ 3 â†’ 2 â†’ 1 â†’ 4, cancellations, mixed prefill,
asymmetric histories and the 2,048-key boundary. Require exact residuals,
routes, recurrent state, token IDs and stops, with the existing 0.10 nat score limit.
Stop on a mismatch, unexpected dispatch or memory failure.

Only after parity, compare matched work in both launch orders under normal
scheduling. Record medians and spreads for first token, per-user decode,
whole-window throughput, slowest request, p95 and peak memory. Compare the
adaptive policy with both static finalists. Recheck on one MI250 die before
testing two replicas. Roll back by unsetting both new flags, restoring the
two-slot config, restarting, and verifying known outputs and zero fused calls.

## Optional isolated arithmetic check

The [standalone probe](../../scripts/mi210_nano_writers.py) prepares the
arithmetic part of a future device screen. It never loads a model, enables
fusion in serving or times a kernel. Use only after separate approval and
the admission checks above. Allow 3-5 minutes with a ten-minute external
limit. In a fresh offline pinned container install the verified wheel, set
`VLLM_CDNA2_ENABLE=0` and `HF_HUB_OFFLINE=1`, and supply the private CPU
report via `--screen`, the installed archive via `--wheel`, its digest via
`--sha256`, the host deadline via `--stop-epoch` and `--approved-synthetic`.

Require every writer at C1 and C4 with both update types, expanded and dense
streams. Include BF16 ties, cancellation and fractional gains. Compare
every word with the unfused CPU oracle and repeat the unfused device control
before and after each variant. Stop at the first difference, control failure
or deadline. Exit 75 means incomplete. Discard the worker for rollback.
Even complete agreement leaves model-level routing, cache capacity, actual
dispatch, cancellation, scores and both timing orders unverified.
