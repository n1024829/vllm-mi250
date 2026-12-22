# M2.20 · Nano TP1 decode kernel search · 21 December 2026

The local screen considered 6,912 combinations for each of C1 and C4.
The gfx90a compiler filter left **5,184 per workload**. The default shortlist
contains 24 distinct configurations plus a separate unchanged control.
Everything ran on CPUs without checkpoints or GPU access.

## Reproduce the screen

Install the wheel and save stdout to a fresh file under ignored `runs/`.
The first command needs only the base package. For the second use the
[pinned CPU runtime](../guides/testing.md#pinned-runtime) with no GPU devices.
Omit `--radeon` to skip the second compiler target. Set `--limit` to 10–15
per workload for a total of 20–30 distinct plans.

~~~sh
python -m vllm_cdna2.models.mistral5_nano.kernel_search --limit 12
python -m vllm_cdna2.models.mistral5_nano.kernel_search --limit 12 --verify --radeon
~~~

Use the desktop CPU for the grid and compiler. The laptop can independently
repeat the interpreter checks and compare the two JSON reports. Check source
hashes and compiler builds before comparing ranks. The first report is marked
`geometry_only`. Only the second includes interpreter and compiler results.
Both are offline. The module complements M2.18's residual-writer study and
changes no plugin, precision, checkpoint, kernel or serving default.

## What's being counted

Each plan chooses one setting from every row. All keep one stage, FP fusion
disabled and the existing accumulation order. The control uses one wave and
16 output rows per expert tile. The search varies launch geometry only.

| Existing kernel | Waves per group | Other settings | Choices |
|---|---|---|---:|
| [GDP state update](../../src/vllm_cdna2/models/mistral5_nano/ordered_device.py) | 1, 2, 4, 8 | Three consecutive updates, fixed normalisation and readout | 4 |
| [Sparse score](../../src/vllm_cdna2/models/mistral5_nano/ordered_attention.py) | 1, 2, 4, 8 | 512 and 2,048 selected keys | 4 |
| Sparse value mix | 1, 2, 4 | Same widths, fixed softmax | 3 |
| [Packed expert W1](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py) | 1, 2, 4 | 768 → 4,096, tiles of 8, 16, 32 or 64 rows | 12 |
| Packed expert W2 | 1, 2, 4 | 4,096 → 768, same tile options | 12 |

The 35 choices share **50 gfx90a code objects** across both rankings. Each
GDP choice compiles three times, each attention choice twice and each expert
choice once. Triton `3.8.0+git669b31ac.rocm10.1.0` compiled all 50.
These are explicit offline signatures. Runtime alignment specialisations and
resource use can differ.

The [CPU interpreter](../../src/vllm_cdna2/models/mistral5_nano/search_oracle.py)
matched seeded PyTorch arithmetic on all 11 distinct arithmetic shapes.
Wave count affects code generation only in this screen. Check one full GDP
head after each step, head zero on one and four sparse rows including the
256/257 boundary, and reversed expert IDs with one full-depth output tile
per projection and tile size. Inputs keep FMA products representable.
The interpreter truncates BF16 stores. Device round-to-nearest, all heads,
full outputs, routing, cache and multi-request parity remain untested.

## Reading the results

The [compiler](../../src/vllm_cdna2/models/mistral5_nano/search_compile.py)
checks the target, wave size, code object and AMD metadata. Reject mismatches,
compile failures, spills, scratch or more than 64 KiB LDS per workgroup.
Abort on a missing numerical verdict or a control that cannot compile or
match the reference. Keep the original control for comparison even if a
resource filter disqualifies its settings from new plans.

Only `score-w1` exceeded a resource limit on gfx90a. It reported two spills
at worst, eliminating 1,728 combinations. The separate RX 9070 diagnostic
compiled 33 gfx1201 objects covering 21 choices across the finalists and
control. The same score setting reported 161 spills and 524 bytes of private
memory at worst on that target. The [AMD specifications](https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-specs.html)
distinguish the RDNA 4 and CDNA 2 targets. Use Radeon results to investigate
portability or suggest additional correctness cases. Never use Radeon timing,
spills or build failures to eliminate an MI210 candidate. No Radeon execution
is part of this workflow.

The [ranking](../../src/vllm_cdna2/models/mistral5_nano/kernel_search.py)
models one active decode token per request. C4 runs GDP and the ten-route
expert projections serially per request, while sparse score and mix use a
single four-row grid each. For G groups of W waves, model ideal issue rounds
as the larger of `ceil(W / 4)` and `ceil(G × W / (104 × 4))`. Multiply by the
estimated per-wave work and launch count. Count the 128 sequential GDP terms
plus the parallel update, the 32-column expert blocks, or the sparse inner
loop times the output columns per lane averaged over the two widths.
The aggregate work proxy replaces issue rounds with `G × W`.

C1 minimises relative issue rounds. C4 balances those rounds with aggregate
work. Divide each metric by its best eligible value within the same operation.
Sort by worst ratio, sum of ratios, total VGPR counts, aggregate work and
stable names. The different objectives matter even where request counts
cancel during normalisation. These heuristics do not model real occupancy,
memory traffic, launch overhead, contention or tail latency.

| First offline choice | GDP waves | Score waves | Mix waves | W1 waves / rows | W2 waves / rows |
|---|---:|---:|---:|---:|---:|
| C1 | 4 | 8 | 4 | 2 / 8 | 2 / 8 |
| C4 | 1 | 8 | 4 | 2 / 8 | 2 / 8 |

Read `rankings.c1.finalists` and `rankings.c4.finalists` as two orderings of
the same 24 plans. Match by `plan` in `kernel_order` and look up settings in
`parameters`. Each ranking nominates its leader, then the best available
single-setting change on each axis, then new choices from its top decile,
then fills by rank. Alternate nominations and skip duplicates. This keeps
comparisons for less favoured settings, including two-wave mix. Start with
the 12 entries per workload bearing its `nominated_by` tag. Cross-check both
leaders at both widths of concurrency before proposing adaptive dispatch.

## Before any MI210 measurement

This is CPU work only. A separate opt-in runner and a four-request control
are still needed. Main's ordered 4K serving limit remains two requests.
Hold the writer policy fixed, establish C4 cache and scratch headroom, and
check exact state, attention outputs, routes, expert outputs, token IDs and
stops against the ordered control. Keep the existing 0.10 nat score bound.
Stop at the first mismatch or memory failure.

Reserve an estimated 30–45 minutes on one MI210 for a first component
screen after explicit approval. Check parity before timing, then use matched
inputs in both launch orders and report median and spread. Judge C1 by
per-token latency and C4 by aggregate throughput with per-user p95 and slowest
request guardrails. Require improvement beyond run-to-run variation in both
orders without a tail regression before advancing. Recheck finalists end to
end and separately on one MI250 die. Roll back by discarding the candidate
list and retaining the unchanged ordered plugin. No GPU run is requested here.
