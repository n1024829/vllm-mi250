# M2.62 · Nano vocabulary head projection experiments · 25 December 2026

**Status: draft implementation and CPU evidence only. No GPU results are claimed.**
This branch implements two independent opt-in candidates under [#77](https://github.com/n1024829/vllm-mi250/issues/77)
while preserving the existing tiled BF16→FP32 conversion path as the default
and fallback. MI210 parity, timing, memory, MTP and TP2 qualification remain
pending and are handed off below.

## Provenance and hypothesis

The current `Nano._logits` path splits the BF16 publisher head
`lm_head.weight` into 64 vocab tiles of 4096 rows, calls `tile.float()` for
every projection call, and concatenates the FP32 outputs. Decode repeats that
conversion and reread for every token; candidate `_eager_logits` also splits
MTP verification rows and repeats it per row. The hypothesis is that the
vocabulary head is a material decode/verification cost and that either:

1. a derived FP32 head prepared once at load removes the per-token conversion
   and tile loop while retaining the publisher BF16 buffer and address; or
2. a tiled BF16-load/FP32-accumulate kernel reads publisher BF16 weights once
   into registers and accumulates FP32 logits with deterministic lane order.

Both candidates are isolated behind one selector and leave publication weights,
greedy IDs, stops, log-probability handling, sampler, MTP proposal logic,
graph identity and TP2 collectives unchanged. No default or serving profile
changes.

## Flag contract

`VLLM_CDNA2_NANO_VOCAB_HEAD` is read once during `Nano.__init__`, before any
weight-bank or graph allocation, and captured on the model instance:

| Value | Meaning |
|---|---|
| unset or `off` | Original `tile.float()` path, bit-for-bit unchanged. No derived buffer, cache metadata, kernel import or allocation. |
| `cached_fp32` | Prepare one derived non-persistent FP32 head buffer at target weight load and project through `F.linear(hidden.float(), cache)`. |
| `tiled_bf16` | Use the tiled BF16-load/FP32-accumulate CUDA kernel on device; use the deterministic CPU reference helper in CPU tests. |

Any other value raises `ValueError` before model buffers are allocated. The
selector is exclusive: cached and tiled candidates cannot be enabled together.
Invalid existing Nano 4K, graph, prefill, layout, fusion or arithmetic flag
values continue to fail through their existing parsers; the new candidates do
not silently override them. Existing expert layout and arithmetic switches are
orthogonal because they never change the publisher output head, while the
qualification runner holds them at the fixed control values.

Both candidates require a two-dimensional contiguous publisher BF16 head and
two-dimensional contiguous BF16/FP32 hidden rows with a matching width and
`1..512` rows. Wrong dtype, non-contiguous layout, wrong width, empty batches
or more than 512 rows fail closed. The original `off` path keeps its previous
acceptance and fallback behavior.

## Candidate contracts

### Cached FP32 head (`cached_fp32`)

- `vocab_head.prepare` creates a new `torch.float32` copy of the BF16 head
  during `Nano.load_weights`, after `lm_head` exists and before the ordered
  target or graph is built.
- The derived tensor is registered on `lm_head` as `fp32_weight` with
  `persistent=False`; `state_dict()` still contains only `weight`. It never
  replaces, aliases or mutates `lm_head.weight`; the BF16 tensor object,
  storage and `data_ptr()` are preserved for `DecodeGraph` identity and
  `lm_head.weight` address checks.
- Source/cache metadata records the BF16 data pointer, version, shape, dtype,
  device, stride and cache version. Weight/cache mutation, buffer replacement,
  missing metadata or a repeated preparation fails closed instead of silently
  serving stale logits. `release()` drops derived state only for explicit
  lifecycle/rollback tests; production rollback is a restart with a new engine.
- Before allocating, the required derived bytes are computed explicitly and
  compared with device free bytes (`torch.cuda.mem_get_info` on CUDA; CPU test
  stand-ins can inject availability). Insufficient headroom raises
  `MemoryError` naming the required bytes before allocation; allocation
  failure is also converted to `MemoryError`. No allocation or free-memory
  query occurs when the mode is `off` or `tiled_bf16`.

Explicit memory cost for the pinned 262144×3072 vocabulary head:

| Buffer | Bytes | GiB |
|---|---:|---:|
| Retained publisher BF16 head | 1,610,612,736 | 1.5 |
| Derived FP32 cache | 3,221,225,472 | 3.0 |
| Total head with cache | 4,831,838,208 | 4.5 |
| Extra peak vs control head | 3,221,225,472 | 3.0 |

The head is replicated per TP rank in the current Nano layout, so TP2 retains
two local BF16 heads and, when enabled, two local FP32 caches. This +3 GiB per
rank is the explicit #72 memory handoff and is not claimed to fit any #72
budget yet.

### Tiled BF16-load/FP32-accumulate projection (`tiled_bf16`)

- `vocab_head_kernel._project` loads BF16 weights directly, converts each
  loaded value to FP32 (exact BF16 conversion), multiplies by FP32 hidden
  values and accumulates FP32 in fixed K order. `enable_fp_fusion=False`
  keeps multiply and add separate; the fixed eight-lane binary tree reduction
  gives deterministic ordered arithmetic without materializing FP32 tiles.
- Grid tiles are masked for both vocabulary tails (`n < V`), K tails
  (`k < K`) and row tails (`m < M`). Blocks cover 1, 2 or 4 rows with chunking
  above four rows, so decode one-row, two-to-four-row MTP verification shapes
  and bounded larger batches use the same arithmetic. Production gfx90a
  compilation is verified offline for aligned and unaligned pointers with
  wavefront 64, zero spills and zero private/group scratch.
- The Triton module is imported only when `tiled_bf16` projects a CUDA tensor.
  Off and cached paths never import it. CPU execution uses
  `vocab_head.tiled_reference`, a deterministic PyTorch helper matching the
  kernel's K accumulation and lane tree bit-for-bit.
- `cached_fp32` and `tiled_bf16` are separate candidates; neither is enabled by
  default. The tiled path is not a silent automatic fallback from cached mode;
  an exception in an enabled mode fails closed.

## Preservation and parity contract

- Publisher precision: BF16 `lm_head.weight` and all checkpoint/lock data stay
  unchanged; only a derived non-persistent buffer or in-register conversion is
  added. No optimizer, state-dict or serialization change.
- Greedy tokens, stop/finish decisions, score handling and sampler remain
  owned by stock vLLM. The acceptance parity gate is exact greedy IDs/stops
  and every chosen-token log-probability error at most `0.10` nat, matching
  the repository's existing Nano gate.
- MTP verification parity: candidate `_eager_logits` keeps the serial per-row
  split only for `off`; cached and tiled modes project verification rows in
  one call (chunked at four rows) without changing proposal logic. The draft
  model shares the target `lm_head` object, so the target-prepared cache is
  shared without a second allocation. CPU tests cover 1–4-row MTP shapes and
  shared-head draft logits; GPU MTP verification remains a #55 handoff.
- TP1/TP2: the head is local on each rank and the projection adds no
  collective or reduction. TP2 local semantics are covered by CPU duplicate
  head determinism tests; two-MI210 TP2 qualification remains with #55/#51.
- DecodeGraph: `lm_head.weight` address is unchanged, so existing graph
  identity/replay checks remain valid; the cached buffer is stable after load
  and the tiled kernel is capture-safe by construction (no host allocation or
  metadata mutation inside the projection). Graph replay and short/long
  context parity still require GPU qualification.

## Rollback

1. Unset `VLLM_CDNA2_NANO_VOCAB_HEAD` or set it to `off`; restart the engine
   with fresh caches/graphs. (Nano intentionally forbids weight reload in an
   existing bank.)
2. Confirm `target.vocab_head_mode == "off"`, no `fp32_weight`/cache metadata
   on `lm_head`, `vocab_head_kernel` is not imported, and the original tiled
   BF16→FP32 path outputs the control tokens/scores.
3. On device, repeat the control parity and remember the original path is the
   default; no serving YAML, model registration or publisher checkpoint changes
   are part of this branch.

## CPU and offline evidence

Local environment: Python 3.11.3, CPU PyTorch `2.13.0.dev20260516+rocm7.2`,
Triton 3.7.0, Ruff 0.14.10; vLLM and `transformers` are not installed in this
checkout, so focused tests were run with `--noconftest` and the binding checks
were exercised with a temporary local `transformers` stand-in in addition to
the normal environment path. This is not the pinned runtime image.

| Check | Result |
|---|---|
| CPU selector, memory-cost and offline runner/reviewer tests (`tests/cpu/test_nano_vocab_head.py`) | 17 passed |
| Draft cache lifecycle, stale detection, tiled tails/rows, MTP multi-row, TP2 local tests (`tests/draft_cpu/test_nano_vocab_head.py`) | 21 passed |
| Runtime gfx90a compile, interpreter tail/row tree parity and light-import checks (`tests/runtime_cpu/test_nano_vocab_head.py`) | 5 passed |
| New integration binding checks (with local stand-in; CI draft env pending) | 2 passed |
| Ruff check/format (whole checkout), `.github/hygiene.py`, `.github/whitespace.py` | passed |
| Focused existing decode graph / throughput regression tests | 24 + 16 passed |
| GPU qualification | **not run; no GPU results claimed** |

Focused CPU/draft/runtime coverage includes: flag default/values/invalid values;
no cache allocation or Triton/kernel import when off; cached buffer
`persistent=False`, storage/address stability, weight/cache mutation and stale
source rejection, memory guard fail-closed; original path exactness; tiled
reference/kernel parity for vocab/K/row tails, 1–512 row bounds, deterministic
repeat and MTP-shaped rows; cache/tiled multi-row behavior; TP2 duplicate-rank
local determinism; integration validation before bank allocation and shared
draft head; runner/reviewer ABBA ordering, tamper rejection, identity/flags/head
receipt checks, timing/memory summaries and failure stop.

## MI210 qualification runner and reviewer (bounded, device work pending)

`scripts/nano_vocab_head.py` is self-contained and depends only on modules
present on main (`run_4k`, `qualification`, `nano_full`,
`qualification_worker`, `decode_graph`, `integration`); it does not import or
require unmerged #64/#65/#68 files such as `decode_profile.py` or experiment
modules.

Run (`MODEL`, `KIT`, `MANIFEST_SHA256` follow the existing Nano kit procedure;
use one MI210 gfx90a allocation, four CPUs and the pinned wheel/image):

```sh
python -m scripts.nano_vocab_head run MODEL KIT MANIFEST_SHA256 OUTDIR
python -m scripts.nano_vocab_head review OUTDIR
```

Six fresh-process arms run in the order `off-1`, `cached-1`, `tiled-1`,
`tiled-2`, `cached-2`, `off-2` (ABBA-style paired orders for each candidate vs
off; per-arm timeout 1800 s). The child verifies the kit/identity/checkpoint,
one MI210 gfx90a device, fixed default Petit/single/expert layout, fusion off,
arithmetic experiments off and `target.vocab_head_mode`. It verifies the head
receipt (no cache/kernel when off; exact derived bytes, persistent exclusion
and source validity when cached; kernel loaded after a direct projection probe
when tiled), keeps a small BF16 weight sample to prove no publisher mutation,
then runs short 8-decision and two clean 64-decision parity passes over the five
sealed cases, followed by three unscored 64-token English/code timed trials
with cache resets. Evidence records flags, head receipt, graph-reset state,
parity errors/signatures/outputs, timed metrics, peak memory and clears.

`review` is offline and imports no GPU runtime. It fails closed on missing,
duplicate, unknown or mismatched arms/identities/hardware/wheels/checkpoints,
wrong flags/head receipts, non-repeatable or out-of-bound parity, timed output
drift, invalid clears or malformed timing/memory, then reports medians/ranges,
per-candidate speedups/deltas, peak-memory deltas (including the explicit
cached bytes), per-candidate decisions and warnings. `accept` requires a
strictly higher decode-tps median in both launch orders for both timed prompts
for a candidate; any candidate may be accepted independently while the other
is retained-default. Memory warnings including the +3 GiB cached delta are
reported for #72 review rather than treated as a #72 qualification.

## Handoffs and dependencies

- **#64 decode fusion:** avoid shared projection/stack files
  (`candidate.py`, `decode_experiments.py`, `decode_profile.py`,
  `ordered_*.py` stay untouched); only `integration.py` has small hooks at the
  top import block, `Nano.__init__` before the 4K flag parse, `load_weights`,
  and `_eager_logits`/`_logits`. Rebase/retest combined layout/fusion flags
  before composition. Candidate methods do not replace other projection
  interfaces.
- **#65 prefill:** no prefill files changed; the same `compute_logits` path is
  used when prefill emits logits, so rerun prefill/short-context parity after
  rebase and use #55 fixtures for long-context coverage.
- **#68 MXFP4 experts:** publisher packed expert weights and arithmetic flags
  are untouched; qualification fixes arithmetic off and preserves BF16 head
  precision. Coordinate arithmetic selector conflicts if a later composition
  change couples them.
- **#72 memory limits:** cached mode adds exactly 3,221,225,472 bytes per rank
  (3 GiB) while retaining the 1.5 GiB BF16 head; fail-closed free-memory check
  occurs before allocation, but #72's measured admission limits and per-slot
  budget remain the deciding gate before promotion.
- **#55 TP2/MTP:** this runner is speculation-off TP1 on one MI210. Hand off
  two-die TP2 parity, MTP depth-one verification parity, accepted/rejected
  token/stop checks and whether depth-one MTP becomes cheaper or changes its
  break-even point to #55; shared target/draft head cache and multi-row shapes
  are implemented and CPU-tested here.
- **#69 C4 controls:** C4 controls at commit `9498a5d` / job `12272` are
  available for later C4 qualification, but simultaneous full 4K histories
  remain pending; no C4 full-history or long-context GPU result is claimed.
- **#77 qualification gate:** run the bounded runner on a claimed commit/image
  in both orders, review offline evidence, verify parity before timing, record
  peak memory against #72, and perform clean rollback before requesting review
  or promotion. Do not mark this draft ready without those results.
