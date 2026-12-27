# Nano profiling protocol and M2.47 profile block · 26 December 2026

**Original implementation by Mobocop.** This is the implementation protocol for
[issue #87](https://github.com/n1024829/vllm-mi250/issues/87) (M2.47) and the
dated place where the MI210 qualification record will be added. [Preliminary MI210 results](2026-12-27-nano-prefill.md)
cover both launch orders. Full qualification is still pending.

The deliverable is a reproducible, bounded breakdown of where Nano spends time
on one MI210 die, with separate prompt-prefill and steady-state decode
rankings. The runner does not modify serving defaults or configuration:
control is the ordered graph with convolution/SiLU, gated RMS and router off;
candidate enables the qualified `VLLM_CDNA2_NANO_CONV_SILU=1` +
`VLLM_CDNA2_NANO_GATED_RMS=1` pair. The router experiment stays off and the
MXFP4 stream stays off.

## Failure diagnosis and fix in `decode_profile.py`

Decode job `12306` returned `ValueError: Missing profiled output` in every
arm. The root cause is vLLM 0.35's default async scheduling for the `uni`
executor: `qualification.settings()` did not set `async_scheduling`, so
`SchedulerConfig.async_scheduling` defaulted to `True`,
`max_concurrent_batches` became 2 and `EngineCore.step_with_batch_queue()` ran.
The first step schedules a batch and returns `None`/an empty engine step while
filling the batch queue. The old warm-up loop passed that empty result to
`_consume_profile_rows()` and failed before the decode graph was profiled.

`decode_profile.capture_step()` now:

- treats empty engine steps only as bounded asynchronous queue-fill steps, and
  still requires three verified token-progress outputs before profiling;
- records empty and output step counts in the summary;
- requires the profiled step to return a non-empty, correctly tagged/prompted
  output with a valid committed prefix and new token progress;
- verifies a follow-up token from the batch executed during the profiled step
  when the request is still active, and fails closed if the profiled step or
  follow-up emits no token;
- requires a single labelled host step with finite GPU kernel activity, hashes
  the raw trace, deletes the raw trace and returns `available: false` with a
  reason (never timing fields) on any failure;
- keeps every profile `diagnostic_only` and separate from benchmark timings.

Regression tests cover observed asynchronous empty steps, incomplete/early
finishing requests, wrong request/prefix, no-token emission, missing kernels,
missing labelling, malformed/empty JSON and oversize traces, plus cleanup and
abort draining. `prefill_profile.analyse()` and the new focused timeline
analyser also fail closed on malformed, empty, unlabelled or wrong-chunk
traces.

## Runner and reviewer

`scripts/nano_profiling.py` is self-contained with `run` and offline `review`
subcommands. `run` follows the existing kit/manifest/identity procedure
(`run_4k.verify`, `qualification.inputs`/`worker_inputs`, wheel and checkpoint
digests), starts four fresh process arms in the declared and reverse orders
(`control-1, candidate-1, candidate-2, control-2`), enforces per-arm timeouts
with process-group cleanup, saves progress and writes arm evidence atomically.
Each arm loads one engine, verifies the frozen settings and flags, runs parity
before any timing, then uninstrumented timing trials, then diagnostic profiles.
Profiles never enter timing records (`profiled: false` everywhere in
parity/timing). Immediately after target checks and before the initial
dispatch snapshot, each arm resets dispatch state: it accepts only a coherent
idle fusion receipt (including an engine-warmed one or a single engine warmup
step with zero captures yet), invalidates the decode graph, zeroes the graph
replay, ordered prefill and fusion warmup/capture/replay/call counters while
preserving fusion flags and expected counts, and keeps experiment dispatch
off. MI210 attempt `12400` at `7a27abc`
failed after control-1 loaded because that reset was missing (initial
`prefill_count=40` and a changed graph capture state made the short-English
replay delta 5 instead of 6); it is a failed non-result. MI210 attempt `12403`
at `cbb1ff8` then passed parity but failed on the first timing request when
the decode graph recaptured after a capacity change (natural-3968 capacity
4,096 to short-english limit 128); it is also a failed non-result. Diagnostic
MI210 probe `12405` at `5ae6e64` failed before profiling because candidate-1's
engine-warmed `FusionDispatch` receipt was rejected instead of normalized at
arm start; it is a failed probe/non-result. Diagnostic probe `12407` at
`b2e00ef` completed candidate load/reset and all decode profiles, but all
prefill profiles exceeded the old 64 MiB trace bound and steady replay
kernels with conflicting names were over-attributed to `unattributed`; it is
a diagnostic non-result. Trace bounds were raised and ordered-sequence steady
attribution was added below.

### Fixtures

The runner reuses the M2.43 fixtures and the sealed/prefill fixtures without
adding inputs to Git:

| Workload | Prompt definition | Length + output cap | Locked identity |
|---|---|---|---|
| `short-english` | `nano_full.CASES["english"][1]`, raw Tekken IDs (no chat template) | 6 + 64, natural EOS | ID digest `dce399da7571a2a6912acf842e4b25e10961fe7d3da3e09b3ac1006b767f1128` |
| `short-code` | `nano_full.CASES["code"][1]`, raw Tekken IDs | 7 + 64, natural EOS | ID digest `c1b78c637f6b1e3a8ded3f8ba158805edc71a5f6e3d7a449182ea96a1c429947` |
| `boundary-4088` | `qualification.boundaries()` / repeated sealed prompts, identical to `nano_prefill_compare.repeated_prompt(4088)` and `performance.BOUNDARY_INPUT` | 4,088 + 8, ignore EOS | input digest `da0a6d7cd4d03bfa65931518e47b82be8a5cab1eb0992eba254ece6cedf5577f`; sealed output digest `670fab971ea71237baf9b2cc39b03eab472cf9f2ee9b42b2e17ced60ce31c853` |
| `natural-3968` | locked tokenizer encoding of the fixed `NATURAL_TEXT` passage repeated/truncated to 3,968 tokens (same fixture as `nano_prefill_compare.natural_prompt`) | 3,968 + 128, ignore EOS | text SHA-256 `dbb9b7ea3560e5dcb918123b80ee0b739211de8a7442659d7aca57976025c7e6`; token-ID prompt digest computed from the verified locked tokenizer and required identical across all four arms |

The five sealed short/long parity prompts are also checked through the existing
`qualification.inputs()` reference (`nano_full.CASES` aggregate digest
`85ae65aebc68b22179c875924791f67eeeafb767f49925ef91fe975ee9b2ae50`,
reference digest
`da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`). Natural
token IDs are not hardcoded because the locked tokenizer is only mounted on
the qualified runtime; the runner verifies `qualification.check_tokenizer`,
records the prompt digest and reviewer requires all arms and the fixture
definition to agree.

### Settings and dispatch gates

The frozen `qualification.settings(model, 0)` settings are used (TP1, BF16,
eager, max model length 4,096, 512 scheduled tokens, chunked prefill,
prefix caching off, no `speculative_config`, one MI210 gfx90a device). The
runner sets `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1`,
`VLLM_CDNA2_NANO_PREFILL_4K=1`, `VLLM_CDNA2_NANO_INDEX=scalar`, router off,
MXFP4 stream off, the arm's convolution/SiLU and gated-RMS values, and the
merged selectors explicitly off (`VLLM_CDNA2_NANO_VOCAB_HEAD=off`,
`VLLM_CDNA2_NANO_FINALIST=off`). It rejects removed prefill-tile flags and
clears other inherited `VLLM_CDNA2_*` variables; the target check also
requires `vocab_head_mode == "off"` with no finalist plan or dispatch active.

Before timing, each arm checks the existing short/long sealed parity (five
prompts at 8 decisions and two repeatable 64-decision passes, exact greedy IDs
and stops, chosen-token error at most `0.10` nat) and all four fixture parity
records. `short-english`/`short-code` must match the sealed long outputs;
`boundary-4088` must match the sealed input/output digests and length 8;
`natural-3968` must complete 128 tokens; fixture output digests, finishes and
lengths must match exactly across arms, first-two token IDs must match
exactly, and full fixture score vectors plus first-two score vectors must
match across arms within `0.10` nat. Each arm's first-decode digest is still
recorded and must match its own prefix/scores as evidence; an exact digest
match across arms is not required because score rounding within `0.10` nat
can change the digest. Every request checks exact
prefill dispatch deltas (0 for the short prompts, 320 for each long prompt),
graph replay deltas inferred from observed captures (first/new-limit request
minus warmup, later requests `length - 1` plus any one-row tail), and fusion
receipts: control arms must have no fusion object/counter/kernel; candidate
arms must show `conv` and `rms` true, expected `{conv: 32, rms: 32}`, exact
32/32 calls, idle/non-failed state, `warmups == captures`, and fusion replays
equal to graph replays. Review fails closed on any missing, duplicate or
mismatched arm, hardware/arch/count, compiler, wheel, manifest, identity,
checkpoint, flags, settings, dispatch, parity, timing, memory or profile
evidence, and on tampered outputs.

Rollback evidence is the fresh `control-2` process with both fusion flags `0`,
no fusion dispatch/receipt/counter, and the same parity/timed outputs as the
candidate. The runner does not modify serving defaults or configuration
(`report-only`), but `control-2` is only a fresh fusion-flags-off rollback; the
runner does not perform a full all-flags-cleared serving-default reload and
must not be described as proving one.

### Uninstrumented timing

After the four parity fixture requests, each workload uses one untimed
first-use warmup before its three timed trials. For each workload the arm
resets caches, invalidates the decode graph fail-closed without resetting
replay or fusion counters, and runs one scored warmup request with the same
prompt, cap and stop mode. This `timing-warmup` request is recorded under
`timing.warmups[case]` and validated for length, finish, digest, scores,
prefix, first-decode digest and dispatch continuity; it must show 1–2 graph
captures for the new workload capacity. The three following uninstrumented
timed trials are capture-free (`captures == []`) and are the only records used
for medians, ranges, deltas, ratios and warning flags. Each timed trial
records `ttft`, `prompt_tps`, `decode_tps`, `elapsed`, `output_tps`,
`last_token_time` and peak allocated bytes. Output digests, finishes and
lengths must match the parity fixture and across arms. Timing clears are
`(TRIALS + 1) * 4 = 16` per arm, so campaign clears are
`PARITY_CLEARS + TIMING_CLEARS = 19 + 16 = 35`. Review fails closed on missing
or invalid warmups, captures during timed trials, dispatch gaps or warmup and
timed output drift. The result action is `report-only`; no production default
is promoted here.

### Profiling protocol

Profiling is a separate post-timing diagnostic phase using
`timeline_profile.py` and `prefill_profile.py` labels. Raw Kineto JSON stays
only in a temporary directory and is explicitly bounded to 2 GiB, 8,000,000
trace events and 2,000,000 device kernels across the timeline, decode and
prefill helpers; there is no silent truncation, failure reasons include the
actual trace size or event/kernel count, and raw traces are hashed with
SHA-256 and deleted while summaries retain hashes and discard raw traces and
private prompts/tokens.

- **Prefill:** one prompt request with `max_tokens=1` is traced through all
  scheduled chunks. Host annotations carry the existing
  `nano/prefill/chunk-N/<phase>` spans (`target`, `gdp`, `attention`,
  `conv_rms`, `routed_ffn`) plus nested `nano/component/<bucket>` spans.
  Required chunks, chunk row counts and target spans must match
  `prefill_profile.expected(length)` / budget geometry (511, 512, 513, 2048,
  2049, 3968, 4088 are covered by existing helper tests; the runner uses
  6/7-token short prompts and the 4,088 and 3,968 fixtures).
- **Decode:** a fresh request after cache clear and graph invalidation
  isolates three things in separate evidence: (1) graph capture host time
  from `torch.cuda.graph` contexts (`graph_capture.host_seconds`, count,
  total ms and per-step replay/body-call/token evidence validated for types,
  ranges and sum consistency), (2) the first-decode warmup trace with
  component annotations, kernel-name mapping and an emitted ordered
  per-kernel `(kernel_name, component)` sequence using the same attribution
  logic, and (3) a steady-state graph-replay trace. When the steady replay has
  the same event count and ordered compute sequence as the
  first-decode trace, each replay kernel receives its capture component by
  position. Both traces use device start time. Job 12419 showed a ROCm
  buffer copy at the position of an indexing kernel on both short inputs.
  Job 12422 showed a buffer fill beside a GEMM. Match the runtime operations
  `__amd_rocclr_copyBuffer.kd` and `__amd_rocclr_fillBufferUnAligned.kd`
  separately. Job 12502 found two fewer fills and two more copies on
  replay, with the entire compute sequence unchanged. Admit only identical
  counts or this specific difference. Both operations remain in `other`.
  Preserve their positions and summed durations per name. Verify the SHA-256
  of the ordered compute names independently during offline review.
  All other kernels must match in order
  (`sequence_aligned: true`, `mapping_source: "capture-sequence"`);
  `kernel_mapping` from capture is retained (with conflicting names still
  transparently listed in `mapping_conflicts` and mapped to `unattributed`)
  so first-decode and steady-state mapping equality still validates. Any
  ordered-sequence mismatch fails the profile closed as unavailable with a
  clear reason. For count or order mismatches, `unaligned_replay` retains
  only diagnostic totals, top kernels and trace metadata. It has no component
  assignments or verified follow-up. The offline reviewer rejects the arm.
  Outside sequence-aligned evidence the deterministic name fallback remains
  explicit and reports `unattributed`/`other` rather than hiding unknown
  kernels. A possible graph-capture step runs
  only under `performance.capture_times`, with no active Kineto profiler or
  export, to avoid profiling HIP graph capture; capture host seconds, step,
  replay delta, body calls and token progress are still recorded. Every
  profiled engine step is bounded and empty steps are never accepted as
  verified progress; exchange of first-decode, capture and steady-state
  traces is recorded with replay deltas and token progress, and a post-steady
  follow-up token must be verified by actual token progress (a request that
  ends at steady state fails closed as unavailable).
- **Decode profile sampling:** diagnostic decode requests use
  `ignore_eos=True`, record the actual `max_tokens`/`budget`, `ignore_eos`,
  prompt length, 4,096 context limit/remaining and stop mode, and clamp the
  budget to remaining context (`boundary-4088` gets 8 tokens,
  `natural-3968` gets 16; insufficient context or budget fails closed).
  Summaries record finish, abort/cleanup and prefill/decode/token progress
  evidence, and a valid profile requires at least three decode tokens.
- **Attribution:** components are `projections`, `gdp`, `sparse_attention`,
  `routing`, `mxfp4_experts`, `vocabulary_head`, `conv_rms`, `other` and
  `unattributed`. Summaries report host step/prefill time in milliseconds
  (and microseconds for exact trace arithmetic), summed kernel time,
  interval-union busy time, uncovered host gaps (top gap rows,
  total count, max gap), launch counts, family buckets, top kernels, and each
  component's share of host step time, kernel sum and busy time. Overlap
  (`summed - union busy`) and outside-chunk kernels are explicit. Host gaps
  are interval gaps in the traced step/prefill window, not proof of a single
  stall cause. Sequence-aligned steady replay preserves per-launch component
  attribution through duplicate and conflicting generic kernel names instead
  of collapsing them into `unattributed`.
- **Byte estimates:** ROCm/Kineto traces do not provide hardware performance
  counters here; every summary explicitly declares
  `hardware_counters.measured: false`. Separate
  `traffic_estimates` use `method: "shape-dtype-estimate"` with
  `measured_hardware_counters: false` and state their limits. They count
  logical operand traffic from model shapes/dtypes for dense projections,
  GDP recurrent state and q/k IO, sparse-attention index/cache/scratch traffic
  (cache page 660 B, selected KV 528 B, `TOP=2048`, 4,096 index width), router
  gate/bias traffic, 10 selected MXFP4 experts per row per MoE layer
  (3,342,336 B per expert slot across W1/W2 and scales), the BF16 vocabulary
  head per emitted token, and residual/wide-stream traffic. They exclude
  cache reuse, alignment, allocator scratch and memory-system transactions;
  they are upper-bound logical byte estimates, never measured counters. Both
  trace summaries and runner profile blocks carry these limits explicitly and
  review fails closed if their method, counter marker or limits drift.

### Ranking methodology

For each stage and arm, components are ranked by measured GPU busy time
(interval union), then summed kernel time, with launch counts and share of
host step/prefill time. Steady-state decode rankings use ordered-sequence
attribution aligned to the first-decode capture so repeated generic kernel
names retain their per-launch component rather than inflating `unattributed`.
Time-saving potential is explicitly defined as what would be saved if a
component's GPU work were reduced by 25%:

- direct busy-time potential (`saving_25pct_busy_us`) and its percentage of
  the measured host step (`saving_25pct_host_pct`), a lower-bound estimate
  when work overlaps other kernels;
- summed kernel potential (`saving_25pct_summed_us`), an upper-bound estimate
  before accounting for overlap.

The report will use these measured shares to rank leading costs and map them
to follow-up issues: [#73](https://github.com/n1024829/vllm-mi250/issues/73)
host gaps/runtime overhead, [#77](https://github.com/n1024829/vllm-mi250/issues/77)
vocabulary head, [#78](https://github.com/n1024829/vllm-mi250/issues/78)
residual read/normalisation/write chains, [#79](https://github.com/n1024829/vllm-mi250/issues/79)
fusion promotion/composition and
[#80](https://github.com/n1024829/vllm-mi250/issues/80) single-request kernel
finalists. The byte estimates are a second, clearly separated lens for
memory-bound decisions and never replace measured kernel/host time.

## C4 / four-request coverage

Four-request C4 profiling and timing are **pending and gated** on the #69
isolation checks and a verified four-slot control. Handoff reference:
[PR #69](https://github.com/n1024829/vllm-mi250/pull/69) four-slot control
comment/job `12350` at `10a8f76`/`329e6358` for short four-request controls.
Those are controls/handoff only; this report claims no C4 result and no C4
speedup. Single-request C1 coverage is the scope of the current runner.

## Pending MI210 qualification record

These fields are deliberately marked **PENDING** and must be replaced only
from a completed MI210 job and offline review:

| Field | Status |
|---|---|
| Tested commit / code SHA | PENDING |
| Branch | `dev/nano-profiling` (rebased onto `d119de3` with #82/#83 merged; code commit PENDING) |
| Pinned SIF SHA-256 | PENDING |
| Built/kit wheel SHA-256 and name | PENDING |
| Kit manifest SHA-256 | PENDING |
| Checkpoint revision/files/reference/plan/prompts identity | PENDING (use verified kit identity; reference expected `da55a415...`) |
| MI210 device/arch/runtime/compiler | PENDING (one MI210 gfx90a) |
| Slurm job ID, start/end, exit `0:0` | PENDING |
| Runner elapsed / cleanup confirmation | PENDING |
| Parity max chosen-token error / signatures | PENDING |
| Dispatch receipts and capture/replay counts | PENDING |
| Prefill/decode profile trace SHA-256s and rankings | PENDING |
| Uninstrumented timing medians/ranges both orders | PENDING |
| Rollback (fresh `control-2`, fusion flags off) | PENDING (does not claim an all-flags-cleared serving-default reload) |
| Raw-trace deletion / private evidence paths | PENDING |

## Reproduction commands

From a clean checkout of the tested commit inside the pinned MI210 image,
with the verified kit mounted read-only and a fresh private output directory:

```sh
python -m scripts.nano_profiling run MODEL KIT MANIFEST_SHA256 OUTDIR \
  --timeout 3600
python -m scripts.nano_profiling review OUTDIR > review.json
```

`run` is expected to take roughly 45–75 MI210 minutes for four fresh engine
loads, parity, 12 timed trials plus four untimed first-use warmup requests per
arm (16 timing clears; 35 total clears), and prefill/decode profiles on the
four fixtures; allow 90 minutes with margin and a 3,600 s per-arm timeout.
Run only on `--partition=MI210`, one GPU, TP1, prefix reuse off, speculation
off. Suggested Slurm pattern on the login host (operator supplies the signed
paths and approved job budget; never run GPU work on the login host):

```sh
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=01:30:00 --no-requeue --output="$SCRATCH/nano-profiling-%j.log" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${SLURM_JOB_PARTITION:-} == MI210 ]]
test "$(git rev-parse HEAD)" = "${HEAD_SHA:?}"
test -z "$(git status --porcelain)"
sha256sum "$SIF"
apptainer exec --rocm --cleanenv --env MANIFEST_SHA256="$MANIFEST_SHA256" --pwd /study \
  --bind "$MODEL:/models:ro,$MODEL/tekken.json:/nano-tokenizer/tekken.json:ro,$MODEL/config.json:/nano-tokenizer/config.json:ro,$KIT:/kit:ro,$SCRATCH:/scratch,$PWD:/study:ro" \
  "$SIF" bash -seu <<'RUN'
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$HF_HOME"
python -m scripts.nano_profiling run /models /kit "$MANIFEST_SHA256" /scratch/study \
  --timeout 3600
python -m scripts.nano_profiling review /scratch/study > /scratch/review.json
RUN
JOB
```

`--cleanenv` resets the container environment, so `MANIFEST_SHA256` is passed
with `--env` and cache/offline variables are exported inside the container
against the bound `/scratch`; the host does not rely on exported variables
surviving into Apptainer. The reviewer is offline and uses no GPU. It fails
closed on missing,
duplicate, unknown, mismatched or tampered evidence, unavailable profiles,
wrong dispatch or parity drift, bad timing/memory values and missing
explicit byte-estimate limits. Preserve logs, hashes and review JSON
privately outside Git; raw traces are hashed and discarded by the runner.
After qualification, remove temporary sandboxes/images per the repository
cleanup rules. Rollback evidence is the verified fresh `control-2`
fusion-flags-off process with unchanged parity and timed outputs; the runner
does not change serving defaults/configuration and does not run a full
all-flags-cleared serving-default reload check.
