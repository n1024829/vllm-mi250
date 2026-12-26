# M2.62 · Nano vocabulary head projection experiments · 25 December 2026

**Status: MI210 qualification complete · 26 December 2026.**
`cached_fp32` is accepted as an opt-in, default-off candidate under
[#77](https://github.com/n1024829/vllm-mi250/issues/77). The rejected
`tiled_bf16` GPU path was removed after qualification. This branch keeps the
flag unset/`off` by default, preserves main's ordered path and serving
defaults, and claims no default or serving-profile change. The MI210 results
apply to tested head `51aa0a7e72c9be3b4f2d0131dd9665ae55b95d9a` rebased on
`main` `632a74c`; the later cleanup that removes the rejected kernel path is
CPU/offline-only and makes no new GPU claim.

## Provenance and hypothesis

The original `Nano._logits` path splits the BF16 publisher head
`lm_head.weight` into 64 vocabulary tiles of 4096 rows, calls `tile.float()`
for every projection call, and concatenates the FP32 outputs. Decode repeats
that conversion and reread for every token; candidate `_eager_logits` also
splits MTP verification rows and repeats it per row. The hypothesis was that
the vocabulary head is a material decode/verification cost and that:

1. a derived FP32 head prepared once at load removes the per-token conversion
   and split loop while retaining the publisher BF16 buffer and address; or
2. a tiled BF16-load/FP32-accumulate kernel reads publisher BF16 weights once
   into registers and accumulates FP32 logits with deterministic lane order.

Both candidates were isolated behind one selector and left publication
weights, greedy IDs, stops, log-probability handling, sampler, MTP proposal
logic, graph identity and TP2 collectives unchanged. The first candidate was
accepted on the bounded MI210 probe below. The second candidate received
`retain-default` in review because it regressed decode in both orders; its
production path was then removed while `off` remains the default and
fallback. The open [#87](https://github.com/n1024829/vllm-mi250/issues/87)
full-step profiling work remains the owner of vocabulary-head share
attribution; this document claims no measured vocabulary share profile.

## MI210 qualification · 26 December 2026

### Job, identity and raw evidence

Slurm job `12363` (`pr82-vocab-51aa0a7`) ran on partition `MI210` on
`electra025` with 4 CPUs and 1 GPU, submitted/started
`2026-12-26T10:58:20` and ended `2026-12-26T11:43:14`: `COMPLETED`, exit
`0:0`, wall time `44m54s`. It requested and verified one MI210
`gfx90a:sramecc+:xnack-` device. Software was torch `2.13.0+rocm10.1.0`,
vLLM `0.35.0+rocm101`, HIP `7.16.26385`, Triton `3.8.0` and Triton
distribution `3.8.0+git669b31ac.rocm10.1.0`.

| Item | Identity |
|---|---|
| Tested head | `51aa0a7e72c9be3b4f2d0131dd9665ae55b95d9a` |
| Rebased main | `632a74c` |
| Checkpoint revision | `734979ee6f2e51b194a223139ce58b00f7a6dde2` |
| Checkpoint files digest | `c51846cb549fbfe78103434dd5c9849c953f19e37b31d64aa87a10043961a5d1` |
| Reference digest | `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317` |
| Plan digest | `3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d` |
| Prompts digest | `076bef3d5b2b8e8dc4bdea0069ae5fcda92d8182fcd36ae2df133698b5b64b63` |
| Identity digest | `9b870f722a7716b46a7fc4bb697b90d5ab3c346c057f071f24adcb929ee6e7a2` |
| Kit manifest SHA-256 | `9419f1ee9a3edf6daef86005a653408681a8e7a71bc980d3c4b61138bfe64f87` |
| Kit wheel SHA-256 | `0216ec2bfc2f29d81d10ccb49fdf64082b74c8274885c776aeb89200d47b3f14` |
| Build-log wheel SHA-256 | `4a5ec90c395e85c5872eb5c38b2a08e6b3d73a726d489a802dad2869dfde0a71` |
| SIF SHA-256 | `2c5c072259a45327fa7d6c937e4937ab8e41118276984d0795d51370fba12c55` |
| Offline review JSON SHA-256 | `f7366034828e54e89256c2d361068106ae582670401748b86e681a13eb3f032b` |
| Tokenizer digest | `68ed8d416ebe4318bfa92e258ece5e0167053153f34599ee684d97250a7e5f88` |
| Inputs digest | `85ae65aebc68b22179c875924791f67eeeafb767f49925ef91fe975ee9b2ae50` |

Raw evidence is kept outside Git under
`/home/mbayes/gpu-work/runs/pr82`: `scratch-51aa0a7/study/*` (six arm JSON
files, logs, `identity.json` and `summary.json`), `review-51aa0a7.json`,
`slurm-51aa0a7-12363.{out,err}`, build/prepare-kit logs, wheel/kit/SIF hash
files and the preserved non-result attempts `attempts/12360` and
`attempts/12361`. The raw tiled negative evidence and review JSON remain
preserved outside Git.

### Arms, clears, dispatch and head receipts

Six fresh-process arms ran in the order `off-1`, `cached-1`, `tiled-1`,
`tiled-2`, `cached-2`, `off-2` (ABBA-style paired orders for each candidate
against `off`). Each arm completed 21 cache clears, every clear returning 72
cache objects: 15 parity clears (short pass plus two clean long passes over
five sealed prompts) and 6 timing clears (three trials for each of English and
code). All arms ran the ordered TP1 target in the 4K single-row decode graph
with `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1`,
`VLLM_CDNA2_NANO_PREFILL_4K=0`, fusion, router-experiment, MXFP4 stream and
arithmetic switches all `0`, default Petit/single/expert layout, no draft
layers, prefill off, observer absent and no fusion or experiment dispatch.

| Arm mode | Head receipt (`head.mode`; probe shape `[2, 262144]`) | Peak bytes |
|---|---|---:|
| `off` | `cache_present=false`, `cache_bytes=0`, `persistent_excluded=false`, `source_valid=false`, `kernel_loaded=false`, `weight_unchanged=true` | 58,238,894,592 |
| `cached_fp32` | `cache_present=true`, `cache_bytes=3,221,225,472`, `persistent_excluded=true`, `source_valid=true`, `kernel_loaded=false`, `weight_unchanged=true` | 61,176,176,640 |
| `tiled_bf16` (removed after qualification) | `cache_present=false`, `cache_bytes=0`, `persistent_excluded=false`, `source_valid=false`, `kernel_loaded=true`, `weight_unchanged=true` | 57,871,065,088 |

Parity passed the `0.10` nat bound for every arm. Overall maximum error was
`0.05749177932739258` for `off` and `cached_fp32`; `tiled_bf16` was
`0.05748271942138672`. The long-pass parity signatures were repeatable:
`064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`
for both `off` and `cached_fp32`, and
`c35f7ae6d7625e4a22d867d3847596b08f79dcdda0eba58623bd0474ccd46fca`
for both `tiled_bf16` arms. Timed outputs were identical across arms and
repeats: English `d3d193d60b96e500329227d08d6e460eca63b517ca68d9038c6088164b2425f9`
and code `7b7262117374a373b7718374fc84827fe49c88aa171bd9dcd44e29c745cf0f27`,
both finish `length` with length 64.

### Cached FP32 result

Offline review action was `accept`; decisions were
`cached_fp32 = accept` and `tiled_bf16 = retain-default`. Cached FP32 decode
improved in both launch orders and both timed prompts, with TTFT and elapsed
time lower and prompt rate higher in every pair. Tables give median
(min–max) over three trials, with ratios candidate/off from the review JSON.
Units: `decode_tps` and `prompt_tps` are tokens/s; `ttft` and `elapsed` are
seconds.

**Order off-first (`off-1`, `cached-1`)**

| Prompt | Metric | Off median (min–max) | Cached median (min–max) | Ratio candidate/off |
|---|---|---:|---:|---:|
| english | decode_tps | 13.190534 (13.189301–13.193002) | 14.244082 (14.243477–14.246566) | 1.079872 |
| english | ttft | 0.854318 (0.853765–0.854694) | 0.759931 (0.758917–0.760771) | 0.889518 |
| english | prompt_tps | 7.023149 (7.020057–7.027697) | 7.895458 (7.886738–7.906000) | 1.124205 |
| english | elapsed | 5.630024 (5.629979–5.630984) | 5.182863 (5.182037–5.182930) | 0.920576 |
| code | decode_tps | 13.192226 (13.189356–13.194005) | 14.242794 (14.241151–14.244910) | 1.079635 |
| code | ttft | 0.985302 (0.983159–0.985334) | 0.874587 (0.873876–0.874762) | 0.887634 |
| code | prompt_tps | 7.104422 (7.104188–7.119907) | 8.003774 (8.002179–8.010289) | 1.126590 |
| code | elapsed | 5.760932 (5.758116–5.761943) | 5.297264 (5.297207–5.298603) | 0.919515 |

**Order candidate-first (`cached-2`, `off-2`)**

| Prompt | Metric | Off median (min–max) | Cached median (min–max) | Ratio candidate/off |
|---|---|---:|---:|---:|
| english | decode_tps | 13.277610 (13.277215–13.280312) | 14.288104 (14.287981–14.291520) | 1.076105 |
| english | ttft | 0.863452 (0.863206–0.864088) | 0.693375 (0.693071–0.695250) | 0.803026 |
| english | prompt_tps | 6.948851 (6.943738–6.950832) | 8.653332 (8.629986–8.657117) | 1.245290 |
| english | elapsed | 5.608105 (5.607380–5.609121) | 5.102679 (5.101322–5.104591) | 0.909876 |
| code | decode_tps | 13.279357 (13.279097–13.279965) | 14.290451 (14.287380–14.291100) | 1.076140 |
| code | ttft | 0.997174 (0.994111–0.998729) | 0.797537 (0.797523–0.798583) | 0.799797 |
| code | prompt_tps | 7.019839 (7.008906–7.041470) | 8.777023 (8.765528–8.777172) | 1.250317 |
| code | elapsed | 5.741236 (5.738473–5.742994) | 5.206102 (5.205917–5.208111) | 0.906791 |

Peak memory increased in both orders: cached `61,176,176,640` bytes versus off
`58,238,894,592` bytes, delta `+2,937,282,048` bytes, ratio `1.050435`. The
explicit derived FP32 cache is `3,221,225,472` bytes. Review warnings therefore
record the peak memory increase for `cached_fp32` in both orders; there were no
TTFT, prompt-rate or elapsed-time regression warnings for this candidate.
Memory admission remains the #72 gate below.

### Rejected tiled BF16 result and production removal

The tiled candidate improved TTFT and prompt rate but regressed decode in both
orders and prompts, and elapsed time regressed in candidate-first order. Its
peak memory was `57,871,065,088` bytes, delta `-367,829,504` bytes versus off,
ratio `0.993684`. Tables use the same median (min–max) convention.

**Order off-first (`off-1`, `tiled-1`)**

| Prompt | Metric | Off median (min–max) | Tiled median (min–max) | Ratio candidate/off |
|---|---|---:|---:|---:|
| english | decode_tps | 13.190534 (13.189301–13.193002) | 12.970906 (12.970744–12.971216) | 0.983350 |
| english | ttft | 0.854318 (0.853765–0.854694) | 0.705423 (0.702499–0.706176) | 0.825715 |
| english | prompt_tps | 7.023149 (7.020057–7.027697) | 8.505539 (8.496463–8.540936) | 1.211072 |
| english | elapsed | 5.630024 (5.629979–5.630984) | 5.562373 (5.559563–5.563303) | 0.987984 |
| code | decode_tps | 13.192226 (13.189356–13.194005) | 12.971639 (12.967501–12.974290) | 0.983279 |
| code | ttft | 0.985302 (0.983159–0.985334) | 0.810103 (0.807279–0.811088) | 0.822188 |
| code | prompt_tps | 7.104422 (7.104188–7.119907) | 8.640873 (8.630387–8.671107) | 1.216267 |
| code | elapsed | 5.760932 (5.758116–5.761943) | 5.666885 (5.665618–5.666894) | 0.983675 |

**Order candidate-first (`tiled-2`, `off-2`)**

| Prompt | Metric | Off median (min–max) | Tiled median (min–max) | Ratio candidate/off |
|---|---|---:|---:|---:|
| english | decode_tps | 13.277610 (13.277215–13.280312) | 12.946593 (12.936971–12.947045) | 0.975070 |
| english | ttft | 0.863452 (0.863206–0.864088) | 0.781147 (0.779215–0.781526) | 0.904679 |
| english | prompt_tps | 6.948851 (6.943738–6.950832) | 7.681013 (7.677289–7.700055) | 1.105364 |
| english | elapsed | 5.608105 (5.607380–5.609121) | 5.647733 (5.647183–5.649041) | 1.007066 |
| code | decode_tps | 13.279357 (13.279097–13.279965) | 12.946832 (12.942862–12.948851) | 0.974959 |
| code | ttft | 0.997174 (0.994111–0.998729) | 0.903035 (0.901905–0.903738) | 0.905594 |
| code | prompt_tps | 7.019839 (7.008906–7.041470) | 7.751636 (7.745606–7.761353) | 1.104247 |
| code | elapsed | 5.741236 (5.738473–5.742994) | 5.769148 (5.767261–5.771344) | 1.004862 |

Review warnings recorded candidate-first elapsed regressions for English and
code (`1.007066` and `1.004862`). The decision was `retain-default`, and the
post-qualification cleanup removes the rejected production path:
`src/vllm_cdna2/models/mistral5_nano/vocab_head_kernel.py`, the
`TILED_BF16` mode and reference helper, the production kernel helper test,
the runtime compile/interpreter tests and the tiled runner arms are deleted.
`VLLM_CDNA2_NANO_VOCAB_HEAD=tiled_bf16` (and every other value except
unset/`off`/`cached_fp32`) now fails closed before model allocation, no
kernel module is importable, and the reviewer rejects removed tiled arms as
unknown. The negative GPU evidence and raw files above remain preserved
outside Git; this cleanup has CPU/offline evidence only and no new GPU result.

### Failed non-result attempts and cleanup

Slurm jobs `12360` and `12361` failed before model load because `sbatch`
started outside the Git checkout (`fatal: not a git repository ...`). They are
non-results, not failed qualification arms; their logs are preserved under
`attempts/12360` and `attempts/12361`. Job `12363` is the only qualification.
Post-qualification cleanup records the SIF SHA-256 above and removes the
10.1 GB SIF image plus temporary caches; hash files, raw JSON/log evidence and
the non-result attempt logs remain outside Git.

The cleanup head after tested head `51aa0a7` also adds this stale-cache
pointer guard (cache data/storage pointer plus cache layout metadata in source
validation), so swapping `fp32_weight` for a fresh same-shape/device FP32
tensor fails closed. No new GPU result is claimed for this cleanup: the tested
candidate code head remains `51aa0a7`, and the qualified cached forward path
and default `off` behavior are unchanged.

## Flag contract

`VLLM_CDNA2_NANO_VOCAB_HEAD` is read once during `Nano.__init__`, before any
weight-bank or graph allocation, and captured on the model instance:

| Value | Meaning |
|---|---|
| unset or `off` | Original split-head `tile.float()` path, bit-for-bit unchanged. No derived buffer, cache metadata, kernel import or allocation. |
| `cached_fp32` | Prepare one derived non-persistent FP32 head buffer at target weight load and project through `F.linear(hidden.float(), cache)`. |

Any other value, including the removed `tiled_bf16`, raises `ValueError`
before model buffers are allocated. Invalid existing Nano 4K, graph, prefill,
layout, fusion, experiment, MXFP4 stream or arithmetic flag values continue to
fail through their existing parsers; the new candidate does not silently
override them. Existing layout, fusion, router-experiment, MXFP4 stream and
arithmetic switches are orthogonal because they never change the publisher
output head. The qualification runner rewrites all `VLLM_CDNA2_*` variables
and holds fusion, router experiment, MXFP4 stream and arithmetic controls at
`0` with default Petit/single/expert layout.

The cached candidate requires a two-dimensional contiguous publisher BF16 head
and two-dimensional contiguous BF16/FP32 hidden rows with a matching width and
`1..512` rows. Wrong dtype, non-contiguous layout, wrong width, empty batches
or more than 512 rows fail closed. The original `off` path keeps its previous
acceptance and fallback behavior. No removed-kernel mode or import remains in
`vocab_head.py` or `integration.py`.

## Cached FP32 head contract (`cached_fp32`)

- `vocab_head.prepare` creates a new `torch.float32` copy of the BF16 head
  during `Nano.load_weights`, after `lm_head` exists and before the ordered
  target or graph is built.
- The derived tensor is registered on `lm_head` as `fp32_weight` with
  `persistent=False`; `state_dict()` still contains only `weight`. It never
  replaces, aliases or mutates `lm_head.weight`; the BF16 tensor object,
  storage and `data_ptr()` are preserved for `DecodeGraph` identity and
  `lm_head.weight` address checks.
- Source/cache metadata records the BF16 data pointer, version, shape, dtype,
  device and stride plus the cache data/storage pointers, version, shape, dtype,
  device and stride. Weight or cache mutation, replacing the head weight or
  replacing `fp32_weight` with a fresh same-shape/device FP32 tensor, missing
  metadata or a repeated preparation fails closed instead of silently serving
  stale logits. `release()` drops derived state only for explicit
  lifecycle/rollback tests; production rollback is a restart with a new engine.
- Before allocating, the required derived bytes are computed explicitly and
  compared with device free bytes (`torch.cuda.mem_get_info` on CUDA; CPU test
  stand-ins can inject availability). Insufficient headroom raises
  `MemoryError` naming the required bytes before allocation; allocation
  failure is also converted to `MemoryError`. No allocation or free-memory
  query occurs when the mode is `off`.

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

## Preservation and parity contract

- Publisher precision: BF16 `lm_head.weight` and all checkpoint/lock data stay
  unchanged; only a derived non-persistent FP32 buffer is added when selected.
  No optimizer, state-dict or serialization change.
- Greedy tokens, stop/finish decisions, score handling and sampler remain
  owned by stock vLLM. The acceptance parity gate is exact greedy IDs/stops
  and every chosen-token log-probability error at most `0.10` nat, matching
  the repository's existing Nano gate.
- MTP verification parity: candidate `_eager_logits` keeps the serial per-row
  split only for `off`; cached mode projects verification rows in one call
  without changing proposal logic. The draft model shares the target
  `lm_head` object, so the target-prepared cache is shared without a second
  allocation. CPU tests cover 1–4-row MTP shapes and shared-head draft logits;
  MI210 qualification is speculation-off TP1, and GPU MTP verification
  remains a #55 handoff.
- TP1/TP2: the head is local on each rank and the projection adds no
  collective or reduction. TP2 local semantics are covered by CPU duplicate
  head determinism tests; two-MI210 TP2 qualification remains with #55
  (two-rank startup is verified in #51). The MI210 qualification here is TP1
  only.
- DecodeGraph: `lm_head.weight` address is unchanged, so existing graph
  identity/replay checks remain valid; the cached buffer is stable after load.
  Job `12363` exercised the single-row ordered target graph on one MI210 with
  fusion and router-experiment switches off. No long-context or multi-request
  graph qualification is claimed.

**Scope limits:** the MI210 result is TP1, single-request, short English/code
graph decode (64 generated decisions, 8-decision short parity, five sealed
parity prompts, default layout, prefill/fusion/router/MXFP4/arithmetic off).
It claims no MTP, TP2, long-context, prefill, multi-request, serving-default
or MI250 result.

## Rollback

1. Unset `VLLM_CDNA2_NANO_VOCAB_HEAD` or set it to `off`; restart the engine
   with fresh caches/graphs. (Nano intentionally forbids weight reload in an
   existing bank.)
2. Confirm `target.vocab_head_mode == "off"`, no `fp32_weight`/cache metadata
   on `lm_head`, no `vocab_head_kernel` module exists or is imported, and the
   original split-head path outputs the control tokens/scores. Job `12363`
   contains the paired `off-1`/`off-2` fresh-process control arms with matching
   parity signatures and timed output digests before and after the candidates.
3. On device, repeat the control parity and remember the original path is the
   default; no serving YAML, model registration or publisher checkpoint changes
   are part of this branch.

## CPU and offline evidence

Local environment: Python 3.11.3, CPU PyTorch `2.13.0.dev20260516+rocm7.2`,
Triton 3.7.0, pytest 9.0.3, Ruff 0.14.10; vLLM and `transformers` are not
installed in this checkout, so focused tests were run with `--noconftest` and
the integration binding file was exercised with a temporary local
`transformers` stand-in that was removed afterwards. This is not the pinned
runtime image; CI was not run for this cleanup. The MI210 qualification in job
`12363` is the GPU result; the cleanup commit adds no new GPU result.

| Check | Result |
|---|---|
| CPU selector, memory-cost, offline runner/reviewer and controller tests (`tests/cpu/test_nano_vocab_head.py`) | 19 passed |
| Draft cache lifecycle, stale detection, cache replacement, removed-mode fail-closed, MTP multi-row, TP2 local tests (`tests/draft_cpu/test_nano_vocab_head.py`) | 15 passed |
| Runtime removed-kernel, selector rejection and light-import checks (`tests/runtime_cpu/test_nano_vocab_head.py`) | 4 passed |
| Integration binding checks (`tests/draft_cpu/test_nano_binding.py`, whole file with temporary local `transformers` stand-in) | 11 passed |
| Focused existing decode graph / throughput regression tests | 24 + 16 passed |
| Focused main decode-fusion runner regression (`tests/cpu/test_nano_decode_fusion_runner.py`) | 22 passed |
| Ruff check/format (whole checkout), `.github/hygiene.py`, `.github/whitespace.py` on changed text files, `git diff --check` | passed; the pre-existing tracked fixture `tests/fixtures/nano-4k/original.json` fails a whole-tree whitespace run |
| MI210 qualification (job `12363`, tested head `51aa0a7`) | **passed; cached_fp32 accepted, tiled rejected and removed** |

Focused CPU/draft/runtime coverage includes: flag default/values/invalid values
including removed `tiled_bf16` rejection before allocation; no cache allocation
or kernel module import when `off`; cached buffer `persistent=False`,
storage/address stability, weight/cache mutation, cache buffer replacement and
stale source rejection,
memory guard fail-closed; original path exactness; cached multi-row/MTP-shaped
behavior; TP2 duplicate-rank local determinism; removed kernel module
non-existent and non-importable; integration validation before bank allocation
and shared draft head; runner/reviewer cached-only ABBA ordering, tamper
rejection, removed tiled-arm rejection, identity/flags/head receipt checks,
main fusion/router/MXFP4 control-flag rewriting and rejection, timing/memory
summaries and failure stop.

## MI210 qualification runner and reviewer (cached-only ABBA)

`scripts/nano_vocab_head.py` is self-contained and depends only on modules on
the rebased main (`run_4k`, `qualification`, `nano_full`,
`qualification_worker`, `decode_graph`, `integration`, and the default
`candidate`/`layout` parsers); it does not import #64/#65/#68 profiling or
experiment modules (`decode_profile.py`, `decode_experiments.py`,
`ordered_router_fused.py`) or any removed stack/writer path.

Run (`MODEL`, `KIT`, `MANIFEST_SHA256` follow the existing Nano kit procedure;
use one MI210 gfx90a allocation, four CPUs and the pinned wheel/image). `MODEL`
is the locked Nano checkpoint directory, with `config.json` and `tekken.json`
mounted as the two-file `/nano-tokenizer` namespace required by `q.settings`.
`KIT` is the verified existing Nano 4K kit containing `nano-plan.json`,
`original.json`, `reference.json`, the pinned wheel, `nano-4k.sh`, `nano-4k.yaml`
and `manifest.json`; `MANIFEST_SHA256` is the SHA-256 of that manifest, whose
runtime, wheel and file digests are re-verified before each arm. `OUTDIR` must
be new or empty; keep raw evidence outside Git:

```sh
python -m scripts.nano_vocab_head run MODEL KIT MANIFEST_SHA256 OUTDIR
python -m scripts.nano_vocab_head review OUTDIR
```

The accepted cached-only runner has four fresh-process arms in order `off-1`,
`cached-1`, `cached-2`, `off-2` (ABBA paired orders for cached versus off; per-arm
timeout 1800 s). It has not been re-run on GPU after the tiled removal, so no
new GPU duration is claimed for the four-arm runner; the six-arm qualification
job `12363` above took 44m54s. The child verifies the kit/identity/checkpoint,
one MI210 gfx90a device, fixed default Petit/single/expert layout, fusion off,
router experiment off, MXFP4 stream off, arithmetic experiments off, prefill
off and `target.vocab_head_mode`, and rejects unexpected fusion or experiment
dispatch attributes. It verifies the head receipt (no cache when off; exact
derived bytes, persistent exclusion and source validity when cached), asserts
the removed `vocab_head_kernel` module is never imported, keeps a small BF16
weight sample to prove no publisher mutation, then runs short 8-decision and
two clean 64-decision parity passes over the five sealed cases, followed by
three unscored 64-token English/code timed trials with cache resets. The child
resets and asserts decode graph state (`invalidate()`, `replay_count == 0`, no
owner or failure) before tokenizer/parity work, but that graph-reset assertion
is not serialized in the arm JSON. Evidence records flags, head receipt,
cache-clear counts, parity errors/signatures/outputs, timed metrics and peak
memory. A host-set `ROCR_VISIBLE_DEVICES` is preserved (defaulting to `0` only
when absent) while one gfx90a device is required.

`review` is offline and imports no GPU runtime. It fails closed on missing,
duplicate, unknown or mismatched arms/identities/hardware/wheels/checkpoints,
wrong flags/head receipts, non-repeatable or out-of-bound parity, timed output
drift, invalid clears or malformed timing/memory, then reports medians/ranges,
cached speedups/deltas, peak-memory deltas (including the explicit cached
bytes), the cached decision and warnings. `accept` requires a strictly higher
decode-tps median in both launch orders for both timed prompts. Removed tiled
arms are rejected as unknown. The historical six-arm evidence, including raw
tiled negative data and the original review JSON, is archival evidence outside
Git and is not expected to pass the new cached-only reviewer. Memory warnings
including the +3 GiB cached delta are reported for #72 review rather than
treated as a #72 qualification.

## Handoffs and dependencies

- **#64 decode fusion and #90 staging:** merged on the rebased base. This
  branch touches only the documented hooks in `integration.py` and the
  vocab-head modules; it does not edit `candidate.py`,
  `decode_experiments.py`, `decode_profile.py` or `ordered_*.py`, and it does
  not import removed stack/writer paths. Main's `DecodeGraph` `after_step` hook
  and fusion/router experiment dispatch remain unchanged when their switches
  are off; the runner strips all `VLLM_CDNA2_*` variables, sets fusion,
  router-experiment and MXFP4 stream/arithmetic controls to `0`, and checks the
  target has no fusion or experiment dispatch. GPU composition with those
  opt-in switches enabled is not qualified here.
- **#65 prefill:** merged on the rebased base; no prefill files are changed.
  The same `compute_logits` path is used when prefill emits logits, while this
  runner holds `VLLM_CDNA2_NANO_PREFILL_4K=0` and checks prefill is off. Rerun
  prefill/short-context parity for a composed prefill+head qualification on
  MI210 and use #55 fixtures for long-context coverage.
- **#68 MXFP4 experts:** merged on the rebased base; publisher packed expert
  weights and arithmetic flags are untouched. The runner holds
  `VLLM_CDNA2_NANO_MXFP4_STREAM` and both arithmetic flags at `0` and checks
  `arithmetic.selected() is None`. Coordinate composition if a later change
  couples the head and expert selectors.
- **#72 memory admission gate:** cached mode adds exactly 3,221,225,472 bytes
  per rank (3 GiB) while retaining the 1.5 GiB BF16 head; the measured peak
  increase in job `12363` was 2,937,282,048 bytes. Fail-closed free-memory
  checking occurs before allocation, but #72's measured admission limits and
  per-slot budget remain the deciding gate before any promotion or default
  change.
- **#55 MTP depth-one and TP2:** job `12363` is speculation-off TP1 on one
  MI210 (two-rank startup is verified in #51). Hand off two-die TP2 parity,
  MTP depth-one verification parity, accepted/rejected token/stop checks and
  whether depth-one MTP becomes cheaper or changes its break-even point to
  #55; shared target/draft head cache and multi-row shapes are implemented and
  CPU-tested here. No MTP or TP2 GPU claim is made.
- **#87 and #91 profiling:** the open #87 full-step profile remains responsible
  for quantifying prefill and decode vocabulary-head share and host gaps; this
  branch claims no measured vocabulary share and leaves head-cost measurement
  pending #87. The separate #91 profiling-runner work (`dev/nano-profiling`) is
  not changed or superseded here; profiling runs should record the head mode
  (or hold it off) because cached mode adds memory and changes decode timing,
  and no #91 profiling output or ranking is claimed by this branch.
- **#69 C4 controls / long context:** C4 controls at commit `9498a5d` / job
  `12272` are available for later C4 qualification, but simultaneous full 4K
  histories remain pending; no C4 full-history or long-context GPU result is
  claimed.
- **MI250:** no MI250 result is claimed. Repeat the bounded cached-only runner
  on an MI250 allocation when available, in addition to #55 TP2/MTP and #87/#91
  profiling.
- **#77 qualification gate:** job `12363` qualified tested head `51aa0a7` in
  both orders on one MI210, parity was verified before timing, review was
  offline and action `accept` selected `cached_fp32` default-off while rejecting
  `tiled_bf16`; peak memory is handed to #72. The post-qualification cleanup
  removes the rejected kernel path fail-closed and adds the stale-cache pointer
  guard, with no new GPU result and unchanged qualified forward/default
  behavior from tested head `51aa0a7`.
