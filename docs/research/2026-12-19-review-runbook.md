# Review runbook

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

See [the checklist and observed numbers](REVIEW.md), [open outcomes](TASKS.md) and [test contract](TESTING.md). Use a fresh directory for each experiment. Shell examples below use Bash at the project root, a local Python environment and pre-existing assets. The device sections require explicit hardware authorisation. None of the commands provisions a host, pulls an image or downloads weights.

## Offline builds

Use Python 3.10+ with the test dependencies, uv and a populated uv cache with the same interpreter, setuptools and wheel build tools for both builds. Preserve `uv --version`, `python -V` and the wheel's WHEEL metadata. Use one LF checkout. Set `UV_CACHE_DIR` to the prepared cache if necessary. The [plugin sources](plugin/) ship with the checkout and source distribution. Staging works without Git or access to GitLab. The compatibility checks require the pinned vLLM source tree at `staging/vllm-0.35.0`. CI builds the controller wheel to populate the Python tool cache before offline assembly.

~~~sh
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
python -m pytest --tier cpu -q
python scripts/rehearse.py runs/review-queues-new
python scripts/dspark-rehearse.py runs/review-spec-new
python -m cdna2.topology --dry-run configs/mi250.example.json
for name in stock graph-control measured
do
  for n in 1 2
  do
    dir="staging/verify-$name-$n"
    test ! -e "$dir"
    python -m cdna2.stage --offline --profile "$name" --output "$dir"
  done
  python -m cdna2.compat staging/vllm-0.35.0 --site "$dir/site"
done
python - <<'PY'
from pathlib import Path
from cdna2.io import read
from cdna2.runtime import verified_site
from cdna2.stage import inspect_site
for name in ("stock", "graph-control", "measured"):
    hashes = []
    for i in (1,2):
        d = Path(f"staging/verify-{name}-{i}")
        assert len(inspect_site(d/"site")) == 22
        hashes.append((verified_site(d/"site"), read(d/"build.json")["wheel_sha256"]))
    assert hashes[0] == hashes[1]
    print(name, hashes[0])
PY
~~~

For source-only and numerical diagnostics use a separate environment with the draft extra, local Torch CPU, Transformers 5.25.1, the exact Mini snapshot and the two pinned draft directories. Use [the draft checks](TESTING.md#reproduce-the-offline-checks) and [DFlash2 controls](TESTING.md#desktop-tests) with the rebuilt measured site. Avoid writing any results into a site.

~~~sh
export HF_HUB_OFFLINE=1
S="$PWD/staging/verify-measured-1/site"
python -m pytest --tier draft_cpu -q
python -m cdna2 doctor --checkpoint staging/mini-fcd43a4 --verify-sha
python -m cdna2 prepare --verify-samples staging/official-prefixes --cap-bytes 2290984
python -m cdna2.expert_fixture
python scripts/review-backend.py "$S" --source staging/vllm-0.35.0
PYTHONPATH="$S" python scripts/dspark-check.py --source staging/vllm-0.35.0 --site "$S" --output runs/source-new.json
python scripts/review-reference.py staging/mini-fcd43a4 --renderer staging/vllm-0.35.0/vllm/renderers/inkling_encoding.py --output runs/heads-new
bash scripts/dspark-mi210.sh --dry-run
~~~

On Linux with cached Triton 3.9.0 and NumPy 2.4.6, use a fresh process per command. The resulting code objects have no runtime performance or correctness verdict.

~~~sh
TRITON_INTERPRET=1 python scripts/dspark-compile.py staging/vllm-0.35.0 --site "$S" --output runs/interpreter-new.json
python scripts/dspark-compile.py staging/vllm-0.35.0 --site "$S" --output runs/dspark-new.json
python scripts/dflash-compile.py staging/vllm-0.35.0 --output runs/dflash-new.json
python scripts/review-compile.py "$S" runs/target-new.json
~~~

**Updating the backend.** Review changes against the [source map](licenses/NOTICE.txt) and [original hashes](cdna2/data/upstream.lock.json). Record changed files and notices. Update [stock and measured hashes](cdna2/data/backend.lock.json) only for reviewed changes. Run both builds per profile and compare the modules with the prior site. Repeat import and parser checks, both drafts, production arithmetic, Q0–Q5, graph replay, batch isolation and matched timings before promotion. Retain the previous site and matching controller for rollback. See the [redistribution review](PROVENANCE.md).

## Independent reference

P06 requires independently reviewed publisher semantics, source, checkpoint identity and calibration of per-stage errors on actual shapes. Review arithmetic for both activation inputs, scale direction, rounding, three loop passes, routing, accumulation, FP32 head and softcap. Validate EOS 200006 without padding or continuation past EOS. Include external stage fixtures, margins and held-out greedy traces. Confirm provenance outside the validator.

Copy [the template](configs/oracle.example.json) to a private path `oracle.private.json`. Preserve both historical token arrays and at least one disjoint held-out sequence. Populate the exact greedy IDs, implementation, source digest and reviewer evidence. `review.producer_sha256` binds the reviewed source. `review.calibration_sha256` identifies the separately checked calibration file. Compute `review.greedy_sha256` over the ordered case IDs, prompts and continuations with the helper below. Only an authenticated, calibrated producer warrants `independent=true` and `review.calibrated=true`. Keep local CPU diagnostics excluded.

~~~sh
python -c 'from cdna2.oracle import greedy_hash; from cdna2.io import read; print(greedy_hash(read("oracle.private.json")["cases"]))'
python -m cdna2.oracle oracle.private.json --logits raw.private.jsonl --output runs/reference.json
python -m cdna2.oracle runs/reference.json
~~~

The raw file uses case order, then one row per target with `id`, one-based `position`, `prefix` equal to all preceding IDs, and `logits` containing exactly 200058 finite values in unpadded vocabulary order. Record the printed output hash independently. In a real plan set `reference_scores` to the absolute file and `reference_sha256` to the reviewed value. For both model tiers below, export the following only when verified.

~~~sh
export CDNA2_REFERENCE_SCORES="$PWD/runs/reference.json"
export CDNA2_REFERENCE_SHA256="${REVIEWED_OUTPUT_SHA256:?supply the reviewed hash}"
~~~

## Host preflight

Requires an authorised isolated Linux system, cached [stock image](cdna2/data/runtime.lock.json), matching source checkout, Docker, read access to ROCm devices, sufficient host RAM, disk and a verified local Mini. Reserve time for export and set a hard job deadline. Each Docker process has a private network and reads the checkpoint and plugin. Use `CDNA2_TEST_WHEELS` for a local pytest/jsonschema wheelhouse if needed. The runtime CPU tier also needs the pinned image. Stop on a failed prerequisite. Keep failing results and run independent diagnostics separately.

~~~sh
export A="$PWD/staging/verify-graph-control-1/site"
export E="$PWD/staging/verify-measured-1/site"
export CDNA2_PLUGIN_SITE="$E" INKLING2_MINI_CHECKPOINT=/models/Inkling-2-Mini
export BASE="$PWD/runs/review-device-01"
mkdir "$BASE"
export CDNA2_RESULTS="$BASE/preflight" ROCR_VISIBLE_DEVICES=0
unset CDNA2_TP2_P2P_DISABLE NCCL_P2P_DISABLE
python3 -m cdna2 doctor --checkpoint "$INKLING2_MINI_CHECKPOINT" --verify-sha
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE"
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu -q
~~~

Only after device approval, check host inventory and verify the selected die. Retain the BDF to ROCr mapping, memory, package map, NUMA, fabric and software versions. Use the host's authoritative package inventory when topology alone cannot identify a card.

~~~sh
uname -a > "$BASE/kernel.txt"
modinfo amdgpu > "$BASE/driver.txt"
rocminfo > "$BASE/rocminfo.txt"
amd-smi list > "$BASE/devices.txt"
amd-smi static > "$BASE/static.txt"
amd-smi topology > "$BASE/topology.txt"
lspci -Dnn > "$BASE/pci.txt"
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
bash scripts/rocm-python.sh -m pytest --tier gpu -q
bash scripts/rocm-python.sh -m pytest --tier architecture -s -v 2>&1 | tee "$BASE/architecture.log"
~~~

## Mini correctness

P01–P05 and P21. Run each mode separately to retain failures. P01/P02 use TP1 and no prefix cache. Re-run both ordinary modes after any arithmetic change. The model tier includes separate cache controls, seven chunked prompts, four tool choices, low effort, changed effort and optional context exhaustion. Keep raw generated frames private and never invoke a generated tool. Run the same checks with `CDNA2_PLUGIN_SITE="$A"` and a separate output root before any A/E decision.

~~~sh
export CDNA2_RESULTS="$BASE/E"
run_rocm() { timeout --kill-after=30s 60m bash scripts/rocm-python.sh "$@"; }
for m in eager decode-graph
do
  run_rocm -m cdna2.layer_probe --checkpoint /model --mode "$m" --output "/results/ordinary-$m"
  run_rocm -m cdna2.layer_probe --checkpoint /model --mode "$m" --unsplit --output "/results/unsplit-$m"
done
for n in 512 256 1024
do
  run_rocm -m cdna2.layer_probe --checkpoint /model --mode eager --chunked --chunk-budget "$n" --output "/results/chunk-$n"
done
run_rocm -m cdna2.layer_probe --checkpoint /model --mode eager --chunked --batch-invariant --output /results/invariant
~~~

The chunk worker retains cloned host rows for all visits. Allow tens of GiB of free host RAM and monitor the first run. Validate request identity, absolute offsets, physical slots, embeddings and all 48 paths before comparing `steps.jsonl` and `chunked.json`. Record any ROCm override rejection or kernel change. For short probes examine `first.json`, `detail.jsonl` and tensor files in visit order. Slot IDs and chunk starts can legitimately differ. Compare logical history first. Trace-only and forced paths cannot qualify.

~~~sh
for m in eager decode-graph
do
  run_rocm -m pytest --tier model --tp 1 --mini-mode "$m" --probe-context-limit -v
done
for m in eager decode-graph
do
  for n in 512 256 1024
  do
    run_rocm -m cdna2.recall --checkpoint /model --mode "$m" --chunk-budget "$n" --output "/results/recall-$m-$n"
  done
done
~~~

A failed original test must remain failed. After a failure, enter independent commands separately. Collect the same 1,710 input IDs with the trusted producer and compare first differing completion token, stop reason, reasoning count and visible frame. A budget or renderer control cannot clear the original 11-case gate.

## Speculative decoding

P11 uses one MI210, the measured profile and both local drafts. The [ordered launcher](TESTING.md#first-dspark-run-on-one-mi210) checks the installed target, drafts and bindings, then smoke, recovery, eager and gated graph trials. Keep all seven proposals, BF16 KV, greedy TP1 and prefix reuse off.

~~~sh
export CDNA2_PLUGIN_SITE="$E" ROCR_VISIBLE_DEVICES=0
export INKLING2_DSPARK_CHECKPOINT=/models/dspark-mini-mtp
export INKLING2_DFLASH2_CHECKPOINT=/models/Inkling-2-Mini-DFlash2
export CDNA2_RESULTS="$BASE/drafts"
bash scripts/dspark-mi210.sh --execute
~~~

Do not continue to graph timing after failed eager parity. Inspect first-divergence replay, every warmup, held-out and slot order, per-position acceptance counters and separate target and draft replay. Suppress unmatched ratios. Report TTFT, total and decode rates and per-bus peaks per method. A speculative pass leaves ordinary model gates unchanged.

## Traffic and profiling

Run after correctness and capacity checks. P12 uses the existing [queue](READINESS.md#launch-on-the-authorised-rental) for normal runs with its original early stops. The four-user spot check is one observation. These disposable instrumented runs use the same HTTP serving path and are always diagnostic. P13 has a single 120-second experiment budget after startup, no retries and a 15-second progress limit. Check disk and RAM before starting. Map memory samples to the correct BDF.

~~~sh
export CDNA2_PLUGIN_SITE="$E" CDNA2_RESULTS="$BASE/traffic" ROCR_VISIBLE_DEVICES=0
run_rocm -m cdna2.bench curve --checkpoint /model --output /results/screen --trials 3
run_rocm -m cdna2.bench curve --checkpoint /model --output /results/confirm --trials 5
run_rocm -m cdna2.bench mixed --checkpoint /model --output /results/mixed
~~~

Check `capacity.json`, `reserved-*.json`, `schedule.jsonl`, `hbm.jsonl` and the final status. The block estimate conservatively counts every group at full length. Per-group maximums cannot be added. Record successfully observed lengths and minimum free blocks separately. Require distinct, overlapping complete streams, raw 128-token outputs, per-shape FULL logs, first-use records and sampled peaks. Zero counts are unverified. For mixed traffic compare control outputs, inter-event gaps and both prefill arrivals against live decode intervals and scheduled request IDs. Reject any preemption, eviction, recomputation, restart or missing observation. A skip is an unmeasured point.

P15–P17 use E with the same device, cache and clock policy. After the [architecture checks](#host-preflight) and unchanged application checks, run each shape in a new process.

~~~sh
export CDNA2_RESULTS="$BASE/profiles"
for n in 128 511 512 513 1024 3840
do
  run_rocm -m cdna2.profile run --checkpoint /model --output "/results/shape-$n" --mode decode-graph --input-tokens "$n" --output-tokens 128 --requests 5 --phase-counters
  python3 -m cdna2.profile report "$CDNA2_RESULTS/shape-$n"
done
run_rocm -m cdna2.expert_timing --checkpoint /model --output /results/experts
run_rocm -m cdna2.packed_timing --checkpoint /model --output /results/tiles --schedule
~~~

Compare `waves-3` with `waves-3-nv16` only for count one on both NV projections. Hold MXFP8, route, activation rounding, two warps and three waves constant. Check exact bits and graph results before timing. Preserve unsupported or slower variants as negatives. Separate startup and first request from warm timings. Inspect `latency.jsonl` for queue and prefill histograms that advanced by exactly one request. Treat missing counters as unavailable. Use scheduled profiler intervals to separate GPU work and graph launches. Isolate remaining CPU preparation, capture/JIT and response emission with a host trace before attributing residual TTFT. Do not derive these components by subtraction alone. Collect memory-bandwidth and page-access counters with the host's supported ROCm profiler before changing loads. No piecewise capture, epilogue, persistent GEMM or vector-load variant is enabled.

## Mini KV capacity

Keep 1M out of the routine queue. The initial request was cancelled during prefill after 52 minutes. Only memory admission was demonstrated. Revisit after an improvement in long prefill or KV capacity. Keep cancellations distinct from memory skips.

Use the [two-configuration Mini plan](TESTING.md#mini-kv-precision) separately from P12–P14 and speculative decoding. The [launcher](cdna2/serve.py) defaults to 4,096. The [long-context diagnostic](prompts/mi210-diagnostics.md#inkling-follow-ups) explicitly selects 262,912 or 1,048,576. The [cache adapter](cdna2/cache.py) still requires BF16. Record INT8 as blocked until its storage and fused conversion path exist.

1. Preserve the 4K correctness tests at the original 512-token budget. Run the [short prefill sweep](prompts/mi210-diagnostics.md#prefill-budget-scan) before testing 256K. Require an explicit scheduler budget above 512 at 256K. Within each workload, compare fresh engines on the same model, device, mode, chunk budget and memory policy. Verify the effective context limit, storage dtype, scales where applicable and executed kernel. Check the prefix hit count against the live block alignment. Reject truncated histories and unexpected recomputation from warm timings.
2. For each 1M configuration on MI210, check the engine's available cache budget after model and workspace allocation against its requirement for one 1,048,576-token sequence. Account for full attention, sliding-window reuse, convolution state, scales and page padding. Save the configuration, capacity figures, device memory samples and engine log. The conservative P13 estimate counts every group at full length and cannot establish that 1M will exceed VRAM.
3. If the budget is insufficient or a confirmed GPU out-of-memory error prevents 1M, record `skipped_vram` for that configuration and continue with any other eligible work. Preserve the evidence. Do not shorten the case or change precision to make it fit. Timeouts, incorrect answers and other errors keep their own failure status.
4. A memory skip leaves 1M unverified for that configuration. It does not invalidate 256K results or relax required tests in any pytest tier. If only one configuration fits, report it on its own without a paired speedup or accuracy claim against the missing control.

## Profile decision

P14 keeps `stock`, A (`graph-control`) and E (`measured`) distinct. E uses two warps, `lut-32x128+lut-32x64`, [the linear plan](scripts/mini-mi210-linear.json) and three decode waves. Check `build.json` and `server-command.json`. Require identical runtime, model, device and workload. No speculation. Collect BDF-labelled HBM records across both starts. Example for an isolated Linux system with readable DRM sysfs.

~~~sh
export CDNA2_RESULTS="$BASE/pairs" ROCR_VISIBLE_DEVICES=0
mkdir "$CDNA2_RESULTS"
pair_start() (
  export CDNA2_PLUGIN_SITE="$1"
  python3 -u -c 'import time,json
from cdna2.telemetry import snapshot
while True:
    print(json.dumps(dict(t=time.time(),**snapshot())))
    time.sleep(1)' > "$CDNA2_RESULTS/hbm-$2-$3.jsonl" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  run_rocm -m cdna2.bench run --checkpoint /model --mode decode-graph --output "/results/$2" --full-matrix --serial-only --engine "$3"
)
pair_start "$A" A 0
pair_start "$E" E 0
pair_start "$E" E 1
pair_start "$A" A 1
~~~

Review on the host. Start with [the empty example](configs/review.example.json) and use absolute paths. `device` must match the actual worker name. `run` points to A or E inside the pairs directory, `site` to that verified site. Each arm's `review` is a separate private JSON file. Its `review_sha256` is the SHA-256 of the completed review file. Use `python3 -m cdna2.qualification review.private.json` from the checkout. Non-zero exit lists unmet checks. This is a read-only review, with human authentication of source, hardware and evidence still required.

* Include `device`, `build_sha256`, observed `peak_hbm_bytes` for the selected die, and both fields `scores_sha256` and `checks` from the model tier's reviewed `reference.json`.
* Under `short` use keys `eager` and `decode-graph` with the corresponding normal model-tier `short.json` objects. Exclude probe results. Attach raw traces for audit.
* For each of `Q0`, `Q1`, `Q2`, `scheduling` and `held_out` include an object with `reviewer`, `device_verified`, integer `checks` and `failures`, `artifact` path and `sha256`. Include the observed scheduling trace, independent calibration and fresh held-out evidence. Inspect the trace for actual co-batching, worker dispatch and correct rank attribution. Archive the raw pair directories, memory samples and logs with checksums. A hash only protects file identity.
* Require all 11 applications, Q4 across both full matrices, six matching warmups, ten matched pairs, two starts, replay, identical IDs, median gain at least 5%, 95% paired lower bound above 1 and TTFT and peak HBM ratios at most 1.05. An eligible review still needs an owner decision. Roll back by selecting `staging/verify-stock-1/site`, removing experimental environment settings and restarting the engine. Keep prior assets immutable.

## Two dies and MI250

P07, P18 and P22. For an authorised MI250 host use a **separate** results root and redo [preflight](#host-preflight). Replace the example indices below after confirming physical identity. Prepare `inventory.json` following [the synthetic example](configs/mi250.example.json) with `synthetic=false` and real BDF, die, package, ROCr, NUMA, memory, link, driver, ROCm and RCCL records. Verify package membership from the operator's card map or serials. Consecutive indices or XGMI alone cannot establish it. A single die can run TP1 only. On a two-MI210 host omit MI250-specific pairing and replica steps.

~~~sh
export CDNA2_PLUGIN_SITE="$E" CDNA2_RESULTS="$BASE/pair-host"
mkdir "$CDNA2_RESULTS"
d0=0
d1=1
unset CDNA2_TP2_P2P_DISABLE NCCL_P2P_DISABLE
for d in "$d0" "$d1"
do
  export ROCR_VISIBLE_DEVICES="$d"
  bash scripts/smoke-stock.sh "$E" --gfx90a
  run_rocm -m pytest --tier gpu -q
  run_rocm -m pytest --tier model --tp 1 --mini-mode eager -v
  run_rocm -m pytest --tier model --tp 1 --mini-mode decode-graph -v
done
export ROCR_VISIBLE_DEVICES="$d0,$d1"
timeout --kill-after=10s 120s bash scripts/rocm-python.sh -m cdna2.topology --smoke /results/default 2>&1 | tee "$CDNA2_RESULTS/default.log"
~~~

Check sum 3, both ranks, cold time and observed transport in RCCL INFO. The old PCIe MI210 `0015` incident used RCCL 2.30.4 built with ROCm 10.0.0.0 and an older host KFD driver. The supplied note does not identify its numeric driver build. `hipIpcGetMemHandle` returned EINVAL. Disabling P2P permitted startup. This does not establish performance, transport or a fault on ROCm 10.1 or XGMI. Keep SHM available.

Only on a matching reproducible IPC failure, retain the default failure, then try exactly one alternate run in a separate directory. Use the same override for the subsequent TP2 launch only if its collective passed. Otherwise leave it unset. An explicit `0` is a distinct arm. A supervised plan accepts JSON `nccl_p2p_disable` unset, 0 or 1 and propagates it only to the collective and TP2.

~~~sh
export CDNA2_TP2_P2P_DISABLE=1
timeout --kill-after=10s 120s bash scripts/rocm-python.sh -m cdna2.topology --smoke /results/no-p2p 2>&1 | tee "$CDNA2_RESULTS/no-p2p.log"
~~~

After a matching collective pass, test real vLLM TP2 construction and the same model gates. A failure blocks dependent TP2 runs only. Keep the entire stock path, including `--disable-custom-all-reduce`.

~~~sh
timeout --kill-after=20s 900s bash scripts/rocm-python.sh -m pytest --tier model --tp 2 --mini-mode eager -k test_decode_matches_teacher_prefill_and_stream -v 2>&1 | tee "$CDNA2_RESULTS/start-tp2.log"
run_rocm -m pytest --tier model --tp 2 --mini-mode eager -v
run_rocm -m pytest --tier model --tp 2 --mini-mode decode-graph -v
run_rocm -m cdna2.bench curve --tp 2 --checkpoint /model --output /results/curve-tp2 --trials 3
~~~

For MI250 put `inventory.json` and `ranks.json` in `$CDNA2_RESULTS`. The latter is the two-element array from the successful smoke's `dispatch.json` field `workers`, each augmented with `transport` from the observed logs. Reject missing or contradictory transport. Check the same physical clock domain and assess mapping from bus samples to workers before interpreting throughput. The matched four-user comparison below uses one shared results mount and separate container networks. Run only after the model gates pass, with default transport. An alternate transport requires its own matching comparison.

~~~sh
unset CDNA2_TP2_P2P_DISABLE
python3 -m cdna2.topology --dry-run "$CDNA2_RESULTS/inventory.json" --ranks "$CDNA2_RESULTS/ranks.json"
cp scripts/review-replicas.py "$CDNA2_RESULTS/"
ROCR_VISIBLE_DEVICES="$d0" run_rocm /results/review-replicas.py replica0 &
p0=$!
ROCR_VISIBLE_DEVICES="$d1" run_rocm /results/review-replicas.py replica1 &
p1=$!
wait "$p0"
wait "$p1"
export ROCR_VISIBLE_DEVICES="$d0,$d1"
run_rocm /results/review-replicas.py tp2
python3 scripts/review-replicas.py compare --root "$CDNA2_RESULTS"
~~~

Report aggregate four-stream elapsed throughput, per-user latency, replay, observed memory and KV capacity on each die separately. Inspect `streams.jsonl`, `capacity.json`, `reserved-*.json` and `comparison.json`. The helper rejects reused directories, mismatched builds, nonoverlap, missing replay and unequal outputs including warmup. The fusion feasibility decision is closed for this model order. A collective smoke supplies no custom-collective evidence.

### MI200 custom all-reduce after the stock comparison

Evaluate [vLLM #63226](https://github.com/vllm-project/vllm/pull/63226) separately on the same XGMI-connected MI250 pair after the stock TP2 gates above. TP1 has no collective to accelerate. Qualify TP4 and Small TP8 separately if fully connected groups are available. Leave a split-island MI210 TP8 system to the [two-level collective study](https://github.com/vllm-project/vllm/pull/61109).

1. **Record the build and topology.** Pin [39364467](https://github.com/vllm-project/vllm/pull/63226/commits/3936446780ef405329079a908f3d0ae44de965d9) in a separate test image. On 0.35.0 retain the nearby `use_aiter_tp_all_gather` initialisation in `cuda_communicator.py` when rebasing. Record the patch, image digest, driver, ROCm, RCCL, rank mapping, peer access in both directions and XGMI links. Do not infer connectivity from TP2 admission. Leave the stock lock and production launchers intact.
2. **Isolate the collective.** Run RCCL with `--disable-custom-all-reduce` on stock and the patched build. Confirm parity before comparing that patched control with the same build omitting the flag. The [environment switch was removed](https://github.com/vllm-project/vllm/pull/63226#discussion_r4571196524). Verify actual dispatch and fallback in traces. Require `register_graph_buffers=False` on gfx90a so replay copies into the registered buffer. Do not benchmark direct registration as a valid candidate.
3. **Check every rank before timing.** Run the upstream distributed custom all-reduce tests and compare eager and graph sums with RCCL using rank-distinct exact inputs. Replay with changed inputs, padding and multiple captured sizes. Include BF16 payloads for actual decode, verification and prefill shapes, 64 KiB, 1 MiB and the boundary minus 16 bytes, at and above the boundary. Expect RCCL from 4 MiB at TP4 and 8 MiB at TP2/8. Check FP32 separately for Nano TP2 before using it. Fail on corruption, hangs, unproved dispatch or unexpected fallback.
4. **Separate scratch allocation from transport.** Record inherited settings. Repeat both patched arms with identical `HSA_NO_SCRATCH_RECLAIM=1` and `HSA_SCRATCH_SINGLE_LIMIT=268435456` if memory permits, following [#64791](https://github.com/vllm-project/vllm/issues/64791). Record idle gaps and per-die resident HBM outside PyTorch as well as warm collective latency by size.
5. **Require model evidence.** Repeat the same teacher, streamed ID, stop, solo and mixed checks in eager and decode graphs. Reject any changed greedy result or failed score gate even if the collective smoke passed. Alternate matched server starts in both orders. Report first-token time, inter-token latency, throughput per die and aggregate, peak HBM and KV capacity against the matched RCCL control. Retain RCCL if the gain is inconclusive.

## Small and Ergo

P20 requires the [architecture gate](#host-preflight) including `test_expert_paths.py`. For a focused repeat on one approved gfx90a device run `bash scripts/rocm-python.sh -m pytest --tier architecture tests/tiers/architecture/test_expert_paths.py -s -v`. Use the [bounded samples](READINESS.md#small-and-ergo-before-rental) and existing campaign only with staged prefixes. Keep official sample, synthetic and full-shape evidence separate. No Ergo serving command is supported.

P19 is separate from the one/two-die queue. Only with an authorised existing eight-die snapshot, recorded source and adequate measured memory, run the following. Review the preflight before loading. Confirm every visible die, topology, driver, RCCL and per-rank identity. Keep isolated per-bus telemetry during load as well as worker allocator peaks.

~~~sh
export INKLING2_CHECKPOINT=/models/Inkling-2-Small
python3 -m cdna2.layouts --snapshot "$INKLING2_CHECKPOINT"
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CDNA2_PLUGIN_SITE="$PWD/staging/verify-stock-1/site" CDNA2_RESULTS="$BASE/small"
unset CDNA2_TP2_P2P_DISABLE NCCL_P2P_DISABLE
run_rocm -m pytest --tier small_model --tp 8 -s -v
~~~

Verify `small-preflight.json` and `small-live.json`. Require all eight maps, 48 actual expert layers, TP8 sum 36, matching single and mixed IDs and absolute score gaps below 0.10. An allocator high water mark since the most recent reset may miss a transient load copy. Retain externally measured load peaks. Report only observed headroom and tested cases.
