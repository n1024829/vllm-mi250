# MI210 test and analysis specification

This is the implementation contract for [Phase A](README.md). The primary measure is warm Inkling 2 Mini single-request decode tokens/s on one MI210 at fixed input and output lengths, subject to correctness and available memory. Report concurrent throughput separately. All numerical thresholds below are proposed starting values. Version and freeze the rules before candidate runs.

## Review diagnostics

The [Mini and Nano attention experiments](AMD-ATTENTION.md) include separate grid, projection, MFMA16 and transposed attention readers for Mini, an opt-in Nano sparse scorer and offline gfx90a compilation and interpreter checks. Test the [shared 256K readers](MINI-READERS.md#reader-instruction-and-spill-comparison) separately from the [mixed-batch reader](AMD-ATTENTION.md#mini-reader-device-comparison). Recheck MFMA shape and count, register spills, scratch and device numerics with the pinned runtime before timing.

Use the [optional MI210 expert loader comparison](prompts/mi210-expert-loaders.md) after the scheduled grouped-decode work. It compares the CPU-screened NVFP4 and MXFP8 paths against a matching staged control, with full-bank operand hashes and fixed and rotating weight timings. Keep its package separate from the active queue and its results separate from application throughput.

Use [the runbook](REVIEW-RUNBOOK.md) for separate short and chunk probes, recall controls, tool-choice cases, capacity and mixed traffic, TP2 transport, named A/E settings and the evidence review. The [review results](REVIEW.md) distinguish CPU, simulation and historical device observations. Keep all existing score and timing thresholds. Raw successful HTTP runs remain provisional. A reviewer must authenticate independent scores, held-out and scheduling evidence before the read-only profile decision.

The standard four-user spot check and campaign early stops are unchanged. The opt-in `cdna2.bench curve` takes three or five trials at 1, 2, 4 and 16 users with separate first-use and context controls. `cdna2.bench mixed` waits for streaming progress and checks scheduler overlap. Treat partial throughput and per-stream success as diagnostics. Only complete overlapping cohorts count for concurrency.

## Run the pytest tiers

Install the controller tests with `python -m pip install ".[test]"`. Run one row at a time. The default `python -m pytest` selects CPU tests before importing ROCm libraries. A selected runtime or hardware tier that skips a case exits unsuccessfully.

The CPU and draft tests use the [local plugin](plugin/cdna2_inkling) and the [Mini parity attention module](plugin/profiles/mini_parity/ops/attention.py). Both run offline with the test dependencies installed. The [backend lock](cdna2/data/backend.lock.json) detects missing, extra or changed modules.

| `--tier` | Requires | What a pass establishes |
|---|---|---|
| `cpu` | Python, pytest, jsonschema | Format and activation references, plugin contracts, API validation, campaign recovery, streaming accounting and offline profile analysis |
| `draft_cpu` | CPU PyTorch, safetensors and pytest | Mini DSpark and DFlash2 arithmetic, expert projections, capture order and recovery for all eight possible accepted prefix lengths |
| `runtime_cpu` | Pinned vLLM/PyTorch/Triton image and staged plugin, no device | Inkling config, parser, renderer, multimodal preprocessing, gfx90a offline compilation and Triton interpreter numerics |
| `gpu` | One gfx90a die | Device arithmetic, installed plugin resolution, signed packed projections, batch-independent rows, 64-bit offsets and quantisation repeatability. Two visible dies also exercise RCCL |
| `architecture` | gfx90a, no checkpoint | Production-shape quantisation, full expert layers, routing, attention, tiny dummy-weight models, pass-specific KV/conv state, graph/eager scores and mixed batches |
| `model` | gfx90a and the hash-verified official Mini snapshot | Real HTTP server, per-rank backend identity, greedy and streamed tokens, teacher-forced scores, prefix hits/reset, batch isolation, answers, tool calls and JSON framing |
| `small_model` | Eight gfx90a dies and the local native Small snapshot | TP8 single-request versus mixed-length batch tokens and log probabilities on real Small weights |

Run the CPU tier on the host. The remaining commands use Linux Docker with the [staged stock image and plugin](READINESS.md#linux-staging-gate). Set `CDNA2_PLUGIN_SITE` to the fresh build’s `site` directory. If the image lacks the test extras, point `CDNA2_TEST_WHEELS` at a directory containing pytest, jsonschema and their dependency wheels for the image’s Python and Linux architecture. The wrapper installs these inside the disposable container with network access disabled.

~~~sh
python -m pytest --tier cpu
export CDNA2_PLUGIN_SITE="$PWD/staging/linux-plugin/site"
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu
export ROCR_VISIBLE_DEVICES=0
bash scripts/rocm-python.sh -m pytest --tier gpu
bash scripts/rocm-python.sh -m pytest --tier architecture
export INKLING2_MINI_CHECKPOINT=/models/Inkling-2-Mini
bash scripts/rocm-python.sh -m pytest --tier model --junitxml=/results/mini-tp1.xml
~~~

Select TP1, TP2, TP4 or TP8 with `--tp` for Mini serving and the tiny selected-TP case. Expose the corresponding dies through `ROCR_VISIBLE_DEVICES`. For Small, set `INKLING2_CHECKPOINT` to the complete native release and run `ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/rocm-python.sh -m pytest --tier small_model`. Server logs, dispatch evidence and live API fixtures persist under `runs/hardware/`. Set `CDNA2_RESULTS` to choose another directory.

### Coverage from the pinned Inkling repository

| Original gate | Coverage in this checkout |
|---|---|
| T0 static image | The stock build checks the wheel, source fingerprint, imports and serving flags. The original T0 checks the frozen image’s exact extension, dependency, Rust binary and build provenance. |
| T1 CPU | Config, loop guards, parser/renderer, API grammar and negative response cases, precision sidecar and Triton compiler/interpreter cases run in the CPU tiers. Original T1 also exercises the old loader, DFlash draft embedding, candidate head, auxiliary IDs, VMM guard, named RPCs and per-group cache statistics inside the frozen runtime. |
| T2 gfx90a | The GPU and architecture tiers exercise CDNA2 projections, both quantisation chains, production geometry, routing/MoE, core ops, attention, draft capture IDs and tiny-loop generation. The architecture tier also includes the backend revision’s corrected production oracle and batch-size independence cases. The original T2 preserves its device-specific exclusions. |
| T3 serving | The architecture tier runs the selected TP tiny model. The model tier runs the real Mini server with cache off and on, mixed-length replay around 1024, token/score equivalence, chat, tool and structured JSON. Original T3 additionally checks its engine’s internal topology, per-group counters and cache-owner RPCs. |
| Additional checks | Image preprocessing runs on CPU and mixed-prefill graph/eager parity uses a tiny nonloop model. The optional Small tier retains the eight-die checkpoint comparison. The full campaign exposes the original R/G/K isolation diagnostics when the legacy comparison is configured. |

To reproduce an original gate, first build the [frozen control](READINESS.md) and then run the matching command below. Each gate writes to a new directory and propagates the original exit status. Set `GPU_COUNT` and expose matching dies for legacy T3. The legacy scripts and tests remain pinned as a unit, including checks for features specific to that image. [Frozen T0–T3 sources](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/tree/db9e2b9628f90a33655f3102c94108b59c0348cc/vllm_0.34.0_inkling/tests) · [Backend revision](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/tree/1977034556e71d16fbaa3d9d849c908f9ac7f185/vllm_0.34.0_inkling/tests)

~~~sh
bash scripts/test-inkling-control.sh staging t0 runs/control-t0
bash scripts/test-inkling-control.sh staging t1 runs/control-t1
bash scripts/test-inkling-control.sh staging t2 runs/control-t2
bash scripts/test-inkling-control.sh staging t3 runs/control-t3
bash scripts/test-inkling-control.sh staging small runs/control-small
~~~

The frozen image also ships upstream tests outside its T0–T3 gates. Run `bash scripts/test-inkling-control.sh staging extended runs/control-extended` for the fused all-reduce, DSpark, vision, image processing and nonloop model suites. Their platform selectors and the JUnit report identify which cases executed on the chosen hardware.

## Mini DSpark

### Mini parity and DSpark

Use the [23-job budget plan](prompts/mi210-diagnostics.md#budget-diagnostics-alongside-other-tests) to collect the thinking sweep early and continue independent device checks if a response fails. The [18-job short plan](prompts/mi210-diagnostics.md#short-dspark-plan) stops after a failed response gate. Both require the five unchanged controls. The nine diagnostic responses cannot unlock speculation.

Use the [next MI210 prompt](prompts/mi210-next.md) and [offline build instructions](prompts/mi210-parity.md). Work from a clean export of the chosen commit. The following commands inspect the plan and exercise the controller on synthetic streams without a device or checkpoint. Set `PYTHONPATH` to the checkout root and use a new rehearsal directory.

~~~sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
python scripts/parity-handoff.py plan
python scripts/dspark-rehearse.py --method dspark runs/mini-dspark-rehearsal
python -m pytest --tier cpu tests/tiers/cpu/test_mini_parity.py
~~~

The handoff selects explicit test files. It includes ten attention witnesses, then the remaining Mini architecture checks including twelve planner transitions. The separate grouped-expert file exercises only Small and Ergo and is excluded. Keep DFlash2 and unrelated checkpoint mounts out of this queue.

The archive includes the [DSpark workload](DSPARK-DESKTOP.md) and [paired prefill](MINI-PREFILL.md) helpers required by the bundled CPU tests. Packaging them adds no jobs. From the verified extraction, use `python scripts/mi210/reasoning.py plan short` to inspect the 18-job queue. The 17-job base plan has no reasoning check. Keep the [23-job diagnostics](prompts/mi210-diagnostics.md#prepare-the-build) separate.

Validate the ordinary and speculative streams at both engine orders. Check `draft-calls.jsonl` against the phase and start ID, `draft-verification.json` against the measured steps, and `graphs.json` against FULL counts in the original server log. The lifetime summary in `draft-execution.json` may include startup. An eager fallback during live graph decode invalidates the comparison. Both twelve-second log drains are outside request timing. Retain failures and reject speedups from smoke, incomplete pairs or changed eager evidence.

### General draft setup

Use the [locked inputs and build hashes](READINESS.md#dspark-artifacts). Normal serving needs no draft or PyTorch reference environment. The `dspark` profile requires an absolute `mtp` directory. A legacy `draft` path selects Inco DFlash2 only. The comparison CLI retains its DFlash2 default for existing scripts. Always pass `--method` in new experiments. The launch profiles reject other models, TP sizes, non-greedy sampling, prefix caching and untested graph modes.

### Reproduce the offline checks

These PowerShell commands use the existing Windows controller and CPU PyTorch environments. Use fresh names for new outputs throughout. Keep the original target intact. If the separate MTP directory is missing, stage just the locked file as follows. A local file in the target directory takes precedence over the bounded fetch. To use a different existing file, replace the cap option with `--local PATH`. Staging verifies both files before renaming the temporary directory.

~~~powershell
$ctl = '.\.venv\Scripts\python.exe'
$cpu = '.\staging\dflash-cpu\Scripts\python.exe'
& $ctl -m cdna2 doctor --checkpoint staging/mini-fcd43a4 --verify-sha
& $ctl -m cdna2.dspark --checkpoint staging/mini-fcd43a4 --output staging/dspark-mini-mtp --cap-bytes 635801416
~~~

Use the same plugin sources, extracted vLLM source and linear plan for every arm. The build retains both `ops/dspark.py` and `dspark.py`. The offline compiler checks the staged draft modules against the [backend lock](cdna2/data/backend.lock.json).

~~~powershell
& $ctl -m pytest --tier cpu -q
& $cpu -m pytest --tier draft_cpu -q
foreach ($out in 'staging/dspark-a','staging/dspark-b') {
    & $ctl -m cdna2.stage --offline --mini-expert-warps 2 --mini-projection lut-32x128+lut-32x64 --mini-linear-plan scripts/mini-mi210-linear.json --mini-decode-waves 3 --output $out
    Get-FileHash "$out/*.whl","$out/build.json"
}
& $ctl -m cdna2.compat staging/vllm-0.35.0 --site staging/dspark-a/site
$env:PYTHONPATH = "$PWD"
& $ctl scripts/dspark-rehearse.py runs/dspark/rehearsal-final
& $cpu -u -m cdna2.dspark_cpu --checkpoint staging/mini-fcd43a4 --mtp staging/dspark-mini-mtp --site staging/dspark-a/site --steps 2 --output runs/dspark/replay-final
$env:PYTHONPATH = "$PWD/staging/dspark-a/site"
$env:PYTHONDONTWRITEBYTECODE = '1'
& $cpu scripts/dspark-check.py --source staging/vllm-0.35.0 --site staging/dspark-a/site --output runs/dspark/source-check-extended.json
& $cpu -u scripts/dspark-greedy.py --checkpoint staging/mini-fcd43a4 --comparison runs/dspark/replay-final --output runs/dspark/greedy
~~~

Run the packaged entry point check with `CDNA2_INKLING` unset. It uses real stock config classes and isolates selected method bodies. The first replay compares the AMD draft logic with a PyTorch implementation and checks a fresh causal forward over committed IDs. The second starts a new target-only process and feeds back one greedy ID at a time. Each JSON records a per-case replay command and the first divergence. The separate rehearsal substitutes engines, counters, streams and HBM. A synthetic error at zero-based output position 127 must block qualification.

For Ubuntu WSL with the cached dependencies, run these from the checkout. Both DSpark paths check the installed site and source fingerprint. The compiler targets gfx90a explicitly. The interpreter runs on CPU.

~~~sh
PYTHONPATH=. uv run --offline --no-project --with pytest --with jsonschema python -m pytest --tier cpu -q
TRITON_INTERPRET=1 PYTHONPATH=. uv run --offline --no-project --with triton==3.9.0 --with numpy==2.4.6 python scripts/dspark-compile.py staging/vllm-0.35.0 --site staging/dspark-a/site --output runs/dspark/interpreter.json
PYTHONPATH=. uv run --offline --no-project --with triton python scripts/dspark-compile.py staging/vllm-0.35.0 --site staging/dspark-a/site --output runs/dspark/gfx90a.json
PYTHONPATH=. uv run --offline --no-project --with triton python scripts/dflash-compile.py staging/vllm-0.35.0 --output runs/dspark/dflash-gfx90a.json
bash -n scripts/dspark-mi210.sh
bash -n scripts/rocm-python.sh
bash scripts/dspark-mi210.sh --dry-run
~~~

The portable handoff contains the controller, notices, verified plugin site, wheel, build manifest, launch scripts, selected tests and instructions. It excludes snapshots, external source caches, images and results. Create it in the checkout with a fresh output path. Compare its printed SHA-256 after transfer and extract it into an empty working directory. Re-run the dry run from there.

~~~powershell
$env:PYTHONPATH = "$PWD"
& $ctl scripts/dspark-bundle.py --build staging/dspark-a --output staging/dspark-mi210.tar.gz
~~~

### First DSpark run on one MI210

**Historical three-method procedure.** The [current session](#mini-parity-and-dspark) excludes DFlash2. Use the following only after separate authorisation, with an independent stop time and export reserve, an isolated 64 GiB MI210, the [pinned image, three directories and complete build](READINESS.md#dspark-artifacts) already local, and working Docker. Set `CDNA2_TEST_WHEELS` if the image needs offline pytest dependencies. The wrapper mounts the target, Mini draft and Inco draft read-only at `/model`, `/mtp` and `/draft`. No image pull or container network is required.

~~~sh
export ROCR_VISIBLE_DEVICES=0
export CDNA2_PLUGIN_SITE="$PWD/staging/dspark-a/site"
export INKLING2_MINI_CHECKPOINT=/models/Inkling-2-Mini
export INKLING2_DSPARK_CHECKPOINT=/models/dspark-mini-mtp
export INKLING2_DFLASH2_CHECKPOINT=/models/Inkling-2-Mini-DFlash2
export CDNA2_RESULTS="$PWD/runs/mi210-dspark-01"
bash scripts/dspark-mi210.sh --execute
~~~

The launcher requires a new results path, checks controller and package identity, and stops on any failed step. It runs the following commands in order. This listing documents the launcher, so run the sequence only once. The first two commands use the installed image without devices. The third is the first hardware check.

~~~sh
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE"
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu tests/tiers/runtime_cpu/test_dspark.py tests/tiers/runtime_cpu/test_dflash.py
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
bash scripts/rocm-python.sh -m pytest --tier gpu tests/tiers/gpu/test_dspark.py tests/tiers/gpu/test_dflash.py
bash scripts/rocm-python.sh -m cdna2.spec_bench --method dspark --mode eager --smoke --output /results/smoke
bash scripts/rocm-python.sh -m cdna2.spec_bench --method all --mode eager --output /results/eager
bash scripts/rocm-python.sh -m cdna2.spec_bench --method all --mode decode-graph --eager-results /results/eager --output /results/graph
~~~

The smoke pair runs recovery probes and one 1,024-input / 128-output request per method. The full comparison starts fresh engines in order `none, dspark, dflash2` for one prompt and in reverse order for another. Each start has three warmups and five timed serial requests. Require identical greedy IDs, including warmups and recovery, matching worker and weight bindings, successful draft calls, positive acceptance and isolated continuations in both slot orders. The graph phase rechecks the eager plan, evidence hashes, counters and streams. Check FULL target replay separately from draft graph execution.

Inspect each mode's `result.json`, paired request logs, `isolation.json`, Prometheus snapshots, `draft.json`, `draft-execution.json`, `graphs.json` where applicable, and one-second HBM samples. Report acceptance per proposal position, median decode tokens/s, first-token and total latency, and sampled peak HBM. On divergence keep `first-failure.json` with its replay command. Missing evidence, eager fallback or a failed gate invalidates the comparison. Treat any passing speed ratios as diagnostic until the original response checks and independent calibration pass.

## Mini DFlash2

This diagnostic is limited to Mini TP1, greedy decoding, seven proposals and prefix caching off. Stock vLLM loads the model and handles scheduling, verification and KV state. The plugin registers `cdna2_dflash2` through the custom speculative method interface. It leaves installed vLLM and the normal serving command unchanged. The draft is the [external Inco release](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2). Mini's own `mtp.safetensors` belongs to a different method.

### Desktop tests

Use the verified Mini directory and a dedicated directory containing only the [draft lock's](cdna2/data/dflash2.lock.json) two files, `config.json` and `model.safetensors`. Neither command downloads weights. The reference uses a short single sequence, a maximum of 128 positions and no live KV cache. Install the test and draft extras in a separate environment with a CPU PyTorch build. The following PowerShell examples use the existing local staging paths.

~~~powershell
$python = 'staging/dflash-cpu/Scripts/python.exe'
$weights = @('--checkpoint','staging/mini-fcd43a4','--draft','staging/dflash2-4f9088e')
& $python -m pytest --tier draft_cpu
& $python -m cdna2.dflash_cpu @weights --output runs/dflash-repeat/windows.json
& $python -m cdna2.dflash_cpu @weights --steps 2 --text '1, 2, 3, 4, 5, 6,' --output runs/dflash-repeat/counting.json
& $python -m cdna2.dflash_cpu @weights --steps 3 --text 'The little red boat drifted across the lake. On the far shore,' --output runs/dflash-repeat/prose.json
~~~

Use new output files each time. The default test compares normalised and raw lookups only where the supplied suffix follows Mini's greedy choices. With `--steps`, a verification pass accepts the longest matching prefix, discards the remaining proposals and chooses the correction or bonus as the next anchor. The final sequence must match a fresh target replay. Review [the desktop results](READINESS.md#dflash2-on-the-desktop) separately from GPU evidence.

For an optional Linux compiler check, use a local copy of the pinned vLLM Python sources and Triton 3.9.0. The script checks the complete source fingerprint before loading the kernel definitions. It requires no GPU.

~~~sh
PYTHONPATH=. python scripts/dflash-compile.py staging/vllm-0.35.0 --output runs/dflash-repeat/gfx90a.json
~~~

### MI210 comparison

Use an already staged stock image, a verified two-warp plugin build, and the two local directories above. To build from the local plugin, run `python -m cdna2.stage --offline --mini-expert-warps 2 --output staging/dflash-mini`. Set `CDNA2_TEST_WHEELS` if the image needs pytest extras. Run the CPU and device checks first. Start with eager execution. Continue to graph mode after the eager comparison shows nonzero acceptance and exact greedy agreement.

~~~sh
export CDNA2_PLUGIN_SITE="$PWD/staging/dflash-mini/site"
export INKLING2_MINI_CHECKPOINT=/models/Inkling-2-Mini
export INKLING2_DFLASH2_CHECKPOINT=/models/Inkling-2-Mini-DFlash2
export CDNA2_RESULTS="$PWD/runs/dflash-hardware"
export ROCR_VISIBLE_DEVICES=0
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu tests/tiers/runtime_cpu/test_dflash.py
bash scripts/rocm-python.sh -m pytest --tier gpu tests/tiers/gpu/test_dflash.py
bash scripts/rocm-python.sh -m cdna2.spec_bench --mode eager --output /results/eager
bash scripts/rocm-python.sh -m cdna2.spec_bench --mode decode-graph --output /results/graph
~~~

The wrapper mounts both checkpoints read-only. Each mode starts four engines, with the control first for one prompt and last for the other. Each start has three warmups and five serial 1,024-input and 128-output requests. The same [evidence gates](#first-dspark-run-on-one-mi210) apply to DFlash2. Graph mode reads the sibling `eager` results directory by default and checks target replay and draft execution separately.

## Diagnose Mini recall and compare decode modes

Run these focused diagnostics on the approved single-device host. Keep the server on loopback, use the locked image and checkpoint and select fresh output directories. The shell wrapper launches one container at a time. Apply the rental deadline, process timeouts and evidence caps outside it. An optional `CDNA2_KERNEL_CACHE` points to an existing private directory for this build only. Do not share it with untrusted jobs.

~~~sh
export CDNA2_PLUGIN_SITE="$PWD/staging/rebuild-one/site"
export INKLING2_MINI_CHECKPOINT=/models/Inkling-2-Mini
export ROCR_VISIBLE_DEVICES=0
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
CDNA2_RESULTS="$PWD/runs/recall" timeout -k 60 1480 bash scripts/rocm-python.sh \
  -u -m cdna2.recall --checkpoint /model --output /results
for mode in eager decode-graph; do
  CDNA2_RESULTS="$PWD/runs/$mode" timeout --signal=INT -k 75 5400 bash scripts/rocm-python.sh \
    -u -m cdna2.bench run --mode "$mode" --checkpoint /model --output /results --full-matrix || break
done
python -m cdna2.bench compare runs/eager runs/decode-graph
~~~

The recall diagnostic replays screening-6 using the original low reasoning setting and 256 output tokens. A length finish triggers a separate 1,024-token test. A third request sets reasoning effort to none at the original limit. Each row records the visible answer, finish reason, prompt and completion token usage, and reasoning counts when supplied. The client discards the reasoning text. Only an exact key, a normal stop and no tool call can pass. An alternate request never replaces a failed screening row.

The paired diagnostic starts two engines per mode, checking greedy output before and after a different first request. With `--full-matrix` each engine tests all 16 geometries three times. A divergence stops the run and saves a replay witness. It then warms up three times and times five serial 1,024-token prompts with 128 generated tokens each. The second engine uses held-out text. Both modes use the same inputs and the original application prompts. Check the observed FULL counts and output agreement before interpreting the paired ratio.

After the first engine's serial timings, `cdna2.bench run` sends **one batch of four concurrent requests**. Each user has a distinct 1,024-token prompt and generates 128 tokens. The check reuses the warm server without retries or a dedicated batch warmup, so the result may include first-use overhead. In decode-graph mode, the first engine requests graphs for 1, 2 and 4 sequences. The second requests only 1 and 2. Prefill stays eager. Use `--serial-only` on both starts of both builds to skip the check.

In `result.json` or `cdna2.bench compare`, read the row with `concurrency` set to 4. The three per-user lists follow prompt order, so the same index always refers to the same user.

| Field | What it measures |
|---|---|
| `user_ttft_ms` | Milliseconds from each request's submission to its first token |
| `user_decode_tps` | Tokens per second for the 127 tokens after each user's first token |
| `user_total_s` | Seconds from each request's submission to stream completion |
| `decode_overlap_s` | Seconds from the latest first token to the earliest last token, when all four decode intervals overlap |
| `aggregate_tps` | All 512 generated tokens divided by `elapsed_s`, from first submission to last completion including prompt processing |

Compare individual waits and rates with the medians `ttft_ms` and `decode_tps` to spot a slow user. Inspect `engine-0/concurrent.jsonl` for raw streams. Missing, incomplete, duplicate or non-overlapping streams suppress batch timings. Graph logs are periodic, so zero `full_graph_steps` means replay was unverified in that window. Treat the batch as one observation. Only serial streams enter the paired speedup and confidence interval.

These timings are diagnostic. The separate campaign still enforces all application and independent score checks before a production recommendation. The diagnostic leaves application failures visible and does not feed the qualification table.

### Validate the optimisation on a single MI210

Using the same exports as above, run the tests below one at a time. The expert sweep uses the checkpoint's real weights for layers 0 and 20 with synthetic inputs and top-eight routes. It compares one, two and four warps at 1, 2, 16 and 512 tokens. Inspect the output equality checks before using timings to change a kernel. The separate Transformers run tests two short token sequences and two greedy steps per sequence. Its PyTorch adapter uses the packed expert weights and explicit activation rounding, with no vLLM calls. These local reference scores have limited coverage and cannot qualify a campaign.

~~~sh
CDNA2_RESULTS="$PWD/runs/matrix" bash scripts/rocm-python.sh -m cdna2.expert_timing \
  --checkpoint /model --output /results
CDNA2_RESULTS="$PWD/runs/reference" bash scripts/rocm-python.sh -m cdna2.hf_reference \
  --checkpoint /model --output /results/score.json
for mode in eager decode-graph; do
  CDNA2_DIAGNOSTIC_SCORES="$PWD/runs/reference/score.json" \
  CDNA2_RESULTS="$PWD/runs/model-$mode" timeout --signal=INT -k 70 3850 \
    bash scripts/rocm-python.sh -m pytest -p no:cacheprovider --tier model \
    --mini-mode "$mode" --probe-context-limit --junitxml=/results/test-results.xml
done
~~~

Each model run includes a cache-disabled and a cache-enabled engine. The original low-effort suite runs with caching off. Both engines test the alternate `reasoning_effort="none"` setting. It can still yield reasoning tokens. If the original recall row ends at the length limit, `--probe-context-limit` records one extra low-effort attempt with the same prompt using the remaining context. Passing the retry leaves the original failure in place. The graph mode requires observed FULL counts for serial generation. Test failures return a nonzero exit code. Run both modes separately if your shell stops on the first failure.

### Compare Mini expert launches

Use the same trusted build inputs and a different output directory. The opt-in build uses two warps only for a grouped launch with 128 experts, output width 2,304 and input width 1,152 or 2,304. All other shapes use four. No checkpoint, dtype, quantisation or routing settings change. First run the default four-warp graph benchmark above, then run the candidate on the same GPU.

~~~sh
python -m cdna2.stage --offline --output staging/two-warps --mini-expert-warps 2
CDNA2_PLUGIN_SITE="$PWD/staging/two-warps/site" CDNA2_RESULTS="$PWD/runs/two-warps" \
  timeout --signal=INT -k 75 5400 bash scripts/rocm-python.sh -u -m cdna2.bench run \
    --mode decode-graph --checkpoint /model --output /results --full-matrix
python -m cdna2.bench compare runs/decode-graph runs/two-warps
~~~

Confirm FULL replay on both builds and inspect every paired output. The comparison rejects a simultaneous change to graph mode and launch size. An earlier diagnostic archive without a warp field used the fixed four-warp launch.

### Compare Mini packed weight loading on a single MI210

Keep the stock image, verified snapshot, device and cache settings from the preceding section. Build into fresh directories. The first command retains the two-warp grouped control. The second selects a grouped loader that reads each packed byte and each block scale once per tile. It uses a nibble lookup for NVFP4 and an FP16 representation of E4M3 followed by exact power-of-two scaling for MXFP8. Activation rounding, FP32 accumulation order and the three loop passes stay unchanged.

~~~sh
python -m cdna2.stage --offline --output staging/group-control --mini-expert-warps 2
python -m cdna2.stage --offline --output staging/group-lut --mini-expert-warps 2 \
  --mini-projection lut-32x128+lut-32x64
python -m cdna2.stage --offline --output staging/mini-linear --mini-expert-warps 2 \
  --mini-projection lut-32x128+lut-32x64 --mini-linear-plan scripts/mini-mi210-linear.json
export CDNA2_PLUGIN_SITE="$PWD/staging/group-control/site"
CDNA2_RESULTS="$PWD/runs/control-profile" bash scripts/rocm-python.sh -u -m cdna2.profile run \
  --checkpoint /model --output /results --mode decode-graph --input-tokens 1024 --output-tokens 9 --requests 3
CDNA2_RESULTS="$PWD/runs/direct-sweep" bash scripts/rocm-python.sh -u -m cdna2.expert_timing \
  --checkpoint /model --output /results --single
export CDNA2_PLUGIN_SITE="$PWD/staging/group-lut/site"
CDNA2_RESULTS="$PWD/runs/group-sweep" bash scripts/rocm-python.sh -u -m cdna2.packed_timing \
  --checkpoint /model --output /results
CDNA2_RESULTS="$PWD/runs/linear-sweep" bash scripts/rocm-python.sh -u -m cdna2.linear_timing --output /results
CDNA2_PLUGIN_SITE="$PWD/staging/mini-linear/site" CDNA2_RESULTS="$PWD/runs/schedule-sweep" \
  bash scripts/rocm-python.sh -u -m cdna2.packed_timing --checkpoint /model --output /results --schedule
~~~

The third build adds one-row BF16 launch settings. Each plan row gives stream count (zero for ordinary projections), output width, input width, column tile, warps and split-K flag. Other shapes and multirow launches retain their defaults. The optional schedule sweep varies compiler settings individually on the selected expert tiles.

To test the occupancy hint, use a separate build with the third command and add `--mini-decode-waves 3`. It applies `waves_per_eu=3` only when the guarded Mini loader has exactly eight routed slots. It leaves the two expert warps unchanged. Compare this build with the third build, keeping the same linear plan.

The direct sweep records rejected single-row reductions and direct MFMA variants on fixed layer 0 and 20 weights. The grouped sweep uses the experimental build's retained original kernel branch for its control. It validates BF16 output bits and mixed rows before timing captured launches at 1, 2, 16 and 512 tokens. Timings from these sweeps have different launch methods. Compare variants within each sweep. The linear sweep uses synthetic BF16 projections at Mini dimensions.

Run the model tier and profile separately on each finalist. Use `-m cdna2.layer_probe --checkpoint /model --output /results` in a fresh diagnostic container to compare the streamed decode against teacher prefill. The probe checks the replayed positions and all 48 layer visits. A separate control with `--unsplit` uses prefill attention on both paths. These probes add GPU buffers and must stay out of performance runs.

~~~sh
for item in group-control:0 group-lut:0 group-lut:1 group-control:1; do
  build=${item%:*}
  CDNA2_PLUGIN_SITE="$PWD/staging/$build/site" CDNA2_RESULTS="$PWD/runs/$build" \
    timeout --signal=INT -k 75 3300 bash scripts/rocm-python.sh -u -m cdna2.bench run \
      --checkpoint /model --output /results --mode decode-graph --full-matrix --engine "${item#*:}" || break
done
python -m cdna2.bench compare runs/group-control runs/group-lut
~~~

Start 1 uses the first start's single-request reference. Each new server has a unique start ID since Linux process IDs may repeat across containers. Same-mode build comparisons require distinct mounted site hashes, unchanged inputs, verified serial FULL metrics, three complete warmups and five complete streams per start. Inspect the separate trace for actual graph launches and the 1 Hz host samples for peak HBM. See the [single-device measurements and limitations](READINESS.md#single-request-mini-results).

The optional sequential runner `scripts/mini-queue.sh` expects `MI210_EXPECTED_HOST` to match the authorised machine's short hostname, `WORK_END_UTC` to give the absolute work cutoff and `INKLING2_MINI_CHECKPOINT` to point at the verified Mini directory. Arrange shutdown separately. To run a profile using the control from above, use `bash scripts/mini-queue.sh group-control:profile:control-profile` on the designated host.

## Profile prefill and decode

On one gfx90a die, point the wrapper at the pinned Mini checkpoint and a new output directory. The first command starts an isolated eager server, verifies the worker, warms it, sends five untraced streaming requests, then captures prefill and decode separately. The second command rebuilds the same report from the saved request log and worker traces on a CPU.

~~~sh
bash scripts/profile-mini.sh /models/Inkling-2-Mini runs/mini-profile --input-tokens 1024 --output-tokens 64 --requests 5
python -m cdna2.profile report runs/mini-profile
~~~

Read the first row under **PREFILL** and **DECODE** for the largest measured GPU-time contributor in each phase. Each row shows the kernel symbol, operation, calls, total milliseconds and share of summed kernel time. Known plugin symbols also identify the source file. `profile.json` contains the full ranking. Scheduler annotations must account for every expected token in the selected phase.

Throughput is the median across the untraced requests. Prefill uses input tokens divided by time to first output token, which includes scheduling, first-token sampling and transport. Decode uses output tokens after the first divided by the first-to-last streaming interval. Overlapping kernels contribute to the sum of GPU durations. A kernel’s share identifies where to investigate, and a repeat of the untraced workload measures the actual gain.

## 1. Build a repeatable experiment

Implement a Python CLI named `cdna2` with `doctor`, `prepare`, `plan`, `run`, `status`, `resume`, `analyse` and `export`. Provide CPU-only dry-run and replay modes. Make the queue independent of the chat session. A campaign manifest specifies an absolute UTC stop time, reserve, allowed GPU IDs, approved checkpoints, storage/transfer cap, artifact destination and maximum retries. Require a valid deadline for remote execution.

Each trial has an immutable input manifest and a stable ID derived from its full configuration, code, model, fixtures, hardware and repetition number. A retry has its own attempt number. Keep an append-only event journal and use atomic renames for completed artifacts. Lock GPUs and the campaign against duplicate launches. After interruption, reconcile process identity and artifact hashes before resuming.

Capture the exact image digest, source SHA, dirty diff, package versions, driver, device IDs, topology, GPU temperature and clocks, CPU, memory, filesystem headroom, environment allowlist, model/tokenizer revisions, prompts and token IDs, decoding flags, cache settings, graph replay evidence, active kernel classes and executed precision. Retain redacted command lines and stdout/stderr. Never log secrets, full environment dumps or model weights.

## 2. Accuracy ladder

### Coverage by model

| Model | Required coverage on MI210 | Reported metric |
|---|---|---|
| Inkling 2 Mini | Q0–Q5 on the official mixed NVFP4/MXFP8 checkpoint. Test transitions between expert formats and repeated loop passes | End-to-end quality, isolation, latency, tokens/s and memory |
| Inkling 2 Small | Q0–Q2 for native Small. Test its 40 NVFP4 and 8 MXFP8 expert layers using the published layouts. Include routed gate/up and down projections and combine | Error and latency per operation, routed rows/s and memory per shape |
| Amazon Ergo | Q0–Q2 for MXFP4. Model 256 routed experts, 8 selected per token and one shared expert. Check routing weights, output RMS normalisation and merge order against the pinned implementation | Report per-stage and combined layer results only for the stages actually exercised |
| [Mistral 5 Nano and Flash](MISTRAL-5.md) | Audit all headers, verify assembled drafts and compare CPU replays. Compile and interpret direct, grouped, paired, fused, vocabulary and recurrent kernels offline. | All 262,144 logits, 512 draft experts, sparse selections through 256K, forced prefix recovery, restricted draft timings and build statistics. Genuine target acceptance and device results remain unverified. |
| [Mistral 5 Nano on one MI210](prompts/mi210-nano.md) | After the audited Mini study and Small/Ergo checks, compare MXFP8 decoders, routed experts at five row counts, recurrent updates at three widths and three full-vocabulary greedy decisions. | Record errors, winning IDs and scores, seven event times per configuration, medians and peak allocated bytes. Audit all four jobs separately from the CPU rehearsal. |
| [Nano full checkpoint](prompts/mi210-nano.md#full-text-model) | Stage during untimed Mini checks. After all four Nano controls, test sparse target and draft pages, then the full text target at 4K, then draft depths 1–3 if admitted. | Record disk and transfer usage, selected positions, cache integrity, peak HBM, greedy parity, rollback, acceptance by position and latency. |

Read pinned configs, tensor indexes and safetensors headers to construct each fixture. Keep only the required rows, blocks, scale tensors and matching expert IDs. Where authorised, fetch bounded byte ranges, verify range support before accepting the body and abort if a server sends a whole shard unexpectedly. Record source revision, offsets, shapes, byte counts and hashes. Enforce the cumulative transfer budget. Use separate fixture kinds for real weights and synthetic inputs. For synthetic routing preserve the full router dimension and distinguish sampled active experts from a complete layer. Never infer full-model accuracy, throughput or memory residency from a layer test.

### Test levels

| Level | Procedure | Failure action |
|---|---|---|
| Q0 — format | Exhaustively test E2M1 values, NVFP4 16-value blocks with E4M3 and global scales, and MXFP4/MXFP8 32-value blocks with E8M0 scales. Verify MXFP8 element encoding against metadata. Check scale direction, boundaries, subnormals, signs, non-finites, padding, packing order and sharding. | Disable only the failing format/layout. No silent clipping or scale substitution |
| Q1 — kernels | Compare CPU FP32/FP64 independent decode plus matmul with GPU output on small deterministic fixtures, then actual layer shapes. Use matching activation rounding. Record max absolute error, relative L2, cosine, non-finite counts and worst coordinates. | Reject unexpected non-finites, incorrect layout or violation of a predeclared dtype/shape error envelope |
| Q2 — layer | Check router choices including ties, gate/up, activation, down, weighted combine, each applicable expert format, loop passes or shared experts and attention boundary positions. Include repeated experts, skew, empty experts and TP shard boundaries. | Save the first divergent stage and smallest input. Never mask a failed stage with final-output similarity |
| Q3 — model | Score identical token sequences under teacher forcing. Gather target logprobs and top candidates, valid token counts, average negative log-likelihood and perplexity. Compare fixed greedy continuations, near-tie margins and first divergence. | A clean runtime control establishes regression parity only. Require independent reference evidence for an accuracy claim |
| Q4 — isolation | Run the Mini matrix below, then restart the engine and repeat. Test each execution mode separately. | Quarantine any suspect configuration. No serving recommendation while cross-request effects are unresolved |
| Q5 — application | Fixed short-answer, arithmetic, structured JSON, multi-turn, long retrieval and tool-format examples. Check parsability, answers, stop behaviour and reasoning boundaries without executing tool calls. | List failing case IDs and exact outputs. Keep a disjoint confirmation set |

**Reference construction.** Use an independent implementation of the publisher's checkpoint semantics for a small set of teacher-forced sequences. Prefer a verified publisher/Transformers path with matching scaling, activation rules, loop count and tokenizer. Where unavailable, implement explicit dequantisation and stage-wise reference operations on CPU, streaming layers if needed. Record which stages are independently covered. A BF16 reconstruction alone may omit activation quantisation. Do not call it ground truth for the original recipe. Never use the candidate as its own oracle.

**Initial qualification rules.** Require exact lossless packing and discrete invariants. Derive floating-point envelopes from known rounding operations and independent reference fixtures per format and shape, check them into the test suite and reject uncalibrated cases from qualification. Retain the branch's strict absolute logprob difference below 0.10 where its test applies. For equal-semantics candidate screening, flag mean target NLL deterioration above 0.01 nats/token, target logprob differences above 0.10, any new deterministic task failure or any unexplained high-margin top-1 change. These are additional screening limits, not proof of quality. Report raw distributions and coverage. Never widen thresholds in response to candidate failure.

### Mini isolation regression

The cache-off plugin trial uses the first generation on each of two fresh servers. On the first server, generate A alone. On the second, finish an unrelated B request before generating the same A alone. On each server also generate [A, B] and [B, A] and compare A to that server's solo A. Each input has 65 tokens. The client waits for all 16 greedy output tokens and compares their IDs and selected-token log probabilities. A changed token or a difference of at least 0.10 nats on a shared prefix fails the trial. The saved witness includes the original token IDs, scores and request order for replay.

The plugin GPU smoke checks compare identical BF16 rows in the projection and residual kernels at physical batch sizes of 65 and 130. They also exercise Mini’s dynamic convolution taps with 2304 input features and 96 output coefficients at 65 versus 130 and 65 versus 512 rows. Any differing bit fails the comparison.

For the output head, run `bash scripts/rocm-python.sh -m pytest --tier architecture -k stock_mini_fp32_head`. This tests identical BF16 input rows at the same two batch-size pairs, through the stock FP32 output path with 8192 vocabulary columns. A failure reports the number of differing FP32 logits and their largest absolute difference. The real-checkpoint test below separately measures the effect on selected tokens and their scores.

The cache-off model tier replays the seven upstream ARM D prompts through the HTTP API, first individually and then in one mixed batch. Each prompt generates one greedy token. The test records token IDs and log probabilities in `chunked-prefill.json` and requires matching tokens with an absolute score difference below 0.10 nats. On the upstream in-process fix, prompts of 1027, 2049 and 2051 tokens passed this threshold with differences of 0.046, 0.090 and 0.061 nats. Their hidden states still differed. ARM D’s internal layer attribution is specific to the patched runtime. [Upstream investigation](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/docs/plan/items/R28-multichunk-decoder-residual.md)

1. On the stock image, require plugin resolution, signed NVFP4 and MXFP8 projections, and a worker record for each rank. Test the real Mini checkpoint with the loopback client. When comparing the optional legacy control, preserve the unmodified T3 result separately. Plugin checks and T3 are distinct tests.
2. In fresh engines compare A, B, AA, BB, AB and BA with equal 65-token lengths. Change partner content only. Compare the same request in the same slot using fixed target token IDs. Repeat at least three times, with cold and warm state, prefix cache off then on. Check repeated calls, reordered requests and mixed lengths around 512, 1024 and 2048 tokens.
3. Separate tiny numerical changes caused by batch geometry from partner-content dependence at constant geometry. Reproduce suspicious differences with the same seed, shape and process mode. Preserve both in-process and multiprocess behaviour. Do not label every top-1 tie a leak.
4. For a plugin failure, save the request pair, worker records, token scores and logs from that runtime. For a legacy failure use the pinned [diagnostic script](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/db9e2b9628f90a33655f3102c94108b59c0348cc/vllm_0.34.0_inkling/tests/qualification/diag_batch_isolation_tp1.py). Run R for metadata, slot ownership and stale buffers, G for partner content and K for production-shape quantisation. Use separate disposable processes for R and G. Keep intrusive probes outside timing runs. If a fix is found, rerun the original failing case and the full relevant matrix from clean engines.

## 3. Speed and memory

Apply the full request matrix to Mini. Run the kernel rows for both expert formats in native Small and for MXFP4 in Ergo, starting with one-token decode and a batched case. Measure routing, unpacking, gate/up, activation, down and combine separately from any fused path. Include warm-up, execution mode, shapes, active experts and tensor source. Compare each kernel variant against a matched baseline for the same checkpoint and layer format.

| Stage | Inputs and concurrency | Repetition |
|---|---|---|
| Smoke | 128 input tokens, 32 generated, concurrency 1 | One untimed sanity request |
| Primary | 1,024 input, 128 generated, concurrency 1, TP1 | Warm to stable replay, minimum 3 warm-ups and 5 timed runs per configuration |
| Curve | Same lengths at concurrency 2, 4 and 16 within capacity | Screen with 3 trials per point, confirm interesting points with 5 or more |
| Context | 128, 1,024 and 3,840 input, 128 generated, concurrency 1 and 4 | Fit within effective 4,096 context including special tokens. Count after templating |
| [Mini KV precision](#mini-kv-precision) | BF16 and isolated INT8 storage at 4K, then cached conversations at 256K | Require 256K for production. Defer 1M pending a separate memory check |
| Kernels | Actual layer dimensions and shard sizes, token rows 1, 2, 4, 8, 16, 32, 128, 512 | Warm JIT separately, synchronise device events and repeat until stable |
| Confirmation | Matched baseline and best candidate, separate held-out prompts, same GPU | Aim for 10 or more paired trials across at least two fresh starts, interleaved AB/BA blocks |

Use a local streaming client and a monotonic clock. Fix seed, prompt token IDs, reasoning settings, sampling, concurrency, cache state, request schedule and output length. Use a supported fixed-length mode for speed only. Count actual output tokens including reasoning, exclude prompt tokens and log truncated completions. Never count SSE chunks as tokens. Disable prefix reuse for the main curve and test cached serving separately. Record cold load, JIT, graph capture and first request separately. Confirm actual graph use on each shape.

- **TTFT** is the interval from submission to first generated token. **TPOT** is the interval from first to last token divided by output count minus one. For fewer than two tokens TPOT is undefined. Decode tokens/s is its reciprocal.
- **Aggregate throughput** is all completed output tokens divided by elapsed wall time for a defined cohort. Include errors, timeouts and success fraction. Distinguish TP2 from two independent TP1 servers. Report per-device and total results.
- Measure peak and steady per-device HBM, packed weight bytes, temporary expansion, KV allocation and capacity, CPU RAM and utilisation. Use trace evidence or engine instrumentation for prefill time. TTFT includes other costs.
- Collect a short separate ROCm trace after warm-up. Attribute decode time to projections, routed experts, quantisation, routing/combine, attention, collectives and idle gaps. Report overlapping work explicitly. If tracing is unavailable use device events and label attribution partial.

### Optional Mini chat profile

Inspect the separate command offline with `python -m cdna2.mini_chat plan`. For a separately authorised server inside the staged ROCm environment with the verified plugin and local checkpoint, use `python -m cdna2.mini_chat serve --checkpoint /model`. It listens on loopback at port 18080 as `mini-campaign`. The short MI210 queue never starts this profile.

The 270,336-token window fits 262,144 rendered input tokens and up to 8,192 generated tokens, including thinking and closing markers. Count tools, system messages and chat formatting in the input. vLLM enforces a combined window and a generation cap. A longer prompt leaves less room for output. Chat requests default to high effort. Set `reasoning_effort` per conversation if needed. Changing effort during a conversation can invalidate the cached prefix.

This experimental profile uses TP1, BF16 KV, one sequence, chunked prefill, a 16,384-token retention interval and ordinary graph decode. The 2,048-token scheduler budget is provisional. Use `--max-num-batched-tokens` after the [short scan](prompts/mi210-diagnostics.md#prefill-budget-scan). The historical 262,912-token diagnostic remains separate. Neither that result nor an offline command check establishes performance or capacity for the new profile.

### Mini KV precision

**Ordinary Inkling 2 Mini, TP1, one conversation at a time.** Keep the existing 4K tests and their thresholds. A production profile must handle at least 262,144 tokens of history plus the new turn. Use short and isolated tests for iteration, then confirm meaningful changes at 256K. Defer further 1M runs until prefill or cache optimisations warrant a new limit check. Report 1M support separately. The [BF16 checks](prompts/mi210-diagnostics.md#inkling-follow-ups) use a separate context limit and measure prefix reuse at the actual branch point. The [isolated INT8 build](MINI-KV.md) has CPU component evidence and awaits the [MI210 checks](TASKS.md#fused-int8-kv-cache).

Start with the [scheduler budget scan](prompts/mi210-diagnostics.md#prefill-budget-scan) on 1K and 8K prompts. Compare 512, 1,024, 2,048, 4,096 and 8,192 at fixed context capacity. Treat 2,048 as a candidate pending the results. For 256K use one sequence and explicitly pass a tested `--max-num-batched-tokens` greater than 512. This changes prefill scheduling only. The new user turn remains 512 tokens.

| Configuration | Full-attention keys and values | Attention arithmetic |
|---|---|---|
| BF16 reference and fallback | BF16 throughout | BF16 matrix inputs, FP32 softmax and accumulation |
| INT8 candidate | Store signed INT8 with separate K and V scales per token and KV head. Convert each tile to BF16 inside the attention kernel | Same as the reference |

Vary KV storage only for the eight full-attention visits. Keep the 40 sliding-window caches and convolution state in BF16. Preserve all three loop passes and checkpoint precision. Defer native INT8 matrix multiplies. Disable speculation for both configurations.

| Test | History to reuse | New input | Generated | Total tokens | Purpose |
|---|---:|---:|---:|---:|---|
| 4K window | 0 | 1,024 | 128 | 1,152 | Existing primary timing with prefix caching off, alongside the 4K correctness suite |
| 256K cached | 262,144 | 512 | 256 | 262,912 | Required production workload |
| 1M limit | 1,047,808 | 512 | 256 | 1,048,576 | Exercise the [model limit](cdna2/data/models.lock.json) including output, subject to the [MI210 memory check](REVIEW-RUNBOOK.md#mini-kv-capacity) |

Count all tokens after templating. For each long case, enable prefix caching, start cold and build a conversation up to the specified history. Replay the same recorded turns on both configurations. Time follow-ups with distinct 512-token suffixes branching from that history. Verify prompt IDs and require the expected history in `usage.prompt_tokens_details.cached_tokens`. Report cold prefill and cache misses separately from warm hits.

Run untimed retrieval checks with known answers near the beginning, middle and end of the history. Compare warm and cold answers, fixed-target log probabilities and greedy continuations against BF16. Record the first divergence and apply the existing [accuracy ladder](#test-levels). Retain independent checks and the original recall case. Use fixed output lengths only for timing.

Report decode tokens/s, time to first token, peak HBM and usable cache capacity per configuration and length. Compare cached turns separately from the uncached baseline. Follow the repetition and pairing rules above. Consider INT8 only if accuracy holds and it delivers a measured speed or capacity benefit. Record a capacity improvement separately from a speedup. Keep BF16 as the fallback.

## 4. Result store and analysis

The runner's evidence layout uses the following paths. Files appear when the underlying check produces evidence.

~~~text
runs/<campaign>/
  manifest.json       queue.jsonl         events.jsonl
  environment.json    checksums.sha256    changes.patch
  trials/<id>/<attempt>/
    config.json       status.json         command.json
    accuracy.jsonl    requests.jsonl      telemetry.jsonl
    dispatch.json     logs/               traces/
  report/
    summary.md        index.html          trials.csv
    comparisons.csv   failures.json       next-run.json   components.csv
~~~

Use versioned JSON schemas. Include model ID, revision, format, scope (kernel, layer or full model), fixture kind and coverage in all comparisons. A request row carries trial, attempt, prompt ID, repetition, timestamps, input/output token counts, TTFT, TPOT, completion status and error. An accuracy row carries reference ID, stage, case, position, expected and observed values, tolerance and verdict. Use null for missing values. Record unsupported, blocked, failed, timed out and incomplete distinctly. Never count them as passes or zero-speed measurements.

Rebuild the report entirely from raw files without a GPU or network. Group by identical checkpoint revision, input, output, device, precision, concurrency, TP, mode and software stack except the explicitly varied factor. Show a reason for unmatched trials. Keep alternative-precision comparisons separate. Give each candidate an accuracy verdict, speed effect, HBM effect and evidence links.

The HTML report should include a sortable compatibility table, decode speed versus concurrency, TTFT versus context, paired latency changes, memory use, accuracy drift and trace breakdown. Separate model serving from component results and give Small and Ergo their own per-format tables. Display untested model metrics as unavailable. The Markdown summary should start with the fastest qualified profile per workload or state that none qualified. Include the first failing test, reproduction command and next experiment. Show diagnostics even for failed configurations, outside recommendation tables.

**Decision rule.** Compare paired ratios on the same GPU. Report sample counts, medians, spread and a paired 95% bootstrap interval by independent trial block. Mark small samples provisional and avoid tail-percentile claims without enough requests. Use a proposed 5% median decode gain with interval above parity, no new correctness failures, no material memory expansion and no more than 5% median TTFT regression for the default interactive profile. Record trade-offs separately. If quality evidence, repeated starts or matched controls are missing, the result is provisional. Keep slower and failed experiments in the report.

## Implemented evidence contract

The first screen covers a subset of the qualification targets above. Real Mini runs currently produce at most a provisional result. An independent score file, good HTTP results or a successful launch alone cannot promote a profile.

- **Q0–Q2.** The scalar reference uses explicit E2M1, E4M3FN and E8M0 grids, nearest-even boundaries, rowwise NVFP4 four-versus-six MAE and MXFP8 power-of-two blocks. Test odd K with zero padding. Reject nonfinite data, negative scales, bad counts, invalid sharding and altered manifests. Use physical [row, K/block] scale storage even when metadata describes 32×32 training blocks. Compute the NVFP4 outer multiplier from amax divided by the checkpoint denominator. MXFP4 is weight-only in these screens.
- Compare exact codes and signed unit projections. Official one-hot probes at 0, block−1, block and K−1 must match BF16-rounded CPU values exactly. Synthetic dyadic component inputs have unit or power-of-two scales and binary fractions. Their FP32 products and bounded sums are exactly representable. The existing 1e-4 screening bound and the FP64 1e-11 stage check are diagnostic only. No production-shape rounding envelope has been calibrated.
- For Inkling, bias changes selection only. Apply the route weight before the down projection. Keep the raw gate for sigmoid, apply caps to the two linear factors and check the interleaved ordering. For Ergo, use squared ReLU, individual RMS normalisation, routing weights and the separately normalised shared branch. The narrow stage fixtures use FP64 and a full-width router. The reference follows [Transformers Ergo](https://github.com/huggingface/transformers/blob/main/src/transformers/models/ergo/modeling_ergo.py), reviewed blob `bc65667ad25f736cf19145f6bb70e0e42faf0691`. Stable low-ID tie selection is a deterministic fixture convention. These checks cover components of the layer.
- **Q3.** See [independent scores](READINESS.md#independent-mini-scores). Flag top-1 changes with a reference margin above 0.10 nats. Record smaller-margin changes separately. These are next-token decisions under identical prefixes. Supply `greedy_token_ids` for an exact free-running check. A missing continuation leaves that check unresolved.
- **Q4.** The first matrix uses (65, 65). Full runs use equal lengths 65, 511/512/513, 1023/1024/1025 and 2047/2048/2049 plus (65, N) and (N, 65) for N = 512, 1024, 2048. Run each three times per engine in A, B, AA, BB, AB, BA order. The cache-off plugin's teacher-forced matrix begins warm after the greedy checks. Test eager cache off, graph cache off and eager cache on separately. Check same-slot partners separately from single-to-batch geometry. Either divergence at or above 0.10 stops that attempt. The HTTP index identifies a logical slot. Actual batch membership and physical slots require the eager diagnostic metadata. The HTTP and in-process diagnostics use the same seed strings with automatic special tokens disabled.
- **Q5.** Use screening cases on start one and disjoint confirmation cases on start two. Fail truncated answers, leaked reasoning delimiters, unexpected tool calls, wrong answers and malformed JSON. Never invoke generated tools.
- **Performance.** Reject missing stream end markers, usage or token IDs, changed prompt tokens and non-length finishes. For a coalesced single event TPOT is unavailable. Pair identical token IDs, engine, block and prompt. Resample paired blocks. Reject duplicate keys and missing requests. Under v0.35.0 only completed FULL runtime statistics map to the full-graph replay branch. Capture messages and PIECEWISE stats do not suffice. Log windows are coarse, so require independent trace confirmation before promotion.
- **Recovery.** Verify the sidecar and every member. Redacted status hashes refer to archived bytes. An unverified attempt cannot unlock a dependent trial. The transfer cap accounts for reserved samples and each attempted mounted ZIP plus sidecar. Storage polling is a soft stop. Use a filesystem quota for a hard ceiling. Keep the private manifest and credentials outside the exported evidence.

## Grouped expert diagnostics

The first scope continues to exercise the independent weight-only projection and router checks. Full scope adds three `experts` trials, two for native Small and one for Ergo. Each runs a 64-wide fixture with a separate scalar byte decoder before testing both projections at the release dimensions. Only the selected bank of 8–16 experts is allocated. Signed, one-nonzero-per-row synthetic weights make every output independently computable at full width. These fixtures test dispatch and arithmetic. They do not model the distribution of real activations or qualify a full model.

1. Use 384 router columns for Small and 256 for Ergo. Choose eight experts per token. Exercise repeat visits to one bank, reversed order, spread across the two shard halves, and a skewed case with seven experts in common. Validate global expert IDs and compact local indices before either projection.
2. For Small, use the staged CDNA 2 `project` function for gate/up and down, including its NVFP4 or MXFP8 activation rounding. Use the stock vLLM route aligner, interleaved pairs, sigmoid of the original gate and the configured softcaps. Apply the route weight before the down projection. The new Small checks depend on plugin smoke and run independently of Mini weights.
3. For Ergo, use BF16 activations and packed MXFP4 weights. Compare an unfused projection followed by squared ReLU to a fused projection with an explicit BF16 boundary. Read the correct routed activation slot in the down projection. Normalise each output separately, apply its expert scale and BF16 routing weight, accumulate in FP32 and round the routed sum to BF16. Compare a fused RMS/merge candidate against the unfused implementation. Add the separately normalised shared branch last. The shared fixture uses identity and negative identity BF16 weights. Activation equivalence to the MXFP4 checkpoint remains unverified.
4. Require exact IDs and BF16 stage outputs on these deterministic fixtures. Allow up to 1e-6 absolute error on Small FP32 routing weights. Record each stage immediately in `accuracy.jsonl`, halt a failed case before timing and retain its pattern, stage and worst coordinate. Compare diagnostic medians only for matching model, format, pattern, operation and dimensions. Deployment needs calibrated envelopes on representative data, device evidence and an independent reference.
5. Use `python -m cdna2.expert_fixture` to reproduce the 12 full-width CPU reference digests. Use `python -m cdna2 prepare --verify-samples staging/official-prefixes --cap-bytes 2290984` separately. This checks the hashes of the downloaded bytes, all complete decoded projection rows with signed dyadic dot products, and real support tensors. The probe fingerprints are derived regression anchors. They cannot certify publisher-level equivalence.

The [vLLM registry on main](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py) lists Ergo. Its [platform dispatch](https://github.com/vllm-project/vllm/blob/main/vllm/models/ergo/__init__.py) imports the NVIDIA implementation in the reviewed blob `cb1d233e03b59e6289870e473a6ca7933231e615`. The pinned v0.35.0 registry has no Ergo entry. Recheck platform dispatch, weight layout, router rounding, per-expert RMS and shared merge before using future upstream support. The independent stock component trials stay available if the plugin fails.
