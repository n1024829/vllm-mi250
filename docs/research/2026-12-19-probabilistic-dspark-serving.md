# Mini DSpark serving

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

Production targets four people sharing one MI250. ROCm exposes [two independent GPUs with 64 GB each](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi250.html). Use the same [two-chat configuration](../../configs/mini-256k.yaml) on each die. One replica passed the [MI210 study](2026-12-19-mi210-records/README.md) with two independent 262,144-token histories. The two-die configuration still needs testing on MI250.

## One final MI210 check for one replica

**19 December results.** The selected `q8local` reader matched all six cases and won 12/12 pairs at both widths. Solo decode reached 73.36 tokens/s. Two concurrent replies reached 25.98 and 33.39 tokens/s with no preemptions. The initial server lacked the required worker log evidence. The retry enabled logging for the worker and rechecked the original selection and both build hashes.

Use the complete pinned Mini snapshot including `mtp.safetensors` and the locally cached [runtime image](../../src/vllm_cdna2/data/runtime.lock.json). The launcher starts one isolated container on GPU 0. It publishes no ports, performs no downloads and exits after the run. It leaves the rental running. Use a fresh results directory.

```bash
tar -xzf mini-final.tar.gz
bash mini-final/run.sh --run "$INKLING2_MINI_CHECKPOINT" "$PWD/mini-results"
```

The [startup check](../../tests/helpers/mini_reader_gate.py) compares the original BF16 full-attention reader and `q8local` on the MI210 before loading Mini. Both builds fuse W13 during eligible packed verification steps. The check uses synthetic tensors with separate shuffled pages. It runs in a child process that releases its GPU allocations before the server starts.

- Require bitwise agreement on FP32 partials, log masses and final gated BF16 outputs across six cases. These include short and 256K histories, uneven lengths and a padded two-user batch with eight live rows for one user and one for the other.
- Time both readers at 256K with one and two active users. Each of 12 pairs alternates the running order and averages five warmed graph replays per reader, including scratch initialization and merge. At **each** width, require at least nine wins and a median candidate/original time ratio of 0.95 or less.
- A mismatch, insufficient speedup, probe error or five-minute timeout selects the original reader. Inspect `reader.log`, `reader.json` (when available) and `selection.json`. The check measures the attention operation. Its result alone cannot establish model accuracy or an end-to-end speedup.

The client starts Mini once with the selected reader and fills two separate 262,144-token prompts serially. Each contains a different code to retrieve. It then sends one solo coding request followed by two simultaneous coding requests. Follow-ups append the expected visible answer and a new user message to each original prompt. The first chat branches twice from that answer. All three coding responses can stop naturally or reach 512 tokens.

Read `mini-results/report.json` alongside `server.log`. A pass requires correct private lookups, the requested packed probabilistic worker and BF16 cache bindings, at least 262,144 hits on each warm turn, overlapping generation in the burst and no preemption. Inspect first-token latency, per-user decode, slowest reply, token caps and sampled HBM. An empty device list means HBM telemetry was unavailable. This is a capacity and performance check with synthetic histories. It cannot establish sustained residency, coding accuracy or a sampler speedup.

### Why these settings

- **4,096 tokens for a lone request, up to 128 total for two.** The pinned vLLM scheduler ignores `long-prefill-token-threshold` when only one request is running or waiting. Each serial 256K fill takes 64 scheduler steps. The [attention code](../../src/vllm_cdna2/kernels/common/attention/parity.py) splits large single-request batches internally. When another request arrives, the 64-token per-request threshold applies automatically. Keep adaptive thresholding off so vLLM cannot raise that cap. Two prefills can schedule 64 + 64 rows and a verifier alongside a prefill can schedule 8 + 64. Both fit the 168-row limit for multiple requests. The cap lifts when one request remains. No restart or cache flush is needed.
- **Stock asynchronous scheduling, prefix caching on, periodic retention off.** Setting the interval to zero keeps prompt boundaries. Two 256K histories need 18 GiB for full attention per die. The CPU estimate adds about 0.46 GiB for retained local state, down from 5.93 GiB with checkpoints every 16,384 tokens. Keep earlier messages unchanged when appending a turn. Editing old messages may cause a long refill.
- **92% GPU memory budget.** vLLM sizes admission for the configured 4,096-token ceiling even when two requests share a much smaller step. This raises the conservative KV budget including in-flight work from 19.05 to 34.98 GiB per replica. The previous 550,447 reported tokens imply a 36.62 GiB pool under the original block layout. Check actual capacity, cache hits and preemptions on the MI210. Idle history retention is unchanged.
- **Temperature 1, seven probabilistic proposals, standard rejection and BF16 KV.** The [q8local reader](2026-12-19-mini-readers.md) processes eight query rows per request. KV precision stays BF16 on both paths. The [INT8 accuracy issues](2026-12-19-mini-kv.md) remain separate. If selected, both q8local widths must appear in the server log. This verifies dispatch during the run, which includes graph capture.

### MI250 production layout

After a successful MI210 check, use the environment from [the shared profile](2026-12-19-probabilistic-dspark-serving.md#four-readers-at-256k) with the bundle directory indicated by `report.json`. Set both `CDNA2_PLUGIN_SITE` and `PYTHONPATH` to the absolute path of `mini-final/q8local` if `reader.selected` is `q8local`, or `mini-final/site` for `original`. The report records the selected hash in `active_site`. In separate terminals, launch one process per die with separate loopback ports. The example assumes the two dies are ROCm devices 0 and 1. Check the device mapping on the host. Leave 16 positions free beyond input and requested output within 262,928 positions.

```bash
ROCR_VISIBLE_DEVICES=0 vllm serve "$INKLING2_MINI_CHECKPOINT" --config configs/mini-chats-256k.yaml --port 18080 --served-model-name mini-campaign
ROCR_VISIBLE_DEVICES=1 vllm serve "$INKLING2_MINI_CHECKPOINT" --config configs/mini-chats-256k.yaml --port 18081 --served-model-name mini-campaign
```

Assign users 1 and 2 to port 18080 and users 3 and 4 to port 18081. Keep that mapping for later turns because each server owns its cache. For four simultaneous users, use the burst **per-user** rate as the estimate for each person. Only the combined throughput can approach twice the measured burst aggregate. The MI210 run cannot measure shared power, host contention or routing across the MI250.

### Rebuild the bundle offline

The archive contains the plugin, launcher, pinned image reference, synthetic token IDs and client. It excludes weights. Use the cached build tools, draft CPU dependencies, pinned vLLM checkout and target snapshot in the repository's staging directory. These commands run entirely on CPU.

```bash
builds=staging/mini-final
python -m cdna2.stage --offline --profile mini-parity --output "$builds/control"
python -m scripts.mini_dspark_stage "$builds" --create --bf16-only
python -m scripts.mini100_sites "$builds" --create
HF_HUB_OFFLINE=1 python -m scripts.mini_final_pack "$builds" "$INKLING2_MINI_CHECKPOINT" runs/mini-final-release --fuse-w13 --gate-q8local
python -m scripts.mini_chat_plan --cases runs/mini-final-release/mini-final/cases.json
```

Omit `--gate-q8local` to package only fused W13 with the original reader. Omit both flags for the unfused BF16 baseline. The planner replays the pinned scheduler with simulated requests and unconstrained KV allocation. A separate hybrid lookup with simulated resident pages recovered 262,144 tokens on all three follow-ups. Only the device run can detect eviction under real memory pressure.

## Serve with the vLLM CLI

Use the [pinned Mini download](2026-12-19-mi210-results.md) on a single MI210. If the original download excluded the draft, add it once to the same directory. Use regular files and keep the snapshot read-only while serving.

```bash
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --local-dir "$INKLING2_MINI_CHECKPOINT"
```

From the checkout, build once into a fresh directory. Skip this step if you already staged this revision with the [installation guide](2026-12-19-mi210-results.md). A controller-only editable install lacks the AMD model package.

```bash
python -m cdna2.stage --profile mini-parity --output staging/mini-serve
export CDNA2_PLUGIN_SITE="$PWD/staging/mini-serve/site"
```

In a Linux environment with stock vLLM 0.35.0 and ROCm 10.1 installed, enable the plugin and start the server. Keep benchmark environment variables such as `CDNA2_EVIDENCE_DIR` and `CDNA2_MINI_KV_DSPARK` unset.

```bash
export PYTHONPATH="$CDNA2_PLUGIN_SITE" CDNA2_INKLING=1 VLLM_PLUGINS=cdna2
export ROCR_VISIBLE_DEVICES=0 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1
export VLLM_USE_RUST_FRONTEND=0 VLLM_SERVER_DEV_MODE=0
vllm serve "$INKLING2_MINI_CHECKPOINT" --config configs/mini-4k.yaml \
  --speculative-config '{"method":"dspark","draft_sample_method":"probabilistic"}'
```

For the [pinned Docker image](../../src/vllm_cdna2/data/runtime.lock.json), the equivalent command from the host is

```bash
source scripts/runtime.sh
docker run --rm --init --pull never --shm-size 8g --device /dev/kfd --device /dev/dri \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$INKLING2_MINI_CHECKPOINT,dst=/model,readonly" \
  --mount "type=bind,src=$CDNA2_PLUGIN_SITE,dst=/opt/cdna2,readonly" \
  --mount "type=bind,src=$PWD/configs/mini-4k.yaml,dst=/mini-4k.yaml,readonly" \
  -e PYTHONPATH=/opt/cdna2 -e CDNA2_INKLING=1 -e VLLM_PLUGINS=cdna2 \
  -e ROCR_VISIBLE_DEVICES=0 -e VLLM_ROCM_USE_AITER=0 -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_SERVER_DEV_MODE=0 \
  --entrypoint vllm "$(lock_value stock_image)" serve /model --config /mini-4k.yaml \
  --host 0.0.0.0 --speculative-config '{"method":"dspark","draft_sample_method":"probabilistic"}'
```

The [profile](../../configs/mini-4k.yaml) sets a 4,096-token context, four slots, 512-token chunks, BF16 caches and decode graphs. Prefix caching is off. The Mini config supplies seven proposals. The plugin clears the target-only quantiser that stock DSpark copies to the bundled draft, selects Triton draft attention and checks the model hashes, worker bindings and BF16 probability buffer. To use a verified standalone Mini draft directory, include its absolute path as `"model"` in the JSON. Use paths visible to the server process.

For the packed NVFP4 verifier, stage the BF16 site as shown [below](2026-12-19-probabilistic-dspark-serving.md#prepare-and-preview-offline) and point `CDNA2_PLUGIN_SITE` and the server's `PYTHONPATH` at that site. The direct server needs no launch markers, per-step traces or writable results directory. The INT8 wheel remains benchmark-only.

### Request settings and rollback

The probabilistic profile validates the sampled target at request admission. Omit sampling overrides or use temperature 1, top-p 1, top-k 0 or −1, min-p 0, neutral penalties and min-tokens 0. Seeds, streaming, output caps and natural stops remain available. Requests with incompatible settings, forced thinking budgets, grammar constraints, logit bias, token filters or watermarking fail before scheduling. Keep the Python frontend enabled.

To change only the draft sampler, restart with `"draft_sample_method":"greedy"` and keep the same target defaults. For ordinary decoding use the standard mini-parity site and omit `--speculative-config`. The packed site requires DSpark.

## Four readers at 256K

The [shared document profile](../../configs/mini-shared-256k.yaml) is retained for reproducing the older workload. It selects probabilistic drafting and temperature 1.0. The [measured result](2026-12-19-mi210-results.md#inkling-2-mini) used greedy proposals on a sampled target. The comparison protocol below is separate from the single two-chat run.

Use one MI210, the pinned Linux runtime and the complete Mini snapshot including `mtp.safetensors` from [the CLI setup](2026-12-19-probabilistic-dspark-serving.md#serve-with-the-vllm-cli). Build the packed BF16 site into a fresh directory. Keep the checkout outside the server import path and benchmark overrides unset.

```bash
builds=staging/mini-shared-256k
python -m cdna2.stage --offline --profile mini-parity --output "$builds/control"
python -m scripts.mini_dspark_stage "$builds" --create --bf16-only
export PYTHONPATH="$PWD/$builds/bf16/site" CDNA2_INKLING=1 VLLM_PLUGINS=cdna2
export ROCR_VISIBLE_DEVICES=0 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1
export VLLM_USE_RUST_FRONTEND=0 VLLM_SERVER_DEV_MODE=0
vllm serve "$INKLING2_MINI_CHECKPOINT" --config configs/mini-shared-256k.yaml \
  --port 18080 --served-model-name mini-campaign
```

This profile reserves 16 positions beyond the 262,144-token history, 512-token producer suffix and 256-token response. It uses a 4,096-token scheduler budget and a 16,384-token cache retention interval. The [scheduler](../../src/vllm_cdna2/models/inkling2_mini/mini_shared.py) applies the tested retention rule to the local draft managers for that producer length. It keeps the earlier tail needed by readers with 32-token suffixes. Only admit those four readers after a serial fill. Use the separate two-chat profile for independent histories. Arbitrary branch points remain untested.

### Paired run

Use the [private study inputs](2026-12-18-mini-study.md) on an idle server. Confirm the startup log shows the requested draft sampler, seven proposals, BF16 KV and `packed verifier True`. For probabilistic drafting also require logits shape `[4, 7, 200058]`. Run the [smoke test](2026-12-19-probabilistic-dspark-serving.md#check-the-server) with `--port 18080` on a separate probabilistic start so both timed arms begin cold. From a second terminal, the first command below verifies the inputs offline. The second sends the live workload.

```bash
inputs=runs/mini-study-1217/inputs.private.json
python -m scripts.mini_shared_check "$inputs"
python -m scripts.mini_shared_check "$inputs" --live "$INKLING2_MINI_CHECKPOINT/tokenizer.json"
```

Repeat on a fresh server with the same command and append this full override to the **server** command for the greedy control.

```bash
--speculative-config '{"method":"dspark","draft_sample_method":"greedy","num_speculative_tokens":7,"rejection_sample_method":"standard","kv_cache_dtype":"bfloat16"}'
```

Save each report with its startup log. The client samples HBM once a second during requests. Check the GPU bus and sample count in `hbm_devices`. An empty list means memory telemetry was unavailable. This excludes server startup and can miss brief peaks.

Keep the same warmups for both arms. The client checks early, middle and late retrieval with natural stops at temperature 1 and repeats the first lookup. It then warms a separate 512-token branch and repeats the original two seeds, each with one solo and four overlapping 256-output requests. Require 262,144 cached tokens on every changed branch and zero preemptions. Compare median per-user decode, first-token time, slowest reader, total throughput and tokens per verification step. Repeat in reverse order before claiming a gain. Verify graph replay, sampler identity and sustained answer quality separately.

## Check the server

Look for `Mini DSpark loaded with probabilistic drafting` and logits shape `[4, 7, 200058]`. On a fresh, idle server at localhost port 8000, use the following from a second terminal in the checkout.

```bash
python -m scripts.mini_serve_smoke
```

This checks rejection of a temperature-zero request, a known chat answer and natural stop, a stream disconnect, four overlapping completions with different caps, prompt and output token accounting, verification and acceptance at all seven positions, rejection, preemptions and health. Use `--rounds 20` to repeat the fixed requests. Other traffic invalidates the counter differences. The probe sends real requests and prints aggregate counters only.

On the first live proposal, the worker logs the result of the BF16 cache checks and which execution path it used. This line can describe prefill. Confirm sustained graph replay separately before routing traffic.

Run the additional checks in the pinned image with the [test prerequisites](2026-12-19-mi210-results.md) and the standard mini-parity site. The second command requires a GPU.

```bash
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu tests/tiers/runtime_cpu/test_mini_serve.py
bash scripts/rocm-python.sh -m pytest --tier gpu tests/tiers/gpu/test_mini_sampling.py
```

The device test compares the first emitted token and first-step rejection frequency with the exact distributions for equal, disjoint, overlapping and near-equal logits. It uses 65,536 seeds per case, 0.012 absolute tolerance and a tighter 0.001 tolerance on the near-equal rejection rate. It also checks residual support and the all-accepted bonus. These checks complement the [remaining release criteria](2026-12-19-probabilistic-dspark-serving.md#before-production-traffic).

## What the comparison showed

The 18 December screen used the same sampled target in both arms. Only the draft sampler changed. Each arm ran eight requests per load.

| Metric | Greedy draft | Probabilistic draft |
|---|---:|---:|
| One client, median decode (tokens/s) | 65.84 | 70.87 |
| Four clients, aggregate throughput (tokens/s) | 77.79 | 82.17 |
| Four clients, median first token (s) | 1.819 | 1.939 |
| Natural stops at each load | 5/8 | 4/8 |

The 6.6% first-token increase exceeded the 5% limit. One fewer natural stop per load also failed the selection rule. The sample is too small to infer a quality difference. The 48-request greedy finalist used different prompts and seeds. Keep it out of paired comparisons.

## Prepare and preview offline

For the separate instrumented experiment, use the complete snapshot above and a fresh build directory. With build dependencies cached, run from the checkout root.

```bash
builds=staging/mini-snapshot
out=runs/mini-snapshot-prob
python -m cdna2.stage --offline --profile mini-parity --output "$builds/control"
python -m scripts.mini_dspark_stage "$builds" --create --bf16-only
python -m scripts.mini_dspark_serve "$builds" "$INKLING2_MINI_CHECKPOINT" "$out" \
  --sampler probabilistic
```

The preview verifies the target hashes, draft lock and header, wheel, site and pinned runtime. It prints the Docker command without starting a container. The image must already be local. The checkout stays outside the server import path.

## Device experiment

For a separately authorised run, append `--run` to the preview command. It starts a foreground container on ROCr device 0, with networking disabled, no published ports and vLLM development mode off. Keep the fresh evidence directory private and separate from the weights and builds. The observers write per-step records, so monitor space and use bounded tests.

The profile uses TP1, packed NVFP4 W13 and W2, BF16 target and draft KV, an unquantised BF16 draft, seven proposals, standard rejection, a 4,096-token window, four sequence slots, graph decode and no prefix caching. Use a sampled target for both drafts. The launcher sets defaults. Clients can still override sampling parameters, so keep the endpoint isolated.

Once ready, try a fixed-length probe and a natural-stop probe in another terminal. These exercise the API. Inspect the streams, usage and finish reasons separately.

```bash
docker exec -i mini-dspark-4k python3 - <<'PY'
import json
import urllib.request

for fixed in (True, False):
    body = dict(model="mini-campaign", messages=[dict(role="user", content="What is 12 times 7?")],
                temperature=1.0, top_p=1.0, top_k=-1, max_tokens=128 if fixed else 256,
                ignore_eos=fixed, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as stream:
        for line in stream:
            print(line.decode().rstrip())
PY
```

Append `--check` to the original preview command after the probes. It checks the plan, worker identity, effective loader paths and filename restrictions, draft hash, cache bindings, sampler, packed dispatch and single-client draft graph execution. It cannot establish which files the underlying loader opened, target graph replay, request correctness or distributional equivalence. Missing evidence fails the check. A passing check alone does not qualify traffic.

Stop with `docker stop mini-dspark-4k`. To roll back the draft sampler, repeat with a **fresh** output directory and `--sampler greedy` using the same weights and build. To disable speculation entirely, return to the ordinary Mini profile.

## Before production traffic

1. Verify the actual files opened on the pinned runtime. Require only `model-00001-of-00001.safetensors` for the target and `mtp.safetensors` for the draft. Reject quantiser inheritance, sampler mismatch and silent fallback. Enforce the tested request settings at admission.
2. Check fixed and natural streams, known answers, usage, positive acceptance and all seven proposal counters. Exercise rejection, recovery, cancellation and slot reuse under overlapping requests. Fail on stale state, unexpected eager execution, preemption or restarts. Confirm live target and draft graph replay beyond capture.
3. Test device sampling with controlled logits over independent seeds. Compare observed tokens to the known target distribution with predeclared sample sizes and error bounds. Cover close BF16 ratios around one, zero support, forced rejection, residual recovery and all-accepted blocks. Compare against ordinary sampled Mini at fixed prefixes. Exact greedy token equality is inapplicable.
4. Verify sustained load and independent model accuracy. Bound logging, track build identity, sampler, target settings, acceptance by position, emitted tokens per step, first-token latency, throughput and memory. Rehearse rollback and reject unhealthy workers before routing requests.

## Before changing defaults

Run the paired 4K repeat with balanced launch order and multiple fresh seeds at one and four clients. Match prompts, caps, warmups and sampling. Report fixed-output speed separately from natural stops, answer correctness, length, first-token and total latency. Retain the 5% first-token limit and completion rule. Check [256K separately](2026-12-19-probabilistic-dspark-serving.md#four-readers-at-256k). Mixed KV and MI250 multi-die operation remain separate in [TASKS.md](../../ROADMAP.md).
