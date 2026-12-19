# Mini DSpark serving

The stock vLLM CLI can select probabilistic drafting directly on the CDNA 2 plugin. The direct path has offline coverage. **Keep it off production traffic until the device and service checks pass.** Earlier MI210 measurements used a benchmark build and a separate draft mount.

## Serve with the vLLM CLI

Use the [pinned Mini download](README.md#verify-mini-and-run-the-model-tests) on a single MI210. If the original download excluded the draft, add it once to the same directory. Use regular files and keep the snapshot read-only while serving.

```bash
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --local-dir "$INKLING2_MINI_CHECKPOINT"
```

From the checkout, build once into a fresh directory. Skip this step if you already staged this revision with the [installation guide](README.md#build-the-plugin-and-check-the-runtime). A controller-only editable install lacks the AMD model package.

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

For the [pinned Docker image](cdna2/data/runtime.lock.json), the equivalent command from the host is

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

The [profile](configs/mini-4k.yaml) sets a 4,096-token context, four slots, 512-token chunks, BF16 caches and decode graphs. Prefix caching is off. The Mini config supplies seven proposals. The plugin clears the target-only quantiser that stock DSpark copies to the bundled draft, selects Triton draft attention and checks the model hashes, worker bindings and BF16 probability buffer. To use a verified standalone Mini draft directory, include its absolute path as `"model"` in the JSON. Use paths visible to the server process.

For the packed NVFP4 verifier, stage the BF16 site as shown [below](#prepare-and-preview-offline) and point `CDNA2_PLUGIN_SITE` and the server's `PYTHONPATH` at that site. The direct server needs no launch markers, per-step traces or writable results directory. The INT8 wheel remains benchmark-only.

### Request settings and rollback

The probabilistic profile validates the sampled target at request admission. Omit sampling overrides or use temperature 1, top-p 1, top-k 0 or −1, min-p 0, neutral penalties and min-tokens 0. Seeds, streaming, output caps and natural stops remain available. Requests with incompatible settings, forced thinking budgets, grammar constraints, logit bias, token filters or watermarking fail before scheduling. Keep the Python frontend enabled.

To change only the draft sampler, restart with `"draft_sample_method":"greedy"` and keep the same target defaults. For ordinary decoding use the standard mini-parity site and omit `--speculative-config`. The packed site requires DSpark.

## Check the server

Look for `Mini DSpark loaded with probabilistic drafting` and logits shape `[4, 7, 200058]`. On a fresh, idle server at localhost port 8000, use the following from a second terminal in the checkout.

```bash
python -m scripts.mini_serve_smoke
```

This checks rejection of a temperature-zero request, a known chat answer and natural stop, a stream disconnect, four overlapping completions with different caps, prompt and output token accounting, verification and acceptance at all seven positions, rejection, preemptions and health. Use `--rounds 20` to repeat the fixed requests. Other traffic invalidates the counter differences. The probe sends real requests and prints aggregate counters only.

On the first live proposal, the worker logs the result of the BF16 cache checks and which execution path it used. This line can describe prefill. Confirm sustained graph replay separately before routing traffic.

Run the additional checks in the pinned image with the [test prerequisites](README.md#build-the-plugin-and-check-the-runtime) and the standard mini-parity site. The second command requires a GPU.

```bash
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu tests/tiers/runtime_cpu/test_mini_serve.py
bash scripts/rocm-python.sh -m pytest --tier gpu tests/tiers/gpu/test_mini_sampling.py
```

The device test compares the first emitted token and first-step rejection frequency with the exact distributions for equal, disjoint, overlapping and near-equal logits. It uses 65,536 seeds per case, 0.012 absolute tolerance and a tighter 0.001 tolerance on the near-equal rejection rate. It also checks residual support and the all-accepted bonus. These checks complement the [remaining release criteria](#before-production-traffic).

## What the comparison showed

The [18 December screen](prompts/mini-1218-followup.md#3-explain-the-sampler-decision-and-design-a-repeat) used the same sampled target in both arms. Only the draft sampler changed. Each arm ran eight requests per load.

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

Run the [paired repeat](prompts/mini-1218-followup.md#3-explain-the-sampler-decision-and-design-a-repeat) with balanced launch order and multiple fresh seeds at one and four clients. Match prompts, caps, warmups and sampling. Report fixed-output speed separately from natural stops, answer correctness, length, first-token and total latency. Retain the 5% first-token limit and completion rule. Qualify 256K, mixed KV and MI250 multi-die operation separately in [TASKS.md](TASKS.md).
