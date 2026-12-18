# Experimental Mini DSpark serving

Use this profile to test greedy or probabilistic drafting from one read-only Mini snapshot on one MI210. The new launch path still needs device validation. Ordinary serving continues to use ordinary decoding. Existing benchmarks retain their separate `/mtp` mount.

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

Use the [installation prerequisites](README.md#installation) and a fresh build directory. The ordinary Mini download excludes the draft. To complete that same local snapshot, run the following once with network access. Skip the download if both weight files are already present. Use regular files in a local directory, including the config and quantisation sidecar.

```bash
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --local-dir "$INKLING2_MINI_CHECKPOINT"
```

With build dependencies cached, run from the checkout root.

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
