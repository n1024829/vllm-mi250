# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and test [Mistral 5 Nano](#mistral-5-nano) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The plugin handles NVFP4 and MXFP8 experts without rebuilding vLLM. All measurements here used one 64 GiB MI210. [Check the 19 December benchmark results offline](docs/benchmarks/mi210-2026-12-19/README.md).

[Mini results](#inkling-2-mini) · [Nano results](#mistral-5-nano) · [Installation](#installation) · [DSpark setup](#optional-dspark-setup) · [Other models](#other-models) · [Tests](TESTING.md)

<a name="mi210-results"></a>
<a name="application-prompts"></a>

## Inkling 2 Mini

### Two independent 256K chats on one MI210 · 19 December 2026

**Both users kept their own 262,144-token history on one GPU.** Each cold request retrieved the correct code from its own history with zero cached tokens. The requests took 472.67 and 465.95 seconds. The server reported capacity for 553,800 tokens. Sampled GPU memory peaked at **62.02 GiB** with no preemptions.

| Warm coding turn | First token | Decode per user | Total throughput |
|---|---:|---:|---:|
| One user | 1.53 s | **73.36 tokens/s** | 60.28 tokens/s |
| Two users, A / B | 0.83 / 3.86 s | **25.98 / 33.39 tokens/s** | **49.95 tokens/s** |

All three turns reused 262,144 cached tokens and reached the 512-token output cap. The two users generated together for 15.30 seconds. The slower request finished in 20.50 seconds. Decode excludes the first token. Total throughput includes first-token delay and counts both replies over the same wall-clock interval.

**What ran.** One [TP1 replica](configs/mini-chats-256k.yaml) used probabilistic DSpark drafting, seven proposals, standard rejection, target temperature 1.0, packed NVFP4 W13 and W2, fused W13 activation, BF16 target and draft KV and decode graphs. A lone request could prefill 4,096 tokens per step. With two active requests, the scheduler capped each at 64.

**Attention reader.** `q8local` matched all six cases bit for bit and won 12/12 timing trials at each load. Median attention time fell from 2.97 to 2.28 ms for one user and from 6.46 to 5.08 ms for two.

### Four independent chats on one MI250

**Proposed deployment.** Run one two-slot replica per [MI250 compute die](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi250.html). Keep each conversation on its original replica. The estimated KV budget including in-flight work is 34.98 GiB per die at 256K. The MI210 test covered one replica. Throughput across both MI250 dies and production request routing remain unmeasured.

### Four users sharing a 256K document

**Measured baseline with greedy drafting and the same target temperature** · The cold first token took 464 seconds. All ten warm turns reused 262,144 tokens, added 32 input tokens and reached the 256-token output cap. Total throughput includes first-token delay.

| Warm 256K prefix | Median first token | Decode per user | Total throughput |
|---|---:|---:|---:|
| One user | 0.62 s | 40.43 tokens/s | 36.94 tokens/s |
| Four users | 1.62 s | 16.22 tokens/s | 57.79 tokens/s |

**Why four readers slow down.** Peak GPU memory was 61.75 of 64 GiB with no preemptions. The cache saved the initial prompt processing, but each reader still attends to the history during generation. In a separate [matched reader study](MINI-READERS.md), full-context attention grew from 21.1 to 79.4 ms of summed GPU kernel time per profiled step. That accounts for about 64% of the extra kernel time. In the baseline above, tokens emitted per verification step held nearly steady at 2.73 and 2.69.

The shared document test used a [draft history fix](scripts/mini_headroom.py) specific to that branch point. The independent chats above used different drafting, attention and output limits. The two studies cannot isolate the effect of sharing a prefix. [Mixed INT8 KV](MINI-KV.md) changed earlier known answers and has no 256K timing.

### What still needs testing

- Test sustained multi-turn traffic, longer replies, more than four active users and [answer quality](REVIEW-RUNBOOK.md#independent-reference). Adaptive verification was tested only at 4K.
- **Profile on MI250 before deploying there.** Measure cold prefill, warm first-token latency, decode speed and memory on one die, then check scaling across both dies.

### 4K optimisation results · 19 December 2026

The 4K baseline kept packed W13 and W2, BF16 KV, graph decode and seven greedy DSpark proposals, with greedy target decoding and prefix caching off. **Fusing the activation into W13** removed a separate GPU pass and reached **83.60–83.85 tokens/s** for one user.

With target temperature 1, earlier unfused runs measured 65.93 tokens/s with greedy drafting and 71.33 tokens/s with probabilistic drafting for one user at short context. The runs used different workloads. The 65.93 result shares the sampling settings of the 40.43 tokens/s shared-document baseline above.

![Single-user decode on MI210 rose from 36 to 63 tokens/s with DSpark. Packing both projections reached 77.93 and fusing activation reached 83.60–83.85.](docs/mini-mi210.svg)

Each bar uses its own control on the [12 application prompts](configs/dspark-workloads.json). Decode speed excludes the first token. DSpark cut median request time from 2.19 to 1.47 seconds. [Packing both projections](MI210-RESULTS-1216.md#application-results) improved decode by 23% over DSpark alone.

| Fused versus packed, two launch orders | Control first | Fused first |
|---|---:|---:|
| One user, median decode (tokens/s) | 78.53 → **83.85** | 78.59 → **83.60** |
| Two users, total throughput | +4.10% | +2.66% |
| Four users, total throughput | +4.67% | +2.39% |

Controlling request order at two and four users made all 168 verification histories match in each comparison. Four users reached **117–118 tokens/s combined**, including first-token time. Fusion increased single-user first-token latency by 5.6–6.9%. It still needs validation under normal scheduling.

### What we kept and ruled out

- **Keep seven proposals.** All 1,008 requests matched across six starts. Verifying four proposals slowed single-user decode. Switching between seven and four raised four-user application throughput 7.3% in one order and lowered it 15.0% in reverse. Request latency rose in both.
- **Keep the original prefill path and attention fallback.** The [transposed readers](MINI-READERS.md) changed numerical results. The gated `q8local` candidate preserves the original multiplication order. [Prefill tuning](MINI-CHUNKS.md) helped longer prompts but regressed at 256 and 768 tokens.

<a name="mini-with-sampling-at-4k"></a>
<a name="fixed-length-benchmark"></a>

At temperature 1, the [paired 4K screen](PROBABILISTIC-DSPARK-SERVING.md#what-the-comparison-showed) improved four-user total throughput from 77.79 to 82.17 tokens/s with probabilistic drafting. Median first-token latency rose 6.6% and one fewer answer finished naturally. A later probabilistic run passed the shrinking graph replay check and reached 53.96 tokens/s per user at 4K. It had no paired control.

<a name="mi210-follow-up"></a>

## Mistral 5 Nano

### Target accuracy on one MI210 · 19 December 2026

**Nano matched all 40 greedy token IDs and all five stops twice.** Each pass started with 72 cleared and verified cache tensors. Scores repeated exactly. The largest absolute log probability gap against the [original CPU reference](nano/README.md#replaying-the-original-cpu-arithmetic) was **0.093875 nats** on code token 6, within the unchanged 0.10 limit. JSON token 8 now matched the reference at 1338, resolving the earlier 39/40 result.

**What changed.** The [experimental path](nano/ORDERED-MI210.md) follows the CPU reduction order for normalisation and projections, divides the recurrent readout by the rounded square root and combines four partial sums for each expert projection. The GPU router reproduced the CPU sigmoid, expert choices and weights across 1,048,576 test scores. The CPU prepares fixed tables once. All 58,504 target tensors fit on the MI210.

### Single-user decode with GPU graphs

| Prompt | Eager decode | Graph decode | Speedup | First token with graphs |
|---|---:|---:|---:|---:|
| English | 3.24 tokens/s | **15.32 tokens/s** | 4.72× | 1.38 s |
| Code | 3.24 tokens/s | **15.37 tokens/s** | 4.74× | 1.57 s |

Graph replay matched eager execution bit for bit at the vocabulary head on all five prompts. Token IDs, stops, scores and the top two choices also matched. The table shows medians from three 64-token runs per prompt and mode, with log probabilities off and no speculative decoding. Decode excludes the first token.

**How far the checks go.** The independent reference covers eight decisions per prompt. The 64-token outputs matched across modes and repeats, but the longer timings remain diagnostic. An earlier graph path reached 24.08–24.24 tokens/s but failed the reference check.

All 65 layer-zero readouts matched the pinned CPU replay. Ten recurrent memory states still differed by up to 1.86 × 10⁻⁹. Longer independent checks and a real rollback test remain open. Native multi-token prediction and Nano serving remain disabled.

<a name="quick-start"></a>

## Installation

### Install the controller

Use Git and Python 3.10 or newer with `venv` and pip. The CPU tests run without Docker, a GPU or model weights. Keep the virtual environment active for the remaining steps.

```bash
git clone https://github.com/n1024829/vllm-mi250.git
cd vllm-mi250
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m cdna2 doctor
python -m pytest --tier cpu -q
```

On Windows, use `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell for the CPU steps.

The optional Mini, Small, Ergo and Mistral 5 draft tests use CPU PyTorch. Install the [draft dependencies](pyproject.toml) in the active environment.

```bash
python -m pip install -e ".[test,draft]"
python -m pytest --tier draft_cpu -q
```

For the [full Mistral 5 tokenizer and draft checks](MISTRAL-5.md#reproduce), run `python -m pip install -e ".[mistral5]"` and prepare the pinned model files.

### Build the plugin and check the runtime

For the GPU steps, use Linux with Docker, a working ROCm driver and access to `/dev/kfd` and `/dev/dri`. Allow [70–100 GB of free space](READINESS.md#stage-the-linux-runtime-before-a-paid-run) for the image, weights, caches and results.

The [AMD plugin source](plugin/cdna2_inkling) ships with the project. The staging script builds the benchmark’s `mini-parity` plugin, pulls the [pinned Docker image](cdna2/data/runtime.lock.json) and checks the installed vLLM version. The smoke test verifies plugin registration on GPU 0 without loading weights.

```bash
bash scripts/stage-stock.sh --profile mini-parity --output staging/mini-parity
export CDNA2_PLUGIN_SITE="$PWD/staging/mini-parity/site"
export ROCR_VISIBLE_DEVICES=0
bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
```

Keep `site/`, `build.json` and the wheel together. Use a fresh output directory for each profile.

- To build offline with the image and Python build tools already cached, replace the staging command with `python -m cdna2.stage --offline --profile mini-parity --output staging/mini-parity`.
- For the untuned baseline, use `--profile stock --output staging/stock` and point `CDNA2_PLUGIN_SITE` at `$PWD/staging/stock/site`.

The [test wrapper](scripts/rocm-python.sh) runs offline and saves results under `runs/hardware/`. Run the [test tiers](TESTING.md#run-the-pytest-tiers) in order. These three checks work before you download Mini.

<details>
<summary>If the image lacks pytest or jsonschema, prepare the test wheels first</summary>

Use the pinned image to download wheels for its Python version and Linux architecture. Keep `CDNA2_TEST_WHEELS` set for the test commands.

```bash
source scripts/runtime.sh
export CDNA2_TEST_WHEELS="$PWD/staging/test-wheels"
mkdir -p "$CDNA2_TEST_WHEELS"
docker run --rm --pull never --entrypoint python3 \
  --mount "type=bind,src=$CDNA2_TEST_WHEELS,dst=/wheels" \
  "$(lock_value stock_image)" -m pip download --only-binary=:all: \
  --dest /wheels "pytest>=8,<10" "jsonschema>=4.18,<5"
```

</details>

```bash
bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu
bash scripts/rocm-python.sh -m pytest --tier gpu
bash scripts/rocm-python.sh -m pytest --tier architecture
```

### Verify Mini and run the model tests

Skip the download if you already have the [pinned Mini snapshot](cdna2/data/models.lock.json). Set `INKLING2_MINI_CHECKPOINT` to its absolute path. Otherwise, download the target weights and tokenizer (about 19.6 GB) with the Hugging Face CLI.

```bash
python -m pip install huggingface_hub
export INKLING2_MINI_CHECKPOINT="$PWD/staging/Inkling-2-Mini"
hf download thinkingmachines/Inkling-2-Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --exclude "mtp.safetensors" --local-dir "$INKLING2_MINI_CHECKPOINT"
```

Run the integrity check and confirm that `mini_missing_or_invalid` is empty before continuing.

```bash
python -m cdna2 doctor --checkpoint "$INKLING2_MINI_CHECKPOINT" --verify-sha
```

Run the graph model tests with the optional 64-token response reserve.

```bash
bash scripts/rocm-python.sh --mini-response-policy reserve64 -m pytest \
  --tier model --tp 1 --mini-mode decode-graph
```

Use `--mini-mode eager` for the other model suite. Omit `--mini-response-policy reserve64` to test the default response policy. To inspect the separate [chat profile](TESTING.md#optional-mini-chat-profile) offline, run `python -m cdna2.mini_chat plan`.

### Optional DSpark setup

For the [256K two-chat test](#two-independent-256k-chats-on-one-mi210--19-december-2026), follow the [replica setup and reader check](PROBABILISTIC-DSPARK-SERVING.md#one-final-mi210-check-for-one-replica). For **4K**, [add the bundled `mtp.safetensors` and enable the freshly staged plugin](PROBABILISTIC-DSPARK-SERVING.md#serve-with-the-vllm-cli). In the pinned Linux vLLM environment, run

```bash
vllm serve "$INKLING2_MINI_CHECKPOINT" --config configs/mini-4k.yaml \
  --speculative-config '{"method":"dspark","draft_sample_method":"probabilistic"}'
```

This profile uses seven proposals, standard rejection, BF16 KV and four slots. It accepts temperature 1 with unrestricted sampling. The [live checks](PROBABILISTIC-DSPARK-SERVING.md#check-the-server) still need to pass on ROCm before production use.

For the original benchmarks, stage the 54-tensor draft in a new directory outside the Mini snapshot. This downloads and verifies about 636 MB. Ordinary decoding needs only the target weights.

```bash
export INKLING2_DSPARK_CHECKPOINT="$PWD/staging/mini-mtp"
python -m cdna2.dspark --checkpoint "$INKLING2_MINI_CHECKPOINT" \
  --output "$INKLING2_DSPARK_CHECKPOINT" --cap-bytes 635801416
```

Preview the original single-client greedy benchmark from the checkout. This command prints the historical plan without starting a server or loading weights. The sampled study above has a separate scope.

```bash
python -m scripts.dspark_device --mode decode-graph --graph-only --concurrency 1 --repeats 3
```

For the original 24-job DSpark benchmark, follow the [paired build instructions](prompts/mi210-parity.md#prepare-offline) and [offline queue preparation](prompts/dspark-handoff.md#offline-queue-preparation). It covers 18 fixed checks, four application tests and two profiling runs. The `--graph-only` flag applies to the application tests. The fixed comparison still runs both eager and graph decode.

The [Intuit DSpark comparison](INTUIT-DSPARK.md) stages a second, separately verified checkpoint. The bundled draft remains the default for DSpark. [CPU replay results](DSPARK-POLICY.md) are available, and hardware results for Intuit are pending.

<a name="scope-and-evidence"></a>

## Other models

| Model | What passed | What remains |
|---|---|---|
| [Inkling 2 Small](SMALL-256K.md) | [NVFP4 and MXFP8 checkpoint samples](prompts/mi210-components.md) passed on MI210. [CPU DSpark replay](SMALL-DSPARK.md#numerical-investigation) matched 42/42 proposals with synthetic target inputs. | Test [TP8 expert fusion](SMALL-FUSION.md) on MI250. |
| [Amazon Ergo](ERGO-CPU.md) | Native MXFP4 samples and all 19 Tiny Ergo cases passed on MI210 with [corrected arithmetic](ERGO-EXACT.md). | Full-model validation remains open. Serving is disabled. |
| [Mistral 5 Flash](MISTRAL-5.md) | CPU checks only. | GPU validation remains open. Serving is disabled. |

## Runtime and patch policy

The [plugin](cdna2/plugin.py) uses public registration hooks and leaves stock vLLM unchanged. [Staging](cdna2/stage.py) verifies the [source hashes](cdna2/data/backend.lock.json) and tunes the plugin in a temporary build directory. The `mini-parity` profile selects its own [attention implementation](plugin/profiles/mini_parity/ops/attention.py). No profile downloads or applies patches. Keep publisher weights and quantisation scales unchanged and report activation and KV precision separately.

Use the [vLLM upgrade guide](VLLM-UPGRADES.md) to check a release or commit against Mini and Nano, then prepare a separate [runtime lock](cdna2/data/runtime.lock.json) for a tagged ROCm build. Keep the working image and plugin together until the new build passes its own `gfx90a` checks.

[Source provenance](PROVENANCE.md) · [Notices](licenses/NOTICE.txt) · [Review runbook](REVIEW-RUNBOOK.md) · [Open work](TASKS.md)

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

[Original experiment plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting)
