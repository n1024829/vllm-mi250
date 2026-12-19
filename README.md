# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The plugin handles NVFP4 and MXFP8 experts without rebuilding vLLM. All measurements here used one 64 GiB MI210.

[Mini results](#inkling-2-mini) · [Nano progress](#mistral-5-nano) · [Installation](#installation) · [DSpark setup](#optional-dspark-setup) · [Other models](#other-models) · [Tests](TESTING.md)

<a name="mi210-results"></a>
<a name="application-prompts"></a>

## Inkling 2 Mini

### Production recommendation · four users at 256K

**For four people querying the same document, pilot one MI210 with prefix caching.** Preload the shared 262,144-token prefix and verify cache hits before admitting traffic. The cold first token took **464 seconds**. Peak GPU memory was **61.75 GiB**.

Use TP1, four slots, packed NVFP4 W13 and W2, graph decode, BF16 target and draft KV, and bundled DSpark with seven greedy proposals and standard rejection. The target sampled at temperature 1. The tested [long-context setup](scripts/mini_headroom.py) used a 262,928-token window, a 4,096-token scheduler budget and a 16,384-token cache retention interval. Keep the draft history at the shared branch point.

| Warm 256K prefix | Median first token | Decode per user | Total throughput |
|---|---:|---:|---:|
| One user | 0.62 s | 40.43 tokens/s | 36.94 tokens/s |
| Four users | 1.62 s | 16.22 tokens/s | 57.79 tokens/s |

The ten measured turns added 32 input tokens each and stopped at 256 output tokens. Total throughput includes first-token delay. Use fewer active readers if individual response speed matters more than total throughput.

**For four independent 256K histories**, queue requests or provision separate capacity until load testing establishes how many fit. For short, independent chats, use the 4K packed baseline below. Ordinary decoding remains the serving default.

### What still needs testing

- Validate independent 256K histories, sustained multi-turn traffic, longer replies, more than four active users and [answer quality](REVIEW-RUNBOOK.md#independent-reference). W13 fusion and adaptive verification were tested only at 4K.
- **Profile on MI250 before deploying there.** Measure cold prefill, warm first-token latency, decode speed and memory on one GPU die, then check scaling across both dies.

### 4K optimisation results · 19 December 2026

The 4K baseline kept packed W13 and W2, BF16 KV, graph decode and seven greedy DSpark proposals, with greedy target decoding and prefix caching off. **Fusing the activation into W13** removed a separate GPU pass and reached **83.60–83.85 tokens/s** for one user.

![Single-user decode on MI210 rose from 36 to 63 tokens/s with DSpark. Packing both projections reached 77.93 and fusing activation reached 83.60–83.85.](docs/mini-mi210.svg)

Each bar uses its own control on the [12 application prompts](configs/dspark-workloads.json). Decode speed excludes the first token. DSpark cut median request time from 2.19 to 1.47 seconds. [Packing both projections](MI210-RESULTS-1216.md#application-results) improved decode by 23% over DSpark alone.

| Fused versus packed, two launch orders | Control first | Fused first |
|---|---:|---:|
| One user, median decode (tokens/s) | 78.53 → **83.85** | 78.59 → **83.60** |
| Two users, total throughput | +4.10% | +2.66% |
| Four users, total throughput | +4.67% | +2.39% |

Controlling request order at two and four users made all 168 verification histories match in each comparison. Four users reached **117–118 tokens/s combined**, including first-token time. Fusion increased single-user first-token latency by 5.6–6.9%. It still needs validation under normal scheduling. The [100 tokens/s single-user goal](MINI-100.md) remains open.

### What we kept and ruled out

- **Keep seven proposals.** All 1,008 requests matched across six starts. Verifying four proposals slowed single-user decode. Switching between seven and four raised four-user application throughput 7.3% in one order and lowered it 15.0% in reverse. Request latency rose in both.
- **Keep the original attention and prefill paths.** The [transposed readers](MINI-READERS.md) changed numerical results. [Prefill tuning](MINI-CHUNKS.md) helped longer prompts but regressed at 256 and 768 tokens.

<a name="mini-with-sampling-at-4k"></a>
<a name="fixed-length-benchmark"></a>

The separate [4K sampling study](MINI-STUDY.md) reached 96 tokens/s across four users at temperature 1. Probabilistic drafting later passed a short graph replay check. Full validation is pending.

<a name="mi210-follow-up"></a>

## Mistral 5 Nano

**GPU parity is still open.** All 58,504 target tensors fit on one MI210. The target and draft sparse caches selected the expected 2,048 positions in order. Checking the cache in chunks fixed the memory failure.

The [pinned CPU replay](nano/README.md#replaying-the-original-cpu-arithmetic) passed 40/40 decisions. The best GPU run passed **39/40** with widened projections, missing JSON token 8. A later kernel matched all 768 standalone projection checks but passed only 34/40 full-model checks. Recurrent state still differed at layer zero. Native token prediction and serving remain disabled pending two clean passes and a rollback check.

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

The command below uses the **4K probabilistic profile**. The 256K benchmark used a separate long-context build with greedy drafting. For the 4K profile, [add the bundled `mtp.safetensors` and enable the freshly staged plugin](PROBABILISTIC-DSPARK-SERVING.md#serve-with-the-vllm-cli). In the pinned Linux vLLM environment, run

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
