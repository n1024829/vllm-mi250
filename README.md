# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The experimental plugin handles Mini’s NVFP4 and MXFP8 experts without rebuilding vLLM. Ordinary decoding is the default. The optional DSpark draft model proposes seven tokens at a time for Mini to verify.

**Tested on one 64 GiB MI210.** MI250 hardware validation and [independent accuracy checks](REVIEW-RUNBOOK.md#independent-reference) are still pending.

[MI210 results](#mi210-results) · [Installation](#installation) · [DSpark setup](#optional-dspark-setup) · [MI210 follow-up](#mi210-follow-up) · [Other models](#other-models) · [Test guide](TESTING.md)

## MI210 results

<a name="application-prompts"></a>

For **one user**, DSpark cut median request time by about a third across [12 prompts](configs/dspark-workloads.json) covering writing, coding, maths, reasoning and tool requests. The speedup came after the first token.

| Inkling 2 Mini (4K context) | First token | Decode speed | Total request time |
|---|---:|---:|---:|
| Ordinary decoding (default) | 265 ms | 36 tokens/s | 2.19 s |
| [Bundled DSpark](#optional-dspark-setup) | 270 ms | 63 tokens/s | 1.47 s |

The table shows medians from five repeats per server start with greedy decoding. Both modes produced identical tokens and stopped at the same point in every paired request.

<a name="mini-with-sampling-at-4k"></a>

In an earlier [4K sampling study](MINI-STUDY.md) with **four concurrent users**, Mini delivered **96 output tokens/s in total**. Median time to first token was 414 ms and median decode speed was 47 tokens/s per user. This study used DSpark, experimental packed experts and a sampling temperature of 1.0. Half the replies reached their output limit.

### MI210 results from 18–19 December 2026

**Mini passed the shared 256K checks with BF16 KV and greedy DSpark drafting.** The target sampled at temperature 1. The cold 262,144-token prefix took 464.33 seconds to first token. With that prefix cached, median time to first token was 0.62 seconds for one user and 1.62 seconds for four concurrent users. Peak memory was 61.75 GiB.

| Mini workload | One user, decode tokens/s | Four users, decode tokens/s per user | Four users, total output tokens/s |
|---|---:|---:|---:|
| 4K finalist, 48 requests | 65.93 | 46.62 | 91.94 |
| Shared 256K prefix, 10 requests | 40.43 | 16.22 | 57.79 |

Decode rates exclude the wait for the first token. Total throughput includes it. Half the short replies and all ten long replies reached their output caps.

- **Fresh prompts.** The [combined prefill changes](MINI-CHUNKS.md) cut median time to first token by 17.4% at 1,024 tokens and 18.6–19.0% at 4,096 across both launch orders. At 4,096, Mini processed 1,851–1,854 input tokens/s. Regressions at 256 and 768 tokens kept the changes experimental.
- **Shared context.** A separate [four-reader test](MINI-READERS.md) measured 17.16 decode tokens/s per reader, down from 41.18 with one reader. The KQ16 variant passed retrieval checks but changed the generated tokens, so we rejected the speed comparison.
- **Drafting and decode.** Probabilistic drafting missed the required single-user graph replay. In the separate [100 tokens/s study](MINI-100.md), all five profiles produced identical tokens, but the combined build took 71 verification steps instead of 72 with four users. Because the workloads differed, we stopped before selecting or timing finalists.

<a name="fixed-length-benchmark"></a>

See the [earlier MI210 results](https://github.com/n1024829/vllm-mi250/blob/80f1addfec6b01816c5ecf9a93511057aaaf5c9f/README.md#mi210-results) for previous prefill, shared 256K, fixed-length and accuracy checks.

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

For **probabilistic drafting**, [add the bundled `mtp.safetensors` and enable the freshly staged plugin](PROBABILISTIC-DSPARK-SERVING.md#serve-with-the-vllm-cli). In the pinned Linux vLLM environment, run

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

## MI210 follow-up

The MI210 is stopped. The [next run](prompts/mi210-recheck.md) requires fresh authorisation and starts with **Mistral 5 Nano**. All 58,504 target tensors loaded on one MI210 without CPU offload. The first GPU pass exceeded the 0.10 log-probability error limit on French token 3 and code token 6, then diverged from the reference on JSON token 4. A [CPU replay using the pinned runtime](nano/README.md#replaying-the-original-cpu-arithmetic) passed all 40 decisions with a maximum error of 0.05748. Two clean GPU passes and a cache rollback check are required before testing native token prediction at depth 1.

For **Mini**, compare readers on identical cached pages, repeat the probabilistic replay check and fix the four-request admission order before comparing decode profiles. The [open targets](TASKS.md) are **100 decode tokens/s for one user** and **3,000 fresh input tokens/s** with 5,000 as the stretch goal. Serving defaults are unchanged.

<a name="scope-and-evidence"></a>

## Other models

| Model | What passed | What remains |
|---|---|---|
| [Inkling 2 Small](SMALL-256K.md) | [NVFP4 and MXFP8 checkpoint samples](prompts/mi210-components.md) passed on MI210. [CPU DSpark replay](SMALL-DSPARK.md#numerical-investigation) matched 42/42 proposals with synthetic target inputs. | Test [TP8 expert fusion](SMALL-FUSION.md) on MI250. |
| [Amazon Ergo](ERGO-CPU.md) | Native MXFP4 samples and all 19 Tiny Ergo cases passed on MI210 with [corrected arithmetic](ERGO-EXACT.md). | Full-model validation remains open. Serving is disabled. |
| [Mistral 5 Nano and Flash](MISTRAL-5.md) | Nano passed all four MI210 component checks. Both target and draft sparse caches selected the expected 2,048 of 2,054 positions in order. | [Nano GPU parity](#mi210-follow-up) remains open. Draft acceptance is unmeasured on device. Flash remains CPU-only. Serving is disabled. |

## Runtime and patch policy

The [plugin](cdna2/plugin.py) uses public registration hooks and leaves stock vLLM unchanged. [Staging](cdna2/stage.py) verifies the [source hashes](cdna2/data/backend.lock.json) and tunes the plugin in a temporary build directory. The `mini-parity` profile selects its own [attention implementation](plugin/profiles/mini_parity/ops/attention.py). No profile downloads or applies patches. Keep publisher weights and quantisation scales unchanged and report activation and KV precision separately.

Use the [vLLM upgrade guide](VLLM-UPGRADES.md) to check a release or commit against Mini and Nano, then prepare a separate [runtime lock](cdna2/data/runtime.lock.json) for a tagged ROCm build. Keep the working image and plugin together until the new build passes its own `gfx90a` checks.

[Source provenance](PROVENANCE.md) · [Notices](licenses/NOTICE.txt) · [Review runbook](REVIEW-RUNBOOK.md) · [Open work](TASKS.md)

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

[Original experiment plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting)
