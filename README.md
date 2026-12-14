# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The experimental plugin handles Mini’s NVFP4 and MXFP8 experts without rebuilding vLLM. Ordinary decoding is the default. The optional DSpark draft model proposes seven tokens at a time for Mini to verify.

**Tested on one 64 GiB MI210.** MI250 hardware validation and [independent accuracy checks](REVIEW-RUNBOOK.md#independent-reference) are still pending.

[Installation](#installation) · [MI210 results](#mi210-results) · [DSpark setup](#optional-dspark-setup) · [Test guide](TESTING.md) · [Model support](#scope-and-evidence)

## MI210 results

On two fixed prompts, DSpark raised graph decode speed from **35.75 to 111.73 tokens/s**. Median time for the full request fell from **4.23 s to 1.82 s**. Time to first token increased by about 2 ms.

| Execution mode | Decoder | Decode (tokens/s) | Paired speedup | First token (ms) | Total (s) |
|---|---|---:|---:|---:|---:|
| Decode graph | Ordinary | 35.75 | 1.00× | 678.56 | 4.231 |
| Decode graph | DSpark | **111.73** | **3.13×** | 680.83 | 1.821 |
| Eager | Ordinary | 4.05 | 1.00× | 678.51 | 32.065 |
| Eager | DSpark | **22.05** | **5.45×** | 680.37 | 6.460 |

The [paired benchmark](scripts/paired_report.py) ran on one MI210 on 14 December 2026. It used the `mini-parity` plugin, a 4,096-token context, BF16 KV cache and no prefix caching. A single client sent one request at a time with 1,024 input tokens and 128 output tokens. Each row shows medians from ten timed requests across two server starts, excluding six warmups. Speedup is the median of the paired decode ratios within each mode.

DSpark matched every output token ID from ordinary decoding, including warmups. Mini accepted 1,065 of 1,505 proposed tokens (70.76%) in each mode. Acceptance depends on the prompt.

### Accuracy and long context

- **Response limits.** With the optional [64-token response reserve](cdna2/response_policy.py), Mini passed 14/14 model tests in each mode. The default policy passed 11/14 because [two prompts hit their output limits](prompts/mi210-diagnostics.md#mini-responses). The timing runs used no response reserve.
- **Tool use.** Mini made no tool calls across 54 held-out requests with tools disabled. When asked to call a disabled tool, it included the expected chemical symbol in only 3/18 replies. Asking for the symbol directly yielded 18/18 exact answers.
- **[256K context](prompts/mi210-diagnostics.md#long-context).** In a separate test, the `measured` build decoded at 27.88 tokens/s and `mini-parity` at 20.39 tokens/s. Both reused 262,144 cached tokens and retrieved all four codes, but their generated sequences differed.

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

Run the graph model tests with the same response policy as the 14/14 result.

```bash
bash scripts/rocm-python.sh --mini-response-policy reserve64 -m pytest \
  --tier model --tp 1 --mini-mode decode-graph
```

Use `--mini-mode eager` for the other model suite. Omit `--mini-response-policy reserve64` to test the default response policy. To inspect the separate [chat profile](TESTING.md#optional-mini-chat-profile) offline, run `python -m cdna2.mini_chat plan`.

### Optional DSpark setup

Stage the 54-tensor draft in a new directory outside the Mini snapshot. This downloads and verifies about 636 MB. Ordinary decoding needs only the target weights.

```bash
export INKLING2_DSPARK_CHECKPOINT="$PWD/staging/mini-mtp"
python -m cdna2.dspark --checkpoint "$INKLING2_MINI_CHECKPOINT" \
  --output "$INKLING2_DSPARK_CHECKPOINT" --cap-bytes 635801416
```

To inspect the benchmark, follow the [paired build instructions](prompts/mi210-parity.md#prepare-offline). From the verified Linux archive extraction, run `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 scripts/mi210/reasoning.py plan proof-v2`. This prints the [18-job plan](scripts/mi210/reasoning.py) without starting a server.

## Scope and evidence

- [Inkling 2 Small](SMALL-256K.md) has passed synthetic component checks on MI210. The two-replica MI250 layout still needs hardware validation.
- [Tiny Ergo](TINY-ERGO.md) diverged from its CPU reference on device. Amazon Ergo serving remains disabled.
- [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) is tracked for metadata only.

## Runtime and patch policy

The [plugin](cdna2/plugin.py) uses public registration hooks and leaves stock vLLM unchanged. [Staging](cdna2/stage.py) verifies the [source hashes](cdna2/data/backend.lock.json) and tunes the plugin in a temporary build directory. The `mini-parity` profile selects its own [attention implementation](plugin/profiles/mini_parity/ops/attention.py). No profile downloads or applies patches. Keep publisher weights and quantisation scales unchanged and report activation and KV precision separately.

For upgrades, update vLLM, ROCm and the image digest together in the [runtime lock](cdna2/data/runtime.lock.json). Run the [compatibility checks](.github/workflows/compatibility.yml), then verify worker dispatch, numerical accuracy and isolation on `gfx90a`.

[Source provenance](PROVENANCE.md) · [Notices](licenses/NOTICE.txt) · [Review runbook](REVIEW-RUNBOOK.md) · [Open work](TASKS.md)

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

[Original experiment plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting)
