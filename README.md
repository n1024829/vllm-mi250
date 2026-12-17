# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The experimental plugin handles Mini’s NVFP4 and MXFP8 experts without rebuilding vLLM. Ordinary decoding is the default. The optional DSpark draft model proposes seven tokens at a time for Mini to verify.

**Tested on one 64 GiB MI210.** MI250 hardware validation and [independent accuracy checks](REVIEW-RUNBOOK.md#independent-reference) are still pending.

[Installation](#installation) · [MI210 results](#mi210-results) · [Next MI210 run](#next-mi210-run) · [DSpark setup](#optional-dspark-setup) · [Test guide](TESTING.md) · [Model support](#scope-and-evidence)

## MI210 results

### Packed experts with DSpark

In the [16–17 December 2026 run](MI210-RESULTS-1216.md#application-results), packing both NVFP4 expert projections (W13 and W2) improved decode speed by **23–28%**. Each test used the same [12 application prompts](configs/dspark-workloads.json) and a fresh DSpark control. Both builds used graph decode and seven proposals.

| Clients | Paired batches | Median decode (tokens/s), control → packed | Paired decode gain | Throughput gain |
|---:|---:|---:|---:|---:|
| 1 | 72 | 63.32 → 77.93 | **23.11%** | 18.26% |
| 2 | 36 | 50.34 → 66.42 | **28.45%** | 23.57% |

The percentages are medians of the changes within matched batches. Output IDs and stops matched in all 144 paired requests. Decode improved in both launch orders, while first-token latency varied by order. Packing used a separate experimental build. The installation below keeps the existing serving defaults.

### Application prompts

In the earlier comparison with ordinary decoding, bundled DSpark delivered a median end-to-end speedup of **1.594× with one client** and **1.563× with two** in the five-repeat test. Across the three- and five-repeat tests, both decoders returned identical token IDs and stopped at the same point in all 384 paired requests. In 128 pairs, both reached the output limit.

The [15–16 December 2026 run](prompts/mi210-overnight-dspark.md) used one MI210, the `mini-parity` profile, a 4,096-token context, BF16 KV cache and graph decode. Prefix caching, expert fusion and the response reserve were off. Each [comparison](scripts/mini_screen.py) used two fresh starts per decoder in opposite orders. Arrows show ordinary decoding → DSpark with seven proposals.

| Repeats per start | Clients | Paired batches | First token (ms) | Total (s) | Decode (tokens/s) | Throughput (tokens/s) | End-to-end speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 72 | 263 → 282 | 2.182 → 1.470 | 35.95 → 63.38 | 31.83 → 52.37 | 1.595× |
| 3 | 2 | 36 | 402 → 401 | 3.189 → 2.161 | 29.85 → 50.85 | 43.77 → 67.21 | 1.533× |
| 5 | 1 | 120 | 265 → 270 | 2.185 → 1.470 | 36.05 → 63.04 | 31.85 → 52.71 | **1.594×** |
| 5 | 2 | 60 | 396 → 395 | 3.186 → 2.164 | 29.81 → 52.28 | 43.70 → 67.02 | **1.563×** |

Most of the gain came after the first token. Mini accepted 27.7% of draft tokens at each client count. In the five-repeat test, median paired speedups ranged from 1.22× to 1.91× across the 12 individual prompts and from 1.36× to 1.80× across the six two-client prompt groups.

The [benchmark](scripts/dspark_pair.py) counts each batch once. Latency and decode rate use the median across requests in a batch. Throughput counts all output tokens over the batch’s wall time. The tables report medians, with speedups calculated within each pair before taking the median.

### Fixed-length benchmark

One client repeatedly sent two prompts with 1,024 input tokens and **128 forced output tokens**. Mini accepted 1,065 of 1,505 proposals (70.8%) in each mode, compared with 27.7% on the application prompts. The speedups below measure decoding after the first token.

| Mode | Decode (tokens/s) | Paired decode speedup | First token (ms) | Total per request (s) |
|---|---:|---:|---:|---:|
| Decode graph | 35.47 → 112.10 | **3.16×** | 679 → 681 | 4.263 → 1.818 |
| Eager | 4.22 → 22.82 | **5.41×** | 677 → 679 | 30.768 → 6.250 |

Each mode included ten [timed pairs](scripts/paired_report.py) across two starts per decoder, plus six warmup pairs excluded from timing. All output IDs matched across decoders and modes, including warmups.

In a separate [expert fusion experiment](MINI-FUSION.md#combined-dspark-diagnostic), combining input preparation and quantisation raised DSpark graph decode from **112.03 to 117.09 tokens/s** (+4.43% paired) against a fresh control. Fusion A remains opt-in. Only the two fixed prompts have been tested with DSpark and fusion together.

### Accuracy and long context

- **Response limits.** With the optional [64-token response reserve](cdna2/response_policy.py), Mini passed 14/14 model tests in each mode. The default policy passed 11/14 because [two prompts hit their output limits](prompts/mi210-diagnostics.md#mini-responses). The timing runs used no response reserve.
- **Tool use.** Mini made no tool calls across 54 held-out requests with tools disabled. When asked to call a disabled tool, it included the expected chemical symbol in only 3/18 replies. Asking for the symbol directly yielded 18/18 exact answers.
- **[256K context](prompts/mi210-diagnostics.md#long-context).** In a separate test, the `measured` build decoded at 27.88 tokens/s and `mini-parity` at 20.39 tokens/s. Both reused 262,144 cached tokens and retrieved all four codes, but their generated sequences differed.

## Next MI210 run

The [35-job queue](MI210-PLAN-1216.md) is closed. The original package passed all 18 mandatory checks and 25 jobs overall. Seven jobs failed and three were blocked. [Separate diagnostics](MI210-RESULTS-1216.md#failures-repairs-and-limits) recovered those ten objectives across several builds.

The [next step](TASKS.md#mini-work-before-another-gpu-booking) is to prepare an opt-in build with both packed projections. A future MI210 run will compare packing alone with packing plus the [`ahead128` loop controller](MINI-LOOP.md) at both client counts.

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

To run the optional Mini, Small and Ergo draft tests, install the [draft dependencies](pyproject.toml) in the active environment. These tests use CPU PyTorch.

```bash
python -m pip install -e ".[test,draft]"
python -m pytest --tier draft_cpu -q
```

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

Preview the two-client application benchmark from the checkout. This command needs only the controller and prints the plan without starting a server or loading weights.

```bash
python -m scripts.dspark_device --mode decode-graph --graph-only --concurrency 2 --repeats 3
```

For the original 24-job DSpark benchmark, follow the [paired build instructions](prompts/mi210-parity.md#prepare-offline) and [offline queue preparation](prompts/dspark-handoff.md#offline-queue-preparation). It covers 18 fixed checks, four application tests and two profiling runs. The `--graph-only` flag applies to the application tests. The fixed comparison still runs both eager and graph decode.

The [Intuit DSpark comparison](INTUIT-DSPARK.md) stages a second, separately verified checkpoint. Its opt-in MI210 plan compares both drafts on the same 12 prompts with one and two clients. The bundled draft remains the default for DSpark. Hardware results for Intuit are pending.

In a [CPU replay of ten development prompts](DSPARK-POLICY.md), Intuit needed 237 verification rounds and the bundled draft needed 282 for the same 884 output tokens. The study also compares branching and confidence-based proposal lengths.

## Scope and evidence

- [Inkling 2 Small](SMALL-256K.md) has passed synthetic component checks on MI210. The [ordered CPU DSpark replay](SMALL-DSPARK.md#numerical-investigation) matched 42/42 proposals and every recorded stage on synthetic target inputs. The [TP8 expert fusion](SMALL-FUSION.md) and two-replica MI250 layout still need hardware validation.
- [Amazon Ergo](ERGO-CPU.md) matched eager Transformers across all 256 experts in the [layer 1 CPU test](ERGO-FULL.md) with synthetic inputs. The [offline kernel study](ERGO-KERNELS.md) traced most of the numerical drift to the shared branch. The earlier [Tiny Ergo discrepancy on MI210](TINY-ERGO.md) remains unresolved, and serving is disabled. See also the [Triton reference](ERGO-EXACT.md) and [DSpark attention checks](ERGO-DSPARK.md#numerical-investigation).
- [Mistral Large 4](MISTRAL-LARGE-4.md) uses AMD Quark MXFP4 for desktop expert tests. The packed decoder, fused activation and one-token routing experiments are opt-in. Device tests and serving remain deferred.

## Runtime and patch policy

The [plugin](cdna2/plugin.py) uses public registration hooks and leaves stock vLLM unchanged. [Staging](cdna2/stage.py) verifies the [source hashes](cdna2/data/backend.lock.json) and tunes the plugin in a temporary build directory. The `mini-parity` profile selects its own [attention implementation](plugin/profiles/mini_parity/ops/attention.py). No profile downloads or applies patches. Keep publisher weights and quantisation scales unchanged and report activation and KV precision separately.

For upgrades, update vLLM, ROCm and the image digest together in the [runtime lock](cdna2/data/runtime.lock.json). Run the [compatibility checks](.github/workflows/compatibility.yml), then verify worker dispatch, numerical accuracy and isolation on `gfx90a`.

[Source provenance](PROVENANCE.md) · [Notices](licenses/NOTICE.txt) · [Review runbook](REVIEW-RUNBOOK.md) · [Open work](TASKS.md)

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

[Original experiment plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting)
