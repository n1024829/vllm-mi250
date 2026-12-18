# vLLM on AMD Instinct MI210 and MI250

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on AMD CDNA 2 (`gfx90a`) with **stock vLLM 0.35.0 and ROCm 10.1**. The experimental plugin handles Mini’s NVFP4 and MXFP8 experts without rebuilding vLLM. Ordinary decoding is the default. The optional DSpark draft model proposes seven tokens at a time for Mini to verify.

**Tested on one 64 GiB MI210.** MI250 hardware validation and [independent accuracy checks](REVIEW-RUNBOOK.md#independent-reference) are still pending.

[Installation](#installation) · [Other models](#other-models) · [MI210 results](#mi210-results) · [MI210 follow-up](#mi210-follow-up) · [DSpark setup](#optional-dspark-setup) · [Test guide](TESTING.md)

<a name="scope-and-evidence"></a>

## Other models

| Model | What passed | What remains |
|---|---|---|
| [Inkling 2 Small](SMALL-256K.md) | Synthetic component checks passed on MI210. [CPU DSpark replay](SMALL-DSPARK.md#numerical-investigation) matched 42/42 proposals with synthetic target inputs. | Check [NVFP4 and MXFP8 samples](prompts/mi210-components.md) on MI210 and [TP8 expert fusion](SMALL-FUSION.md) on MI250. |
| [Amazon Ergo](ERGO-CPU.md) | All [256 experts in layer 1](ERGO-FULL.md) matched eager Transformers on synthetic inputs. [CPU kernel tests](ERGO-KERNELS.md) isolated drift in the shared branch. | Retest [Tiny Ergo’s MI210 mismatch](TINY-ERGO.md#mi210-replay-on-13-december-2026) with [corrected arithmetic](ERGO-EXACT.md) and check native MXFP4. Serving is disabled. |
| [Mistral 5 Nano and Flash](MISTRAL-5.md) | CPU replays covered 512 draft experts and 262,144 vocabulary rows per model with synthetic target states. Sparse cache checks reached 256K. | [Nano component tests](prompts/mi210-nano.md) await MI210. Flash remains CPU-only. Serving is disabled and target acceptance is unmeasured. |

## MI210 results

### Mini prefill on 18 December 2026

With one client, the [experimental expert kernels](scripts/mini_load_sites.py) reached **1,844 fresh input tokens/s at 1K** and **1,876 at 4K**. Both launch orders improved at these lengths. The 3,000 tokens/s milestone still requires about 1.6× more speed. The serving defaults are unchanged.

| Fresh input tokens | Control tokens/s | Optimised tokens/s | Time to first token, control → optimised |
|---:|---:|---:|---:|
| 512 | 1,452 | 1,801 | 352 → 284 ms |
| 768 | 1,395 | 1,380 | 551 → 557 ms |
| 1,024 | 1,476 | 1,844 | 694 → 555 ms |
| 4,096 | 1,483 | 1,876 | 2,762 → 2,183 ms |
| 8,192 | 1,459 | 1,890 | 5,614 → 4,334 ms |

The [uncached test](MINI-LOAD.md#workload-and-metrics) used a 512-token chunk budget, greedy decoding and 32 forced output tokens. Each rate divides fresh input tokens by median client time to first token across six measurements per build. Each length used one prompt repeated three times per start. The second pair reversed both build and length order. All 30 paired outputs matched.

At 4K the two optimised starts measured 1,715 and 1,882 tokens/s. The control varied by less than 0.2%. **The 768-token case slowed down in both orders.** It includes a 256-token tail after the first 512 tokens. Both chunk sizes ran on both expert formats, but the timing runs did not trace individual kernels. The tail needs a separate comparison.

### Mini with a shared 256K prefix

The [cache diagnostic](scripts/mini_headroom.py) used a 4,096-token chunk budget, BF16 KV, seven greedy DSpark proposals and a target temperature of 1.0. Retaining draft cache pages at the shared boundary restored all 262,144 prefix hits for the warm 512-token suffix and all ten changed 32-token branches. The previous failure reused only 245,760 tokens.

| Workload | Time to first token | Rate |
|---|---:|---|
| Cold fill, 262,656 fresh tokens | 463.86 s | 566 fresh input tokens/s |
| One reader, 512 new tokens | 1.73 s | 44.00 decode tokens/s |
| Four readers, 32 new tokens each | 1.64 s median | 55.58 and 60.37 aggregate output tokens/s across two runs |

The four readers shared one history and generated 256 tokens each. First-token latency ranged from 0.96 to 2.85 seconds across eight requests. The cold fill used the existing long-context path. The short-prompt optimisation above only covers eligible single-request chunks of 256 or 512 tokens. Its effect on cold 256K fill remains unmeasured.

### Wave64 routing and graph memory

The [wave64 routers](MINI-WAVE64.md) ran 1.48–1.62× faster in isolation at widths 8, 16, 24 and 32. The six serving starts covered 1,008 greedy requests with matching outputs. With four clients, fixed-length throughput improved 1.3–2.0%, but application throughput rose 4.7–5.5% in one order and fell 13.3–13.5% in the other. The control itself moved 16.1%. **Keep the current router** pending longer, repeated serving measurements.

All eight [graph-memory probes](GRAPH-MEMORY.md) completed. Moving from four to eight DSpark capture slots increased capture memory from 284 to 418 MiB and reduced KV capacity by 334 tokens. Eight-client serving remains untested.

### Mini with sampling at 4K

On **18 December 2026**, Mini decoded at **65.57 tokens/s for one client** and delivered **96.09 tokens/s in aggregate for four clients** on one MI210. The [study](MINI-STUDY.md) used packed NVFP4 W13 and W2, BF16 KV and seven greedy DSpark proposals. The target sampled at temperature 1.0.

| Clients | Decode per user (tokens/s) | Aggregate (tokens/s) | First token | Total latency | Natural stops / requests |
|---:|---:|---:|---:|---:|---:|
| 1 | 65.57 | 55.24 | 273 ms | 1.48 s | 12 / 24 |
| 4 | 46.62 | 96.09 | 414 ms | 2.38 s | 12 / 24 |

Only the selected configuration ran all [12 prompts](configs/dspark-workloads.json) with two fresh seeds per load. The table reports [medians](scripts/mini_study.py) across requests for latency and decode, and across batches for aggregate throughput. Half the requests hit their output cap at each load. Peak sampled GPU memory was 59.93 GiB.

In the [sampler comparison](prompts/mini-1218-followup.md#3-explain-the-sampler-decision-and-design-a-repeat), probabilistic drafting decoded faster but finished 4 of 8 requests naturally at each load, versus 5 of 8 for greedy drafting. Its four-client median time to first token rose 6.6%, above the 5% limit. The [mixed INT8/BF16 cache](MINI-KV.md) failed the initial known-answer check before timing.

### Packed experts with DSpark

In the [16–17 December 2026 run](MI210-RESULTS-1216.md#application-results), packing both NVFP4 expert projections (W13 and W2) improved decode speed by **23–28%**. Each test used the same [12 application prompts](configs/dspark-workloads.json) and a fresh DSpark control. Both builds used graph decode and seven proposals.

| Clients | Paired batches | Median decode (tokens/s), control → packed | Paired decode gain | Throughput gain |
|---:|---:|---:|---:|---:|
| 1 | 72 | 63.32 → 77.93 | **23.11%** | 18.26% |
| 2 | 36 | 50.34 → 66.42 | **28.45%** | 23.57% |

The percentages are medians of the changes within matched batches. Output IDs and stops matched in all 144 paired requests. Decode improved in both launch orders, while first-token latency varied by order. Packing used a separate experimental build. The installation below keeps the existing serving defaults.

The [35-job queue](MI210-PLAN-1216.md) passed all 18 mandatory checks and 25 jobs overall. Seven jobs failed and three were blocked. [Separate diagnostics](MI210-RESULTS-1216.md#failures-repairs-and-limits) recovered those ten objectives across several builds.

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

## MI210 follow-up

See the [CPU audit follow-up and profiling plan](MINI-CHUNKS.md) and [open tasks](TASKS.md). The current target is **3,000 fresh input tokens/s** with **5,000 as the stretch goal**. The isolated 256/512 experiments, bounded 256K traces and sampler repeat have offline preparation only. The [18 December plan](prompts/mi210-next.md) is closed. Further GPU testing requires fresh authorisation.

Wider verifier tiles, four versus seven draft proposals and the grouped control remain open. The [Small and Ergo](prompts/mi210-components.md) and [Nano](prompts/mi210-nano.md) checks still await a qualified Mini study.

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

Run the graph model tests with the same response policy as the 14/14 result.

```bash
bash scripts/rocm-python.sh --mini-response-policy reserve64 -m pytest \
  --tier model --tp 1 --mini-mode decode-graph
```

Use `--mini-mode eager` for the other model suite. Omit `--mini-response-policy reserve64` to test the default response policy. To inspect the separate [chat profile](TESTING.md#optional-mini-chat-profile) offline, run `python -m cdna2.mini_chat plan`.

### Optional DSpark setup

For the experimental 4K profile, follow [single-folder DSpark serving](PROBABILISTIC-DSPARK-SERVING.md). It verifies the bundled draft in the Mini directory and supports greedy or probabilistic drafting. The new layout awaits device validation.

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

The [Intuit DSpark comparison](INTUIT-DSPARK.md) stages a second, separately verified checkpoint. Its opt-in MI210 plan compares both drafts on the same 12 prompts with one and two clients. The bundled draft remains the default for DSpark. Hardware results for Intuit are pending.

In a [CPU replay of ten development prompts](DSPARK-POLICY.md), Intuit needed 237 verification rounds and the bundled draft needed 282 for the same 884 output tokens. The study also compares branching and confidence-based proposal lengths.

## Runtime and patch policy

The [plugin](cdna2/plugin.py) uses public registration hooks and leaves stock vLLM unchanged. [Staging](cdna2/stage.py) verifies the [source hashes](cdna2/data/backend.lock.json) and tunes the plugin in a temporary build directory. The `mini-parity` profile selects its own [attention implementation](plugin/profiles/mini_parity/ops/attention.py). No profile downloads or applies patches. Keep publisher weights and quantisation scales unchanged and report activation and KV precision separately.

For upgrades, update vLLM, ROCm and the image digest together in the [runtime lock](cdna2/data/runtime.lock.json). Run the [compatibility checks](.github/workflows/compatibility.yml), then verify worker dispatch, numerical accuracy and isolation on `gfx90a`.

[Source provenance](PROVENANCE.md) · [Notices](licenses/NOTICE.txt) · [Review runbook](REVIEW-RUNBOOK.md) · [Open work](TASKS.md)

<a name="phase-a--finish-before-renting"></a>
<a name="candidate-queue-to-prepare-in-a6"></a>

[Original experiment plan and candidate list](https://github.com/n1024829/vllm-mi250/blob/9d93ab32c5174efef54c431cf9597b5b34b68be9/README.md#phase-a--finish-before-renting)
