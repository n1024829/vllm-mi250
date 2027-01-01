# vLLM on AMD Instinct MI210 and MI250 (CDNA2)

**vllm-cdna2** is a Python plugin for LLM inference on AMD Instinct GPUs
(`gfx90a`). It adds experimental support for Inkling 2 Mini and Mistral 5 Nano
to stock vLLM 0.35.0 on ROCm 10.1. The plugin includes tuned attention and
expert kernels, speculative decoding and optional Mooncake KV cache offload.

**[HPC quick start · Slurm and Apptainer](docs/guides/hpc-quickstart.md)** · [Docker and Charliecloud](docs/guides/deployment.md) · [CPU checks](#start-on-cpu) · [Model support](#model-support)

| Hardware | What you can try |
|---|---|
| AMD Instinct MI210 | Check plugin registration without weights, then run a local request with a 4K token limit on one 64 GiB GPU. See the [MI210 measurements](#performance-on-one-mi210) below. |
| AMD Instinct MI250 / MI250X | Each module exposes two 64 GiB GPU dies. [Nano 4K passed HTTP serving checks](docs/research/2026-12-22-nano-layout-qualification.md) on one die reported as MI250X / MI250. The run did not distinguish the two models or measure two-die scaling. |

## Performance on one MI210

| Model | Workload | Result |
|---|---|---|
| Mini | One client, greedy DSpark, normal scheduling | [**63.24–63.32 tokens/s** decode, **66.25–66.38** with opt-in fusion A](docs/research/2026-12-23-mini-fusion.md) |
| Mini | Four clients, greedy DSpark, normal scheduling | [**91.33–91.69 tokens/s** aggregate, **94.56–95.51** with fusion A](docs/research/2026-12-23-mini-fusion.md) |
| Mini | Two independent warm 256K chats, probabilistic DSpark, 512 output tokens each | [**45.05–45.09 tokens/s** aggregate](docs/research/2026-12-23-mini-histories.md) on the final turn, including first-token latency |
| Nano | Installed [opt-in short graph](docs/models/mistral5-nano.md#opt-in-short-graph), one request, 6 or 7 input tokens and 64 outputs | [**22.67–22.71 tokens/s** unscored](https://github.com/n1024829/vllm-mi250/blob/04df300f92425667cd0697201ca6357301c642a2/docs/research/2026-12-29-nano-target-baseline.md) · [**22.45–22.48 tokens/s** with scoring](docs/research/2026-12-29-nano-installed-short.md) |
| Nano | **Experimental** combined short graph, one request, 6 or 7 input tokens and 64 outputs | [**27.93–27.94 tokens/s** unscored](https://github.com/n1024829/vllm-mi250/blob/2d43e9a1661ed0e4a8bcefe1636165ac2f766607/docs/research/2026-12-30-nano-router-fold.md#short-target-only-graph) in a custom worker only |
| Nano | Ordered prefill, 4,088 input tokens and 8 output tokens | [**25.8 s** to first token, down from 47.8–47.9 s](docs/research/2026-12-28-nano-prefill-integrated.md) |

The ranges cover both launch orders. Mini’s [short DSpark graph test](docs/research/2026-12-22-mini-untuned-resolution.md#integrated-full-check--job-12000) measured 104.45 and 119.11 tokens/s in the two orders. The normal scheduling study above used 12 application prompts. Fusion A remains off by default.

With scoring and speculation off, Nano’s short graph improved decode by **15.26–15.64%** and cut time to first token by **63.42–64.08%** against the same fused configuration with short replay disabled. The ordered prefill row uses a separate configuration.

The **experimental 27.94 tokens/s** result required a custom worker combining parallel MXFP8 panels, fused residual operations, ordered MXFP4 streaming and a fused router. The installed profile measured **22.67–22.71 tokens/s** on the same short prompts. Both tests used target-only decode.

In separate experiments, parallel MXFP8 panels reached [24.17–24.28 tokens/s](docs/research/2026-12-29-nano-parallel-panels.md) on short prompts without scoring. Fused decode with packed attention reached [14.38–14.41 tokens/s](docs/research/2026-12-30-nano-4k-fusion.md) after 3,968 input tokens. Serving defaults remain unchanged.

## Model support

- [Inkling 2 Mini](docs/models/inkling2-mini.md) has a [target-only 4K baseline](configs/mini-4k.yaml) and experimental DSpark results at 4K and 256K. In a [greedy TP1 replay test](docs/research/2027-01-01-mini-tp1-dspark.md) on one MI210, native Q8v matched Q16 on 352 full-attention visits and preserved all 256 output tokens and four length stops.
- [Mistral 5 Nano](docs/models/mistral5-nano.md) is experimental and opt-in. It serves two concurrent requests of up to 4,096 tokens each, including output. A [synthetic consistency check](https://github.com/n1024829/vllm-mi250/blob/9669bd5b48b3e5c92fde7ea68ed26c6b806a13d5/docs/research/2026-12-27-nano-consistency.md) reached 64K. [Independent 16K retrieval](docs/research/2026-12-29-nano-retrieval-pairs.md) remains unqualified.
- [Mistral 5 Flash](docs/models/mistral5-flash.md) is under evaluation. Serving is disabled.

**Mini Q8v reader.** On one MI210 with a 4K limit, both the [sliced reader](docs/research/2026-12-31-mini-q8-quality.md) and [native TP1 reader with live merge](docs/research/2026-12-31-mini-native-q8.md) matched Q16 before and after rollback on all 3,968 full-vocabulary rows and 16 greedy decisions. All arms passed four of six chat prompts. JSON tool description and long recall reached the 128-token cap without a final answer. Q16 remains the default.

Peak PyTorch allocation was 59.20 GiB. The study did not measure throughput or test native TP2 or 256K serving. Q16 remains the default.

In a separate [Mini TP1 timing diagnostic](docs/research/2027-01-01-mini-tp1-timing.md) on one MI210, native Q8v matched Q16 on all 48 greedy streams including rollback. Median decode throughput rose by 0.36–0.77% across both launch orders, below the 5% threshold at every prefix length.

In a separate [single-MI210 attention test](docs/research/2026-12-31-mini-scratch.md), two 4K requests with a 256K reservation took **56.72 µs per call**, down from **350.35 µs**. Both arms used the [live-length merge](docs/research/2026-12-31-mini-live-merge.md). Skipping the value-buffer reset preserved bitwise Q16 output across 11 synthetic fixtures. This measures a single attention call.

With opt-in Mooncake offload, [Mini](docs/research/2026-12-28-mini-mooncake-mi210.md) and [Nano](docs/research/2026-12-28-nano-mooncake-cross-node-mi210.md) loaded prefixes written on the other node in single qualification runs over two MI210 nodes sharing a configured 535.86 GiB host-DRAM pool. Mooncake is off by default; the [Milestone 7 evidence audit](docs/research/2026-12-28-mooncake-milestone-7-audit.md) records tested profiles, transport, limits and non-claims. No performance claim is made.

## Start on CPU

Use Python 3.11+. The CPU checks below need only the test extra. See the [testing guide](docs/guides/testing.md) for numerical tests with PyTorch.

~~~sh
python -m pip install -e '.[test]'
vllm-cdna2 doctor
python -m pytest --tier cpu
python docs/research/2026-12-19-mi210-records/verify.py
~~~

## Deployment

On a cluster, use the [HPC quick start](docs/guides/hpc-quickstart.md) to stage an image and checkpoint for offline compute nodes. See the [deployment guide](docs/guides/deployment.md) for Docker, Apptainer and Charliecloud. To build the Docker image and check it without a GPU, run

~~~sh
bash scripts/build-container.sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
~~~

[Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Archived model reports · [Inkling 2 Small](docs/models/inkling2-small.md) · [Amazon Ergo](docs/models/ergo.md)
