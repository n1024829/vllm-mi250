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
| Mini | One user, 4K profile, DSpark with fused activation | [**83.60–83.85 tokens/s** decode](docs/research/2026-12-19-mi210-results.md) with a longer wait for the first token |
| Mini | Two independent warm 256K chats | [**49.95 tokens/s** combined](docs/research/2026-12-19-mi210-records/README.md), including first-token latency |
| Nano | One request, fused decode | [**15.2 tokens/s** on short prompts and **12.5 tokens/s** after 3,968 input tokens](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md) |
| Nano | 4,088 input tokens, 8 output tokens | [**25.8 s** to first token, down **46%** from 47.8–47.9 s](https://github.com/n1024829/vllm-mi250/blob/a8fc98c2bf7fb9bbdcd5808b62e653c200512dfe/docs/research/2026-12-28-nano-prefill-integrated.md) with experimental prefill |

Mini results predate the unified wheel. Nano’s decode and prefill results come from separate experimental builds.

## Model support

- [Inkling 2 Mini](docs/models/inkling2-mini.md) has a [target-only 4K baseline](configs/mini-4k.yaml) and experimental DSpark results at 4K and 256K.
- [Mistral 5 Nano](docs/models/mistral5-nano.md) is experimental and opt-in. It serves two concurrent requests of up to 4,096 tokens each, including output. A [single-request consistency test](https://github.com/n1024829/vllm-mi250/blob/9669bd5b48b3e5c92fde7ea68ed26c6b806a13d5/docs/research/2026-12-27-nano-consistency.md) reached 64K.
- [Mistral 5 Flash](docs/models/mistral5-flash.md) is under evaluation. Serving is disabled.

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

On a cluster, use the [HPC quick start](docs/guides/hpc-quickstart.md) to stage an image and checkpoint for offline compute nodes. See the [deployment guide](docs/guides/deployment.md) for Docker, Apptainer and Charliecloud, and the [Mooncake P/D and KV offload runbook](docs/guides/mooncake-pd-runbook.md) for the two-node disaggregated deployment profile and operator procedures. To build the Docker image and check it without a GPU, run

~~~sh
bash scripts/build-container.sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
~~~

[Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Archived model reports · [Inkling 2 Small](docs/models/inkling2-small.md) · [Amazon Ergo](docs/models/ergo.md)
