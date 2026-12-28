# vLLM for AMD CDNA 2

Python plugin for stock vLLM 0.35.0 and ROCm 10.1 on AMD Instinct MI210 and MI250 (`gfx90a`). MI250 scaling remains unmeasured.

## Performance on one MI210

| Model | Workload | Result |
|---|---|---|
| Mini | One user, 4K profile, DSpark with fused activation | [**83.60–83.85 tokens/s** decode](docs/research/2026-12-19-mi210-results.md) with a longer wait for the first token |
| Mini | Two independent warm 256K chats | [**49.95 tokens/s** combined](docs/research/2026-12-19-mi210-records/README.md), including first-token latency |
| Nano | One request, fused decode | [**15.2 tokens/s** on short prompts and **12.5 tokens/s** after 3,968 input tokens](https://github.com/n1024829/vllm-mi250/blob/27d3e5a7c82bc48e8276f0fe313b649370f644bc/docs/research/2026-12-27-nano-mi210.md) |
| Nano | 4,088 input tokens, 8 output tokens | [**25.8 s** to first token, down **46%** from 47.8–47.9 s](https://github.com/n1024829/vllm-mi250/blob/a8fc98c2bf7fb9bbdcd5808b62e653c200512dfe/docs/research/2026-12-28-nano-prefill-integrated.md) with experimental prefill |

Mini results predate the unified wheel. Nano’s decode and prefill results come from separate experimental builds.

## Model support

- [Inkling 2 Mini](docs/models/inkling2-mini.md) has experimental 4K and 256K profiles with DSpark.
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

See the [deployment guide](docs/guides/deployment.md) for Docker, Apptainer and Charliecloud. To build the Docker image and check it without a GPU, run

~~~sh
bash scripts/build-container.sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
~~~

[Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Archived model reports · [Inkling 2 Small](docs/models/inkling2-small.md) · [Amazon Ergo](docs/models/ergo.md)
