# vLLM for AMD CDNA 2

A Python plugin for stock vLLM 0.35.0 and ROCm 10.1 on AMD Instinct MI210 and MI250 (gfx90a). Run [Inkling 2 Mini](docs/models/inkling2-mini.md) or try [Mistral 5 Nano](docs/models/mistral5-nano.md) with a 4,096-token limit including output. Nano is experimental and opt-in.

## Measured on one MI210

| Workload | Result |
|---|---|
| Mini · two warm 256K histories | [49.95 tokens/s combined](docs/research/2026-12-19-mi210-records/README.md) before the unified wheel |
| Nano · single-request decode on short English and code prompts | [15.28–15.42 tokens/s](docs/research/2026-12-25-nano-decode-fusion-round-1.md) with opt-in convolution/SiLU and gated RMS fusion, up from 13.20–13.34 with graph replay alone |
| Nano · 4,088 input tokens, eight outputs | [48.04–48.13 s to first token](docs/research/2026-12-25-nano-prefill-comparison.md) on the warm ordered control |

For Nano near 4K, processing the prompt dominates response time. [Nano profiling](https://github.com/n1024829/vllm-mi250/issues/87) will identify which operations account for that time and which limit decode speed.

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

Other model reports cover [Flash](docs/models/mistral5-flash.md), [Small](docs/models/inkling2-small.md) and [Ergo](docs/models/ergo.md).
