# vLLM for AMD CDNA 2

Run Inkling 2 Mini and evaluate experimental model integrations on gfx90a with a Python plugin for stock vLLM 0.35.0 and ROCm 10.1. The controller and lock checks run without a GPU.

## Measured on one MI210

[Mini](docs/models/inkling2-mini.md) served two independent 256K histories at **49.95 tokens/s combined** on warm turns. [Nano](docs/models/mistral5-nano.md) matched **40 of 40 greedy decisions** twice in a short ordered experiment. These [historical results](docs/research/2026-12-19-mi210-records/README.md) predate the unified wheel. MI250 scaling and the new image still need device validation.

See the [next GPU run plan](docs/plans/next-gpu-run.md) for priorities, preparation and the proposed time budget.

## Start on CPU

~~~sh
python -m pip install -e '.[test]'
vllm-cdna2 doctor
python -m pytest --tier cpu
python docs/research/2026-12-19-mi210-records/verify.py
~~~

Use Python 3.11+. See [testing](docs/guides/testing.md) for PyTorch and runtime checks.

## Deployment

Build locally with bash scripts/build-container.sh. Use VLLM_CDNA2_ENABLE=0 for stock vLLM in the same image. Set VLLM_CDNA2_PROFILE=untuned for the grouped control with the plugin enabled.

~~~sh
docker run --rm vllm-cdna2:0.2.0 --help
apptainer build cdna2.sif docker-daemon://vllm-cdna2:0.2.0
ch-convert -i docker -o dir vllm-cdna2:0.2.0 cdna2-root
~~~

[Deployment](docs/guides/deployment.md) · [Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Other model reports cover [Flash](docs/models/mistral5-flash.md), [Small](docs/models/inkling2-small.md) and [Ergo](docs/models/ergo.md).
