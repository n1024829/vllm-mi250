# vLLM for AMD CDNA 2

Run Inkling 2 Mini and evaluate experimental model integrations on gfx90a with a Python plugin for stock vLLM 0.35.0 and ROCm 10.1. The controller and lock checks run without a GPU.

## Measured on one MI210

[Mini](docs/models/inkling2-mini.md) served two independent 256K histories at **49.95 tokens/s combined** on warm turns. [Nano](docs/models/mistral5-nano.md) matched **40 of 40 greedy decisions** twice in a short ordered experiment. These [historical results](docs/research/2026-12-19-mi210-records/README.md) predate the unified wheel. MI250 scaling and the new image still need device validation.

## Start on CPU

~~~sh
python -m pip install -e '.[test]'
vllm-cdna2 doctor
python -m pytest --tier cpu
python docs/research/2026-12-19-mi210-records/verify.py
~~~

Use Python 3.11+. See [testing](docs/guides/testing.md) for PyTorch and runtime checks.

## Deployment

Build locally with `bash scripts/build-container.sh`. The `--cpu` helper runs Python with the CPU selected and plugin registration disabled. Pass the same settings to Docker for stock CLI help. [Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md) each passed all 232 runtime tests.

~~~sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu vllm-cdna2:0.2.0 --help
~~~

Omit `VLLM_TARGET_DEVICE=cpu` for GPU serving. With the plugin enabled, set `VLLM_CDNA2_PROFILE=untuned` for the grouped control. For HPC deployments, convert the Docker image with the appropriate tool.

~~~sh
apptainer build cdna2.sif docker-daemon://vllm-cdna2:0.2.0
ch-convert -i docker -o dir vllm-cdna2:0.2.0 cdna2-root
~~~

[Deployment](docs/guides/deployment.md) · [Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Other model reports cover [Flash](docs/models/mistral5-flash.md), [Small](docs/models/inkling2-small.md) and [Ergo](docs/models/ergo.md).
