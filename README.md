# vLLM for AMD CDNA 2

Run [Inkling 2 Mini](docs/models/inkling2-mini.md) and evaluate [Mistral 5 Nano at 4K](docs/models/mistral5-nano.md) on gfx90a with a Python plugin for stock vLLM 0.35.0 and ROCm 10.1. The controller and lock checks run without a GPU.

## Measured on one MI210

### Inkling 2 Mini

Mini served two independent 256K histories at **49.95 tokens/s combined** on warm turns. This [measurement](docs/research/2026-12-19-mi210-records/README.md) predates the unified wheel. MI250 scaling and the new image still need device validation.

### Mistral 5 Nano

**The experimental 4K target passed on two fresh engines and over HTTP.** Both engines reproduced the same 320 greedy decisions twice against the CPU reference. A 4,088-token prompt produced the same eight tokens alone, over HTTP and alongside a shorter request. The server rejected 4,097 input tokens.

Median eager decode rates ranged from **2.40 to 2.81 tokens/s** on short English and code prompts. The 4,088-token prompt took **134.89 seconds to first token** when run alone. [Current optimisation work](docs/models/mistral5-nano.md#optimisation-work) targets decode speed and prompt processing time. Nano remains opt-in. See the [MI210 results and release criteria](docs/research/2026-12-20-nano-4k-mi210.md).

## Start on CPU

~~~sh
python -m pip install -e '.[test]'
vllm-cdna2 doctor
python -m pytest --tier cpu
python docs/research/2026-12-19-mi210-records/verify.py
~~~

Use Python 3.11+. See [testing](docs/guides/testing.md) for PyTorch and runtime checks.

## Deployment

Build locally with `bash scripts/build-container.sh` (Docker) or `--apptainer` (SIF). Both compile the wheel inside the container from the checkout source. The `--cpu` helper runs Python with the CPU selected and plugin registration disabled. Pass the same settings to Docker or Apptainer for stock CLI help. [Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md) each passed all 232 runtime tests.

~~~sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu vllm-cdna2:0.2.0 --help
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif python /opt/cdna2/smoke.py
~~~

Omit `VLLM_TARGET_DEVICE=cpu` for GPU serving. With the plugin enabled, set `VLLM_CDNA2_PROFILE=untuned` for the grouped control. For Charliecloud, unpack the Docker image with `ch-convert -i docker -o dir vllm-cdna2:0.2.0 cdna2-root`.

[Deployment](docs/guides/deployment.md) · [Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Other model reports cover [Flash](docs/models/mistral5-flash.md), [Small](docs/models/inkling2-small.md) and [Ergo](docs/models/ergo.md).
