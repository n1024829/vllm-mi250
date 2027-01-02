# vLLM on AMD Instinct MI210 and MI250 (CDNA2)

**vllm-cdna2** is a Python plugin for stock vLLM 0.35.0 on ROCm 10.1.
It adds inference kernels for AMD CDNA2 GPUs (`gfx90a`), speculative decoding
and optional [Mooncake KV cache offload](docs/research/2026-12-28-mooncake-milestone-7-audit.md).

**[Run your first request on MI210](docs/guides/hpc-quickstart.md)** · [Docker and Charliecloud](docs/guides/deployment.md) · [CPU checks](#start-on-cpu)

## Model support

Both mixture-of-experts models fit on one 64 GiB MI210. The 4K profiles serve
text only, with **4,096 tokens per request** including the prompt and output.

| Model and [pinned checkpoint](src/vllm_cdna2/data/models.lock.json) | Parameters (total / active) | 4K profile |
|---|---|---|
| **[Inkling 2 Mini](docs/models/inkling2-mini.md)** by Thinking Machines Lab<br>[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | [26.4B / 3.4B](https://thinkingmachines.ai/news/inkling-2-mini/) | [Baseline](configs/mini-4k.yaml), up to 4 concurrent requests |
| **[Mistral 5 Nano](docs/models/mistral5-nano.md)** (NemoChonk Preview) by Mistral AI<br>[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 95.2B / 6.7B | [Experimental, opt-in](configs/nano-4k.yaml), up to 2 concurrent requests |

Mini also supports experimental [256K text chats](configs/mini-256k.yaml).
[Mini image input](ROADMAP.md#inkling-2-mini-image-input) and
[Nano long-context retrieval](docs/models/mistral5-nano.md#long-context-checks)
are still under evaluation. [Mistral 5 Flash](docs/models/mistral5-flash.md) serving is disabled.

On **MI250 / MI250X**, [Nano passed 4K HTTP serving checks](docs/research/2026-12-22-nano-layout-qualification.md)
on one 64 GiB GPU die. The test did not distinguish MI250 from MI250X or measure two-die scaling.

## Performance on one MI210

Ranges show medians across both launch orders. Mini used its bundled DSpark
speculative decoder. Nano ran without speculation. Compare results within each workload.

| Model | Workload | Result |
|---|---|---|
| Mini | One client, greedy DSpark | [63.24–63.32 decode tokens/s, **66.25–66.38** with opt-in fusion A](docs/research/2026-12-23-mini-fusion.md) |
| Mini | Two warm 256K chats, 512 output tokens each | [**45.05–45.09 tokens/s** combined, including first-token latency](docs/research/2026-12-23-mini-histories.md) |
| Nano | One request, 6–7 input tokens and 64 outputs | [**31.84–32.08 decode tokens/s** with the opt-in `narrow` graph](docs/research/2026-12-31-nano-narrow-two-pass.md) |
| Nano | One request, 4,088 input tokens and 8 outputs | [**25.78–25.81 s** to first token](docs/research/2026-12-28-nano-prefill-integrated.md) |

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

[Architecture](docs/guides/architecture.md) · [Upgrades](docs/guides/vllm-upgrades.md) · [Research index](docs/guides/workflow.md#research-index) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Attributions](THIRD_PARTY.md)

Archived model reports · [Inkling 2 Small](docs/models/inkling2-small.md) · [Amazon Ergo](docs/models/ergo.md)
