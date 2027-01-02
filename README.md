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
| Nano | Target-only short graph, one request, 6 or 7 input tokens and 64 outputs | [**31.84–32.08 tokens/s** with `narrow`, **22.63–22.70** with mode `1`](docs/research/2026-12-31-nano-narrow-two-pass.md) |
| Nano | Ordered prefill, 4,088 input tokens and 8 output tokens | [**25.8 s** to first token, down from 47.8–47.9 s](docs/research/2026-12-28-nano-prefill-integrated.md) |
| Nano | Diagnostic 4K prefill with grouped experts and fused convolution, 4,088 inputs and 8 outputs | [**12.40 s** to first token, **329.78–329.81 prompt tokens/s**](docs/research/2026-12-31-nano-combined-prefill-conv.md) |

The ranges cover both launch orders. Serving defaults are unchanged. Mini’s normal scheduling study used 12 application prompts. Its [short DSpark graph test](docs/research/2026-12-22-mini-untuned-resolution.md#integrated-full-check--job-12000) measured 104.45 and 119.11 tokens/s in the two orders. Fusion A remains off by default.

### Nano short decode and 4K prefill

For the [short graph setup](docs/models/mistral5-nano.md#opt-in-short-graph), set `VLLM_CDNA2_NANO_SHORT_GRAPH=narrow` before starting the worker. Keep the cached FP32 vocabulary head and disable speculation and prefix reuse. Restore `1` and restart to roll back.

Two independent passes measured unscored decode over 63 intervals per completion. Peak allocation stayed at **56.316 GiB** in both modes. Generated IDs, stops, scored warm-ups, cancellation, refill and rollback checks passed. The [earlier custom worker](docs/research/2026-12-30-nano-router-fold.md#short-target-only-graph) reached 27.93–27.94 tokens/s in a separate experiment.

The 4K diagnostic used a separate prefill graph. Fusing convolution reduced median time to first token by 11.27–11.62% on 3,968- and 4,088-token inputs. Decode regressed by up to 1.01% on the 3,968-token input. [Expert computation](docs/research/2026-12-31-nano-conv-profile.md) remains the largest measured prefill cost. Both inputs fell short of the 500 prompt tokens/s target.

### MI210 experiments through 2 January 2027

These results come from separate development branches. The profiles and defaults on `main` are unchanged.

**Nano short decode.** On the same English and code prompts, [sharing weight reads in the native depth-one MTP verifier](https://github.com/n1024829/vllm-mi250/pull/480) improved median decode by 12.51–13.21% over ordinary MTP. Across two passes and both launch orders, median decode with shared reads reached **15.00–15.82 tokens/s** and the `narrow` target alone reached **31.90–32.00 tokens/s**. All 72 timed requests reproduced the 64 expected IDs and length stops. The target-only worker also used different fusions and a cached FP32 vocabulary head.

**Nano 4K prefill.** In an [installed model diagnostic with streamed experts](https://github.com/n1024829/vllm-mi250/pull/525#issuecomment-8302079077), fused softmax cut median time to first token by 4.01–4.21% across both inputs and launch orders. It reached **192.46–192.85 prompt tokens/s**, below the 500 target. All 24 timed outputs and stops matched, with unchanged peak allocation. Held-out quality and two qualification passes remain open. The faster grouped-expert result above used a separate graph.

**Mini image chat.** These experimental profiles use one MI210 and keep image inputs separate from the text profiles.

| Workload | Observed result |
|---|---|
| [One image at 4K](https://github.com/n1024829/vllm-mi250/blob/80292d2978305f21a4d04673b21cb3cf2dcabfdf/docs/models/inkling2-mini.md#one-image-with-the-bundled-dspark), greedy DSpark, serial diagnostic | Both launch orders matched all eight visual answers and natural stops. DSpark increased median time to first token by 14.43–23.59 ms but reduced median request time from **1.40–1.41 s to 0.88–0.89 s**. |
| [Two images at 4K](https://github.com/n1024829/vllm-mi250/blob/47a36fbffa9bcd7a73c2f66b12845948a3c187aa/docs/models/inkling2-mini.md#ordered-answers-and-capacity-on-2-january-2027), target only | Two fresh servers returned all four colour pairs in order, including `red blue` and `blue red`. Two 640×640 images fit in a 4,095-token prompt with one output token. Cancellation, slot reuse and text rollback passed. |
| [One image at 256K](https://github.com/n1024829/vllm-mi250/pull/537), target-only diagnostic | Mini identified red and blue at four image positions. Follow-ups reused all 262,144 history tokens without re-encoding the image. One run failed the cold-encode check when the encoder cache retained an image. Fresh workers passed. Concurrent capacity and eviction remain unverified. |

## Model support

- [Inkling 2 Mini](docs/models/inkling2-mini.md) has a [target-only 4K baseline](configs/mini-4k.yaml) and experimental DSpark results at 4K and 256K. Existing profiles remain text-only while [image qualification](ROADMAP.md#inkling-2-mini-image-input) is underway.
- [Mistral 5 Nano](docs/models/mistral5-nano.md) is experimental and opt-in. It serves two concurrent requests of up to 4,096 tokens each, including output. A [synthetic consistency check](https://github.com/n1024829/vllm-mi250/blob/9669bd5b48b3e5c92fde7ea68ed26c6b806a13d5/docs/research/2026-12-27-nano-consistency.md) reached 64K. [Independent 16K retrieval](docs/research/2026-12-29-nano-retrieval-pairs.md) remains unqualified.
- [Mistral 5 Flash](docs/models/mistral5-flash.md) is under evaluation for [GPU-resident inference](ROADMAP.md#mistral-5-flash).

### Correctness and remaining limits

**Mini keeps Q16 as the default.** At 4K, the [sliced Q8v reader](docs/research/2026-12-31-mini-q8-quality.md) and [native TP1 reader](docs/research/2026-12-31-mini-native-q8.md) matched Q16 on 3,968 full-vocabulary rows and 16 greedy decisions, including rollback. Peak allocation was 59.20 GiB. All configurations passed four of six chat prompts. JSON tool description and long recall hit the 128-token cap without a final answer.

- [Attention alone](docs/research/2026-12-31-mini-scratch.md) took 56.72 µs per call, down from 350.35 µs, when the live merge skipped clearing the value buffer. This synthetic test used two 4K requests in a 256K reservation.
- [Target-only decode](docs/research/2027-01-01-mini-tp1-timing.md) matched all 48 greedy streams. Median throughput rose just 0.36–0.77% across both orders, below the 5% threshold at every prefix length.
- [Greedy DSpark replay](docs/research/2027-01-01-mini-tp1-dspark.md) matched Q16 on all 352 full-attention visits. Three short prompts and one repeat reproduced all 256 target token IDs and four length stops.

**Nano’s [packed BF16 head](https://github.com/n1024829/vllm-mi250/pull/433) remains in draft.** In a [single diagnostic pass](https://github.com/n1024829/vllm-mi250/blob/81042c774809a0c9fdf55a78c9ab33516a50c3fa/docs/research/2026-12-31-nano-packed-head.md), the packed head reached 34.26–34.28 tokens/s with 1.656 GiB less peak allocation than the cached FP32 head. Token IDs matched, with up to 0.000063 nat of top-two score drift. [Held-out evaluation stopped](https://github.com/n1024829/vllm-mi250/issues/430#issuecomment-8284381416) when the cached FP32 reference failed a graph capture check. The packed worker never ran in that evaluation. Quality and two clean passes remain outstanding.

**Flash serving remains disabled.** [Live MTP replay on one MI210](https://github.com/n1024829/vllm-mi250/blob/ba2d091610a2481bbea7f2d9a3f7994a7b245dfe/docs/research/2026-12-31-flash-controls.md#mi210-live-replay--job-13270) matched 15 target decisions across three short histories. No GPU round reached a third eligible proposal. An [extended code history on CPU](https://github.com/n1024829/vllm-mi250/blob/ba2d091610a2481bbea7f2d9a3f7994a7b245dfe/docs/research/2026-12-31-flash-controls.md#extending-the-code-history--1-january-2027) accepted all three proposals in the final round, but cross-host numerical checks failed. Serving capacity and throughput remain unverified.

### Mooncake offload

With opt-in Mooncake offload, [Mini](docs/research/2026-12-28-mini-mooncake-mi210.md) and [Nano](docs/research/2026-12-28-nano-mooncake-cross-node-mi210.md) loaded prefixes written on the other node in single qualification runs over two MI210 nodes sharing a configured 535.86 GiB host-DRAM pool. Mooncake is off by default. The [Milestone 7 evidence audit](docs/research/2026-12-28-mooncake-milestone-7-audit.md) records tested profiles, transport, limits and non-claims. No performance claim is made.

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
