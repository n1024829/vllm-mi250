# Nano on one MI210 · 19 December 2026

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

The opt-in target matched 40/40 greedy IDs and all five stops on two untraced autoregressive passes against the original CPU reference. The scores repeated exactly. All 72 cache tensors were cleared and checked before each pass. JSON decision eight selected 1338. The score tolerance remained 0.10 nats per token.

| Maximum absolute log probability gap | English | French | Maths | Code | JSON |
|---|---:|---:|---:|---:|---:|
| Nats | 0.055101 | 0.030366 | 0.022263 | 0.093875 | 0.069173 |

## Single-user timing

The MI210 replayed 35 body calls and 40 vocabulary calls on the five short prompts. All hidden states at the vocabulary head matched bitwise. Eager and graph runs agreed on IDs, stops, scores and top two candidates. In separate 64-token diagnostics, median post-first-token rates were 3.24 tokens/s eager on both prompts and 15.32 English or 15.37 code with graph replay. Each median covers three untraced trials with log probabilities disabled. Token digests matched across all trials and modes for each prompt. The independent CPU reference only covers the short tests.

## Scope

Use a dedicated process with the pinned ROCm PyTorch 2.13.0 runtime, AVX2 CPU dispatch, a fully loaded TP1 target, serial projections, one request and at most 128 total positions. The [context manager](../../src/vllm_cdna2/models/mistral5_nano/ordered_target.py) composes the settings that the study driver applied directly. It temporarily patches process-wide functions. Keep it outside shared workers. The graph context needs a real multi-token prefill before decode. Initialize on an idle, warmed engine and clear and verify the cache before every independent trial.

The [measurement helpers](../../src/vllm_cdna2/models/mistral5_nano/ordered_bench.py) take the loaded engine, target, sampling parameters and verified reference cases from [the full-model launcher](../../src/vllm_cdna2/models/mistral5_nano/nano_full.py). The study used separate copies of the timing loop and graph comparison. The public module combines them and checks the total position limit before requesting a trial. It does not load a model or change the launcher. Put the repository root, `nano`, `scripts` and the staged plugin on `PYTHONPATH`.

For an isolated study, run the original two passes inside `ordered_target(target.model)` first. Require 72 verified cache clears before each pass. After both succeed, keep the same context active for the following measurements. Use fresh output directories. The graph check runs its own eager comparison before capturing the single-token path.

~~~python
from ordered_bench import compare_graph, measure

eager = out / "eager"
eager.mkdir()
measure(llm.llm_engine, target, params, "eager", eager)
compare_graph(llm.llm_engine, target, params, expected, out / "graph")
~~~

Check both `verified` and `matches_reference` in the graph comparison. Agreement between two implementations alone cannot qualify the model. The [published records and checker](2026-12-19-mi210-records/README.md) let you audit these results without the model.

## Numerical changes

- [Ordered normalization and recurrence](../../src/vllm_cdna2/models/mistral5_nano/ordered_device.py) round the square root and reciprocal separately, preserve update order and divide the readout by rounded √128. [Fixed functions](../../src/vllm_cdna2/models/mistral5_nano/ordered_experiment.py) use layer constants and the entire BF16 input domain to build tables on CPU once. Inference uses those tables on the GPU.
- [Projection panels](../../src/vllm_cdna2/models/mistral5_nano/ordered_panel.py) and [expert kernels](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py) use the reduction order measured on the pinned CPU. The BF16 expert operation combines four partial sums in order.
- [Routing](../../src/vllm_cdna2/models/mistral5_nano/ordered_router.py) applies the [vector sigmoid](../../src/vllm_cdna2/models/mistral5_nano/ordered_sigmoid.py), stable selection and a tail-first ten-weight sum. The GPU matched all 1,048,576 synthetic sigmoid outputs, expert IDs and normalized gains in a seeded comparison. The optional CPU router is a diagnostic control.
- [Short attention](../../src/vllm_cdna2/models/mistral5_nano/ordered_attention.py) uses sequential FP32 multiply-adds. [Graph replay](../../src/vllm_cdna2/models/mistral5_nano/ordered_graph.py) refreshes recurrent indices and paged metadata while keeping the capture buffers at stable addresses.

The short gate covers five prompts with eight decisions each. It does not establish state equality, longer-context quality or speculative rollback. In the separate layer-zero test, all 65 live readouts matched. Ten memory states differed from the pinned WSL CPU by at most 1.863 × 10⁻⁹. The guest CPU showed the same differences. Replay with identical incoming state and frozen operands matched all 65.
