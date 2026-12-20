# Nano and Mini on one MI210 · 19 December 2026

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

One 64 GiB AMD Instinct MI210 (`gfx90a`), stock vLLM 0.35.0, ROCm 10.1, PyTorch 2.13.0+rocm10.1.0 and Triton 3.8.0. All runs used a single compute die. There are no MI250 measurements in this set.

From the repository root, check the results with Python 3.10 or later. This uses the standard library and the three JSON files here.

~~~bash
python docs/research/2026-12-19-mi210-records/verify.py
~~~

## Mistral 5 Nano

[Nano measurements](nano.json) · [Arithmetic and scope](../2026-12-19-nano-ordered-mi210.md) · [Prompts and reference checks](../../../src/vllm_cdna2/models/mistral5_nano/nano_full.py) · [Timing loop](../../../src/vllm_cdna2/models/mistral5_nano/ordered_bench.py)

The target loaded 58,504 tensors, used serial projections and ran without drafting. The two clean passes each started with 72 verified cache clears. Both reproduced all 40 greedy IDs and all five stops. The largest absolute log probability gap was 0.093875 nats at code decision 6. The limit was 0.10 per decision.

The checker recomputes the CPU case digest, compares every ID, stop and score, and checks repeat equality. The graph comparison records mismatch counts at the input to the vocabulary head and equality flags for the top two candidates. Only the original measurements contain the underlying tensors or full candidate lists. The graph replay counts were 35 for the model body and 40 for the head.

| Single user, 64 tokens | Eager | Graph | Graph speedup |
|---|---:|---:|---:|
| English | 3.24 tokens/s | 15.32 tokens/s | 4.72× |
| Code | 3.24 tokens/s | 15.37 tokens/s | 4.74× |

The medians use three trials per prompt and mode with log probabilities disabled. Each rate divides 63 tokens by the sum of the intervals after the first token. Sequence digests agree across repeats and modes. The independent CPU reference covers the first eight decisions on each of five prompts. Longer rates remain diagnostic. The separate `failed_baseline_64` and `failed_baseline_profile` records describe an earlier configuration that failed the reference check. Its faster graph rates do not qualify it.

### Arithmetic checks

[Arithmetic measurements](arithmetic.json) include all 16 writer comparisons, alternating device timings and the router check. The two lists in each writer timing give eager and fused microseconds per call, respectively. Each includes 12 trials of 100 calls. Both paths used identical precomputed coefficients. Dense single-row BF16 medians were 166.74 and 105.19 µs.

Layer-zero rows follow input order including BOS. The fields `dc`, `isolated_mem`, `device_y` and `rms` count unequal values for decay, fixed-input memory, live readout and gated normalisation. `cpu_ok` and `device_ok` compare the guest CPU and GPU memory hashes with the pinned CPU replay. Ten of 65 live memory states differed. The largest absolute difference was 1.863 × 10⁻⁹. All readouts and all memory updates with identical frozen operands matched.

## Inkling 2 Mini

[Mini measurements](mini.json) · [Setup](../2026-12-19-probabilistic-dspark-serving.md#one-final-mi210-check-for-one-replica) · [Reader comparison](../../../tests/helpers/mini_reader_gate.py) · Request measurements

One replica ran two independent 262,144-token synthetic histories with BF16 caches and seven probabilistic DSpark proposals at temperature 1. The reader matched six cases bitwise. The checker evaluates all 12 paired timings per width, using the median of the candidate/original ratios. Each timing averages five warmed graph replays. The first server lacked worker log evidence. The retry enabled worker logging and rechecked the original selection and build hashes before measuring requests.

Both cold lookups retrieved their own code with zero hits. Each warm turn reused 262,144 tokens. The 512-token replies measured 73.36 tokens/s solo and 25.98 and 33.39 tokens/s together. The pair overlapped for 15.30 seconds with no preemptions. Aggregate throughput was 49.95 tokens/s over the complete joint request window. The reported rates use first-to-last token intervals for decode and earliest request start to latest response end for aggregate throughput. Raw event timestamps are omitted. The checker verifies the cache, overlap and timing bounds. It cannot reconstruct the original streams or judge coding quality.

## Evidence boundaries

The exported fields came from locally hash-verified outputs. The records omit credentials, host identifiers, runtime paths, raw logs, model weights, request text and private lookup codes. The reference file digest identifies the original input. The case digest can be recomputed from the included CPU decisions. Running the checker audits these records without rerunning inference.
