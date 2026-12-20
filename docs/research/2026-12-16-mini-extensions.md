# Three isolated Mini tests for one MI210

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

These experiments follow the [InstaBox write-up](https://instabox.sh/blog/inkling-2-mini-on-our-gpus) and the [linked implementation notes](https://github.com/snailbrainx/inkling-2-mini-sm80#what-the-patches-do). They use our AMD Mini parity backend, the original greedy MTP and the pinned vLLM 0.35.0 image. No automatic tuning, VM provisioning or change to the fixed queue is included.

## Guest setup

Use the existing authorised MI210 session, its time limits and its verified stock image. Keep the original fixed and fusion directories intact. This archive supplies an additional controller and two complete plugin sites. The fixed control site starts with `80df52d65931`. The isolated tail site starts with `e517399d9673`. The launcher compares their complete digests, the two changed backend files and the manager and validator hashes. The wrapper mounts the controller first on `PYTHONPATH` and obtains the AMD backend and plugin entry point from the selected site. Use the included wrapper. A wheel alone is insufficient.

From the directory containing the archive and checksum, use a fresh directory on the guest. Set `MINI_RESULTS` to a new private absolute path outside the extraction.

```bash
set -eu
umask 077
sha256sum -c mini-extensions.tar.gz.sha256
mkdir mini-extensions
tar -xzf mini-extensions.tar.gz -C mini-extensions
cd mini-extensions
sha256sum --quiet -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
python3 -B -m scripts.conv_tail_stage builds
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/width-c1" width
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/rotation" rotation
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/short" tail --phase 4k-eager
```

These commands verify and print plans. Hardware commands below run sequentially with GPU index 0 and a network-disabled container. Leave time to collect results and close the session. The commands are independent. Each execution needs an unused output path. Replacing `--execute` with `--verify` replays a finished result on the guest without launching Docker. Preserve incomplete directories and use a fresh path for retries. Treat all raw results as private, especially token sequences, prompt inputs and server logs.

## 1. Compare four proposals with seven

I would start with the single-client graph run after the ordinary gates. Set absolute paths for the four existing guest inputs.

| Variable | Input |
|---|---|
| `INKLING2_MINI_CHECKPOINT` | Verified Mini target directory |
| `INKLING2_DSPARK_CHECKPOINT` | Original Mini config and MTP in their dedicated directory |
| `CDNA2_NATIVE_INPUTS` | Locked private input JSON for the 12 native prompts |
| `CDNA2_VERIFIER_CONTROLS` | Raw 18-gate directory including status, reasoning, smoke, eager and graph evidence from the identical control site with v2 draft evidence |

The container revalidates model hashes, inputs and the fixed controls before starting. Each command runs seven fresh engines. The ordinary engine supplies the reference. Then come seven, trimmed four, direct four, direct four, trimmed four and seven. All use a 4K limit, 512-token chunks, greedy sampling and no prefix caching or expert fusion.

```bash
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/width-c1" --execute width
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/width-c2" --execute width --clients 2
```

Each arm gets two starts, three repetitions and 72 measured requests per command. Use `--mode eager` for a separate diagnostic or `--repeats 5` for confirmation. The graph comparison includes its own ordinary control. Review `summary.json` for paired time and throughput ratios to seven, acceptance by position, emitted tokens per step, target padding, memory and single-client category results. Ratios below one favour shorter times. Ratios above one favour higher throughput. Review capped answers separately. The direct draft changes bidirectional attention, so its guesses can differ from the first four guesses of a full draft.

Require exact greedy IDs and stops, warmups, recovery, request ownership, rollback, counter reconciliation and observed execution. The graph run requires target FULL replay at 8 or 16 rows for seven and 5 or 10 for either four-token mode. The trimmed draft still runs 8 query rows per request. Direct four runs 5. The raw draft records include context-only calls and terminal work. No expert route tracing is added to the timings.

## 2. Compare fixed and rotating projection weights

No model mount is required. Start with `--tokens 8` if time is short. Omitting that flag covers 8, 16, 5, 10 and 1 rows in five containers.

```bash
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/rotation" --execute rotation
```

Each shape uses the same seeded BF16 matrices and graph length in both arms. One repeatedly reads the first matrix. The other rotates through at least two distinct matrices covering at least 64 MiB or four times the reported L2 size, whichever is larger. Missing L2 metadata is recorded. The graph covers complete cycles, at least 32 launches, and 15 event samples per surviving launch configuration. The checks compare every output slot after changing and restoring the input.

Inspect `summary.json` for ranking changes and `<rows>/components.jsonl` for raw samples and rejections. Verify any promising choice in a separate application comparison. This is a working-set experiment. It does not measure cache misses directly.

## 3. Check smaller BF16 convolution caches

Only the target mount is needed. Run eager and graph checks first. Both use identical dense and sparse commands, prompts on either side of a 512-token chunk, a changed input, restored prompts and 128-token greedy outputs.

```bash
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/short" --execute tail --phase 4k-eager
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/short-graph" --execute tail --phase 4k-graph
```

Proceed with a tested prefill budget that fits the session. The example uses 4,096 tokens. The 256K phase is the longest cache check. It uses a 262,144-token history, a 512-token branch and room for 256 output tokens. It compares 14 timed streams including ten measured turns and four natural-stop retrievals with a repeated branch. Each site starts cold. It retains periodic checkpoints every 16,384 tokens.

```bash
python3 -B -m scripts.mini_extensions --output "$MINI_RESULTS/long" --execute tail --phase 256k --budget 4096
```

The sparse wheel reserves the last four inputs of each active chunk to cover three preceding taps. With prefix caching it also backs the 8-token page ending at every possible 32-token hybrid hit. The existing cache policy decides which pages stay reusable. The kernel suppresses stores to the null page and leaves all in-chunk reads intact. This path is limited to one ordinary TP1 BF16 request. Keep it separate from speculative decoding and INT8 KV.

Require all six sparse allocation records on the candidate, none on the control, equal token hashes, matching prefix hits, complete streams, successful retrieval and graph evidence where requested. Check admitted token capacity independently of sampled HBM. vLLM can fill the same memory pool while admitting more tokens. Compare cold time, repeated times and time per output token separately. A single pair is a screening result.

## Rebuild from the desktop checkout

The hardware archive contains runtime files. The complete offline tests live in the source checkout. Start with a fresh `BUILDS` containing the pinned, unfused parity directory as `control`. The following use the existing local Python environments and cached dependencies.

```bash
python -B -m scripts.conv_tail_stage "$BUILDS" --create
python -B -m scripts.mini_width_schedule "$VLLM_SOURCE" "$OUT/scheduler.json"
python -B -m scripts.conv_tail_cpu "$VLLM_SOURCE" "$OUT/layout.json"
python -B -m scripts.mini_width_study --rehearse "$OUT/rehearsal" --inputs "$CDNA2_NATIVE_INPUTS" --repeats 3
python -B -m scripts.mini_width_cpu --checkpoint "$INKLING2_MINI_CHECKPOINT" --draft "$INKLING2_DSPARK_CHECKPOINT" --site "$BUILDS/control/site" --prefixes "$PREFIXES" --output "$OUT/width.json"
python -B -m scripts.rotation_cpu "$OUT/rotation.json"
python -B -m scripts.mini_extensions_bundle "$BUILDS" "$OUT/mini-extensions.tar.gz"
```

Use the CPU PyTorch environment for the weight and rotation tests. On Linux with Triton 3.9.0 and NumPy, run the following from the checkout. The interpreter uses the project's CPU BF16 arithmetic helpers. The compiler needs no GPU.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/conv_tail_kernels.py "$BUILDS" "$OUT/tail-compile"
TRITON_INTERPRET=1 python scripts/conv_tail_kernels.py "$BUILDS" "$OUT/tail-replay" --checkpoint "$INKLING2_MINI_CHECKPOINT"
python scripts/verifier_compile.py "$BUILDS/control/site" "$OUT/linear-compile" --rotation
TRITON_INTERPRET=1 python scripts/verifier_interpret.py "$BUILDS/control/site" "$INKLING2_MINI_CHECKPOINT" "$OUT/linear-replay" --rotation
```
