# Mini TP1 fusion experiment

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

Use a separate checkout at the reviewed revision, cached build tools and fresh directories. Keep the publisher checkpoint, runtime and backend locks unchanged. These are diagnostic builds. No hardware work is authorised here.

## Offline reproduction

Run from the checkout root. The controller needs Python, pytest and jsonschema. Set `UV_OFFLINE=1` with a private copy of a populated uv cache. Use an exact local vLLM 0.35.0 source tree for `VLLM_SOURCE`. The separate `TORCH_CPU` interpreter needs CPU PyTorch and NumPy. The Linux `TRITON_CPU` environment needs Triton 3.9.0 and NumPy. Use absolute interpreter paths. This also works across Windows and WSL by sharing the same files and translating paths.

```bash
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
b=staging/mini-fusion
r=runs/mini-fusion-cpu-repro
mkdir -p runs
mkdir "$r"
export TRITON_CACHE_DIR="$PWD/$r/cache"
for name in stock graph-control measured mini-parity; do
    dest=$name
    if [[ $name == mini-parity ]]; then dest=control; fi
    python -m cdna2.stage --offline --profile "$name" --output "$b/$dest"
done
for name in A activation B; do
    python -m cdna2.stage --offline --profile mini-parity --mini-fusion "$name" --output "$b/$name"
done
for name in stock graph-control measured control A activation B; do
    python -m cdna2.compat "$VLLM_SOURCE" --site "$b/$name/site"
done
MINI_FUSION_BUILDS="$b" python -m pytest --tier cpu -q
python scripts/fusion_cost.py "$ORIGINAL_RUNS" "$r/cost.json"
"$TORCH_CPU" scripts/fusion_torch.py "$r/torch.json"
"$TORCH_CPU" scripts/fusion_stress.py "$r/torch.json" "$r/stress.json"
TRITON_INTERPRET=1 "$TRITON_CPU" scripts/fusion_stress.py "$r/torch.json" "$r/stress.json" --interpret "$b" "$r/stress-interpreter.json"
TRITON_INTERPRET=1 "$TRITON_CPU" scripts/fusion_interpret.py "$b" "$r/interpreter.json" "$r/torch.json"
"$TRITON_CPU" scripts/fusion_compile.py "$b" "$r/gfx90a"
python scripts/fusion_dry.py "$b" "$r/rehearsal"
```

Repeat the builds in an empty `git archive HEAD` extraction with the same toolchain and compare build manifests, wheels and site hashes. Keep outputs and caches outside Git. Run the existing runtime CPU tier in the pinned offline image when available.

A precomputes the two FP32 factors for every raw BF16 word with PyTorch on the worker device. One shared 512 KiB table avoids relying on matching transcendental libraries. The fused kernel multiplies in order, rounds to BF16 and uses the locked quantiser body. `activation` writes that BF16 intermediate and retains normal W2 quantisation. B uses four FP32 partial sums, pairing slots 0/4 through 3/7 in the observed reduction order. The original padding mask follows the cast. Unsupported requests use the original path. Select only one variant. Roll back by restarting on the verified control site with a separate cache.

The interpreter emulates BF16 conversions and the signed one-hot dot. It checks the first 32 grouped W2 columns on 16 routed rows per format, with a full-width synthetic signed projection for the other tests. The compiler checks wave64 ELF and saves IR, assembly, metadata counts and hashes. Neither establishes device arithmetic, replay, speed or HBM use. Dry runs are synthetic and have no serving path.

The stress run uses 2,048 seeds, with eight expert slots per seed for the CPU oracles. The interpreter checks one rotating A slot and a full eight-slot B reduction per seed. It also reconstructs all 131,072 FP32 factor words with a 98 KiB experimental table. Only the offline compiler and interpreter see this layout. It raises register and instruction counts at four warps. Keep the original table for the first hardware comparison. The region counts in `stress.json` describe synthetic address coverage, with no cache or throughput model.

## Combined DSpark diagnostic

On 14–15 December 2026, one MI210 ran the [two fixed prompts](2026-12-19-mi210-results.md) against fresh graph controls. Each comparison used ten timed pairs across four engine starts. Output IDs matched in every pair.

| Decoder | Variant | Control (tokens/s) | Fused (tokens/s) | Paired decode gain |
|---|---|---:|---:|---:|
| Ordinary | A · input preparation and quantisation | 35.78 | 38.38 | 7.38% |
| Ordinary | B · output reduction | 35.25 | 36.27 | 2.91% |
| DSpark | A · input preparation and quantisation | 112.03 | 117.09 | 4.43% |

With DSpark, A reduced median time to first token from 682 to 642 ms and median request time from 1.820 to 1.730 s. Both arms accepted 1,065 of 1,505 draft tokens. B has only been measured with ordinary decoding. The next comparison is DSpark with and without A on the [12 application prompts](../../src/vllm_cdna2/data/dspark-workloads.json).

### Repeating the comparison

First compare A and B separately against fresh ordinary controls. Rank the candidates that pass output parity and dispatch checks by paired full-model decode speedup. A single surviving candidate can be screened with DSpark, but that result cannot establish which candidate is fastest. DSpark verifies eight target positions together, so the ranking may differ from ordinary one-token decode.

Stage a fresh control and the selected variant from the same source. In the dedicated diagnostic driver inside the container, set `CDNA2_DSPARK_FUSION` to `A` or `B` before launching only the matching DSpark candidate. Leave it unset for the control and for ordinary runs. The [Mini target](../../src/vllm_cdna2/models/inkling2_mini/mini.py) rejects a mismatched selection, prefix caching, multiple ranks and unsupported draft settings. With the variable absent, speculative decoding keeps fusion disabled. The ordinary fusion qualification procedure below remains separate.

Compare fresh DSpark-only and DSpark-plus-fusion engines in both launch orders using the same 1,024/128 requests, warmups, seven proposals and cache-off settings. Verify output IDs and recovery, all seven acceptance counters, actual draft replay and width-eight FULL target graphs. Record the selected site hash, `method=dspark`, `fusion_enabled=true` and matching `mini_fusion` and `dspark_fusion` on the candidate worker. Require a separate decode trace showing the selected kernel on all 48 expert visits per target step and no other fusion variant. Count retired graph launches in GPU work only. Keep traces out of request timings. Report paired speedup against DSpark alone, time to first token, total latency, acceptance and sampled peak memory.

The [CPU tests](../../tests/cpu/test_mini_dspark_fusion.py) exercise worker selection and rejection with simulated dependencies. Each new build still needs device measurements and independent accuracy checks.

## After a Mini fix

Use a new reviewed base and bring over the isolated fusion changes. Rebuild both sides and repeat the offline checks. Inspect any new Mini tests or response contracts and extend the required case inventory where appropriate. Keep the existing accuracy gates. The `bind` command below creates a fresh comparison directory, recording verified site identities, reviewed score hash and gate sources. Every job and the final review recheck this record. Any change requires a clean comparison. Do not reuse earlier campaign evidence.

## Future authorised device session only

Use the [existing protected-host preflight](2026-12-19-review-runbook.md#host-preflight), offline pinned ROCm 10.1 image, one idle MI210, verified Mini weights and [calibrated independent scores](2026-12-19-review-runbook.md#independent-reference). Complete ordinary Mini parity and investigate any open accuracy failures first. Preserve the other campaign and use a separate supervised session with fresh authorisation, deadline and shutdown protection. Never reuse its queue. The commands below run one local job at a time. Inspect each exit and the evidence before admitting the next job. Stop the affected comparison on failure, skip or missing proof.

Set absolute paths for `FUSION_BUILDS` (the verified builds above), `FUSION_RESULTS`, `FUSION_CACHE`, `INKLING2_MINI_CHECKPOINT`, `CDNA2_REFERENCE_SCORES` and its `CDNA2_REFERENCE_SHA256` value. Make the cache and results roots private and fresh. Set `CDNA2_TEST_WHEELS` if the offline image needs test packages. Run once with `p=A` and independently with `p=B`, including new controls. The jobs invoke the existing test tiers, probe, profiler and serial benchmark. All runs use TP1 and ordinary Mini.

```bash
p=A
python3 scripts/fusion_bench.py "$FUSION_BUILDS" "$p" bind "$FUSION_RESULTS/$p" "$CDNA2_REFERENCE_SCORES"
bash scripts/fusion-hardware.sh "$p" control gates
bash scripts/fusion-hardware.sh "$p" "$p" gates
bash scripts/fusion-hardware.sh "$p" control profile
bash scripts/fusion-hardware.sh "$p" "$p" profile
python3 scripts/fusion_bench.py "$FUSION_BUILDS" "$p" prerequisites "$FUSION_RESULTS/$p" "$CDNA2_REFERENCE_SCORES"
bash scripts/fusion-hardware.sh "$p" control start0
bash scripts/fusion-hardware.sh "$p" "$p" start0
bash scripts/fusion-hardware.sh "$p" "$p" start1
bash scripts/fusion-hardware.sh "$p" control start1
python3 scripts/fusion_bench.py "$FUSION_BUILDS" "$p" review "$FUSION_RESULTS/$p/review.private.json"
```

Use the [review bundle and attestations](2026-12-19-review-runbook.md#profile-decision) for the last command. Add the selected device BDF as `bus`. Each arm's `run` points to its `timing` subdirectory. Bind both reviewed peak byte counts to the maximum for that BDF over both HBM logs. Verify the two engine starts per arm, held-out prompt, separate profiler traces, device identity and original log windows manually.

The live probe compares eager and replay digests across builds, including inputs, IDs, gamma, W13, activation, operands, NV maxima, W2 and sum. The sampler must cover all requests on the same host monotonic clock with gaps at most three seconds at a one-second cadence.

Require exact intermediate bits, prompt and output IDs, full isolation and all existing application, independent accuracy and replay checks. Each start uses three warmups and five timed cache-off 1024/128 requests at concurrency one. The paired median gain must reach 5%, the lower 95% bootstrap bound must exceed 1 and TTFT and sampled peak HBM may regress by at most 5%. An eligible comparison still needs review. No command changes serving defaults.
