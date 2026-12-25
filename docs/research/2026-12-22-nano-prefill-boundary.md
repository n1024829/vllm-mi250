# M2.5 · Nano prefill peer isolation on 22 December 2026

[PR #30](https://github.com/n1024829/vllm-mi250/blob/c5a516e6a441ac679674b40e6e88c538a74d7430/docs/research/2026-12-21-nano-diagnostics.md#device-follow-up--22-december-2026) already reports a passing MI250 synthetic prefill run, including the 256/257 score pair, mixed attention through 2,049 keys, cache bytes and an isolated router. I reran its [score interpreter test](https://github.com/n1024829/vllm-mi250/blob/c5a516e6a441ac679674b40e6e88c538a74d7430/tests/runtime_cpu/test_mi210_nano_diagnostics.py) on CPU. It passed.

This independent test starts from main `0f12a61`. A request with 256 live keys fits one 256-key page. A peer with 257 keys needs a second page and changes the padded width of both requests to 512. The [ordered products](../../src/vllm_cdna2/models/mistral5_nano/ordered_attention.py) choose paired or serial sums by each row's live length. Using the batch width instead can change scores and the subsequent value mix.

## What the fixture checks

The [probe](../../src/vllm_cdna2/models/mistral5_nano/prefill_boundary.py) uses the existing CPU FP8 packer and page writer. It prepares A with live lengths 248–256 and B with 249–257. Each adds nine tokens. Test A, B, AB and BA. Request-specific seeds keep inputs fixed while physical pages and order change. Padding to 17 or 19 total rows keeps every case eligible for prefill. Unused pages start at 0xff. The CPU checks the decoded logical prefixes, the causal mask, masked probabilities and zero pad output.

An independent CPU loop evaluates both accumulation orders and requires the fixture to distinguish them at 256 and 257. It uses FP64 intermediates with FP32 rounding at each step. The existing vector softmax and ordered routing functions remain shared. A synthetic identity projection maps the first 512 attention outputs to router logits. The pad row tests biased stable tie handling. Compare live scores, masks, probabilities, BF16 outputs, logits, gains and top-ten IDs with the isolated request. The MI250 run also compares every physical cache byte to the CPU writer for each placement.

## Desktop reproduction

Use the pinned image from this branch, no weights and no GPU access for the Python step. From the checkout root, set `SCRATCH` to a fresh private directory outside Git. Keep the binary fixture local. The export refuses to overwrite an existing file.

~~~sh
set -e
mkdir -p "${SCRATCH:?private directory}"
bash scripts/build-container.sh --docker
docker run --rm --network none --entrypoint python -e VLLM_TARGET_DEVICE=cpu \
  -e VLLM_CDNA2_ENABLE=0 -e ATEN_CPU_CAPABILITY=avx2 -v "$SCRATCH:/out" \
  vllm-cdna2:0.2.0 -m vllm_cdna2.models.mistral5_nano.prefill_boundary --export /out/rows.bin
g++ -O2 -std=c++17 -ffp-contract=off scripts/nano-boundary.cpp -o "$SCRATCH/cpu"
"$SCRATCH/cpu" "$SCRATCH/rows.bin"
hipcc -O2 -std=c++17 -ffp-contract=off --offload-arch=gfx1201 scripts/nano-boundary.cpp -o "$SCRATCH/rx"
"$SCRATCH/rx" "$SCRATCH/rows.bin"
~~~

Two CPU exports agreed byte for byte (SHA-256 `a97d8df0c54b7d9055805c7ea3d2ec08affd80f02f8e9d32767b903a70a2027f`). The [C++ check](../../scripts/nano-boundary.cpp) receives decoded K/V with NaNs outside live prefixes and probabilities from CPU softmax. It recomputes the scaled score and value products using explicit FP32 FMA, including the incomplete eight-key tail, and checks each FP32 word before BF16 conversion. Masked scores use zero in the comparison. This isolates arithmetic. The desktop HIP program does not run Triton, the FP8 cache writer, softmax or routing.

## Desktop results

At [7b377cb](https://github.com/n1024829/vllm-mi250/commit/7b377cbf625a95c60f56905a9cba1f6593898365) the Python CPU comparisons passed in all four cases. Both the scalar C++ build and AMD Radeon RX 9070 (gfx1201, WSL HIP) matched the CPU export bit for bit. Each count includes masked or padded positions. The two executables checked the same fixture.

| Order | Padded width | Query rows including padding | FP32 score words | FP32 value-mix words |
|---|---:|---:|---:|---:|
| A | 256 | 17 | 69,632 | 69,632 |
| B | 512 | 17 | 139,264 | 69,632 |
| AB | 512 | 19 | 155,648 | 77,824 |
| BA | 512 | 19 | 155,648 | 77,824 |

The pinned CPU Triton interpreter also ran the real tiled value product on B's 256- and 257-key rows for head zero. Both agreed with the independent loop after emulating the interpreter's truncating BF16 store. The hardware check below retains normal BF16 rounding. To repeat the spot check in the pinned runtime with the installed wheel, use the following command.

~~~sh
TRITON_INTERPRET=1 ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=2 python - <<'PY'
import torch
from vllm_cdna2.models.mistral5_nano import prefill_boundary as probe
from vllm_cdna2.models.mistral5_nano.prefill_attention import _product, OPTS

_, batch, q, _, _, histories = probe.fixture("B")
ref = probe.reference("B")
for i in (7, 8):
    n = len(histories[i])
    x = torch.full((1, 512, 512), torch.nan)
    x[0, :n] = histories[i]
    lengths = batch.ends[i:i+1]
    out = torch.full((1, 16, 256), torch.nan, dtype=torch.bfloat16)
    _product[(1, 1, 4)](ref["prob"][i:i+1], x[:, :, 256:].contiguous(), out,
                       lengths, 512, False, **OPTS)
    mix = probe.products(q[i:i+1], torch.nan_to_num(x), lengths, 512)[3]
    truncated = (mix.view(torch.int32) & -65536).view(torch.float32)
    probe.same("head zero", out[0, 0].float(), truncated[0, 0])
PY
~~~

A fresh clone built with Docker reproduced the exported bytes. Its installed package and the locally tested wheel have the same Python and JSON site hash `00c8b3e75be5740e780f6e4da283f87636a3539821d46fef438b7860de81a6f6`. The MI250 check [passed on this revision](#mi250-result--23-december-2026).

## MI250 handoff

Build from this PR's recorded commit on a clean checkout. The [Apptainer recipe](../../deploy/apptainer/README.md) installs the project wheel. No model snapshot, session kit, #30 checkout, desktop binary or local results are needed. Save the commit, SIF digest and wheel SHA-256 from the build log. Use a fresh path for each run.

~~~sh
set -eo pipefail
mkdir -p "${SCRATCH:?private directory}"
export VLLM_CDNA2_SIF="$SCRATCH/nano-boundary.sif"
test ! -e "$VLLM_CDNA2_SIF"
git rev-parse HEAD
bash scripts/build-container.sh --apptainer 2>&1 | tee "$SCRATCH/build.log"
sha256sum "$VLLM_CDNA2_SIF"
~~~

Inside a single-die MI250 allocation with the same scratch directory, retain the scheduler's device restrictions. Allow an estimated ten minutes plus teardown. Start with no Nano overrides and no interpreter or graph capture.

~~~sh
set -eo pipefail
unset VLLM_TARGET_DEVICE TRITON_INTERPRET
export TRITON_CACHE_DIR=/scratch/triton
apptainer exec --rocm --env VLLM_CDNA2_ENABLE=0,ATEN_CPU_CAPABILITY=avx2 \
  --bind "$SCRATCH:/scratch" "$SCRATCH/nano-boundary.sif" \
  python -u -m vllm_cdna2.models.mistral5_nano.prefill_boundary --gfx90a \
  2>&1 | tee "$SCRATCH/boundary.log"
~~~

Require one gfx90a device, the intended site hash, four complete cases, 16 successful comparisons and exit zero. The script calls the existing ordered attention with prefill off → on → on → off per case, recreating the cache each time. It checks the prefill counter, the observed softmax calls and the synthetic router projection. Stop on the first discrepancy, missing dispatch, timeout or resource error. Discard the process and test caches to roll back. Production defaults remain unchanged. No timing or full-model parity claim follows from this synthetic test.

## MI250 result · 23 December 2026

[Slurm job `11902`](https://github.com/n1024829/vllm-mi250/pull/7#issuecomment-7982568831) on one MI250 gfx90a device completed with exit `0:0` and passed all 16 exact comparisons at tested commit [`47d0dfd3b1de`](https://github.com/n1024829/vllm-mi250/commit/47d0dfd3b1de1db0e9a22cc5bc227726cb7de1ea), merged in [#7](https://github.com/n1024829/vllm-mi250/pull/7). Cases A, B, A→B and B→A matched in prefill off → on → on → off order with confirmed prefill dispatch. SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`; wheel SHA-256 `ace631ab05effd0cb42d60ee5aae82c83966c235d5e3be0909d079b74166bc90`. This is a weight-free synthetic check only and makes no timing, full-model or combined-prefill claim.
