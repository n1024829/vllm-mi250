# Mini Q8v checkpoint comparison on one MI210 · 31 December 2026

**Q8v matched Q16 and the restored reference on every declared input.**
[Job 13159](https://github.com/n1024829/vllm-mi250/pull/375#issuecomment-8253566423)
completed in 661 seconds with exit 0. Keep Q16 as the default. Advance
Q8v to a separate native TP2 test if capacity permits. This study measures
output quality only. Neither model speed nor 256K serving was tested.

## What ran

The [driver](../../scripts/mini_q8_quality.py) used a private wheel for
the pinned target with speculation and prefix caching disabled, eager TP1,
one request, a 4,096-token limit and 512-token chunks. At each selected
full-attention visit the [worker](../../scripts/mini_q8_worker.py) ran
native Q16, remapped the live BF16 cache to 32-token pages and ran Q8v in
two 12-query-head, four-KV-head slices on the same GPU. Each slice used
52 splits, the original scaling, FP32 accumulation and the gated merge.
The worker required a compiled Q8v receipt, finite results and bitwise
equality before copying the candidate output into the model. There were
4,480 switched visits and 16,752 Q8v launches. The repeated Q16 control,
every native arm and every restored arm recorded zero candidate launches.

Teacher forcing used groups of up to eight query rows, preserving the
128-query relative bias origin. Generation switched only singleton decode.
Each held-out case ran native, Q8v, then restored native in one engine.
A separate 128-token calibration sequence matched in two native passes.

| Held-out slice | Full vocabulary rows | Forced scores | Top-two gaps ≤ 0.02 nat | Q8v launches |
|---|---:|---:|---:|---:|
| Prose | 384 | 383 | 0 | 768 |
| Code | 384 | 383 | 0 | 768 |
| Arithmetic | 384 | 383 | 1 | 768 |
| Editing | 384 | 383 | 0 | 768 |
| Dialogue | 384 | 383 | 0 | 768 |
| Retrieval | 2,048 | 2,047 | 0 | 4,096 |

All 3,968 rows of 200,058 finite logits matched by ordered SHA-256 over
32-row FP32 chunks. This implies zero KL divergence, no top-1 flips,
complete top-eight overlap and zero paired perplexity change. The 3,962
forced scores and top lists also matched directly. Median, p99 and maximum
absolute chosen-score errors were all zero. The 16-token greedy and streamed
fixture matched all teacher winners in all three arms. Its largest
decode-to-teacher gap was **0.000007749 nat**, strictly below 0.02.
The greedy and streamed requests used 480 candidate launches together.

| Chat case | Input tokens | Output tokens | All three arms | Q8v launches |
|---|---:|---:|---|---:|
| JSON readiness | 22 | 81 | Correct stop | 1,296 |
| Subtraction | 25 | 58 | Correct stop | 928 |
| Planet name | 26 | 45 | Correct stop | 720 |
| JSON tool description | 36 | 128 | Length cap, failed | 2,032 |
| Multi-turn recall | 35 | 83 | Correct stop | 1,328 |
| Long recall | 1,708 | 128 | Length cap, failed | 2,032 |

Generated token hashes, final text, stop reasons and grades matched.
Both failures used 126 reasoning tokens and returned no final text under
the 128-token cap despite requested effort `none`. Four natural stops per
arm each had one discarded lookahead step. All 18 control responses
matched. An independent check of 41 records verified coverage, raw response
equality, full-logit hashes, launch metadata and reference restoration.

These are six templated teacher inputs and six chat prompts. With zero
disagreements in six independent trials the one-sided 95% upper bound
would be 39.3%. That is illustrative only. Neither prompt independence nor
population coverage is established. Sampling, route traces, native TP2,
graph replay, cache sharing and longer histories remain unqualified here.

## What the first two jobs established

[Job 13137](https://github.com/n1024829/vllm-mi250/pull/375#issuecomment-8247876730)
verified the checkpoint, then failed in the CLI with duplicate LLVM option
registration (226 s, exit 1). The private [Torch-first bootstrap](2026-12-24-registry-order.md)
also covers the CLI entry point here. No reader ran in that attempt.

[Job 13140](https://github.com/n1024829/vllm-mi250/pull/375#issuecomment-8250582107)
at `29f466b` failed the [declared](https://github.com/n1024829/vllm-mi250/issues/366#issuecomment-8247757763)
chat coverage check (476 s, exit 1). Before that failure, the six teacher
comparisons and the greedy trace completed with 8,416 verified Q8v launches
and exact rollback. Their largest teacher gap was 0.000007749 nat. The
first chat gave the same response and stop in both arms. With a 22-token
prompt and 81 outputs, the candidate log began with eight visits at length
103 **before** the expected steps at lengths 23–102. The scheduler dump
showed a step at 102 computed tokens and 81 output tokens. The probe could
switch readers after the HTTP response while the worker still had a step
in flight. The trace cannot establish request isolation or chat rollback.
The checker still rejects it.

The [revised comparison](https://github.com/n1024829/vllm-mi250/issues/366#issuecomment-8250620374)
fixes the reader selection until a 32-token control prompt with a one-token
cap has run. The same worker accepts one request at a time with asynchronous
depth two. Check all eight full-attention visits at each prefill and decode
step, one discarded lookahead step on a natural stop below the cap, none
past the cap and all visits for the final control. Compare the control's
output and log probability across readers. No discarded step counts as an
answer token. Keep the scheduling policy unchanged.

## Binary check

The [component study](https://github.com/n1024829/vllm-mi250/blob/9be54d62b855b722a0ea52eff902e324340920e8/docs/research/2026-12-31-mini-q8-rank.md) recorded HSACO
`2c2ba4095a91`. The model worker in 13140 returned `92ebeabaca52`. A
gfx90a offline rebuild at the installed module path reproduced the full
model-worker binary hash. Only `.debug_info` and `.debug_line` differed
from the archived component binary. Two lines were added above the reader
in `parity.py`. The 9,600 bytes of executable code in `.text` matched
exactly (SHA-256 `ed4d188c63a1f47a74d3db67d256b7d4d1d0aba115ab02aa897c4c43e33a8492`).
Both used four wave64s, 48 BF16 16×16×16 MFMAs, 171 VGPR, 100 SGPR, no
spills, 16 KiB LDS and zero fixed private scratch.

## Provenance and next experiment

- [Test commit](https://github.com/n1024829/vllm-mi250/commit/e9d03a944053e5ab044d392517ba668ac0534d13)
  with the pinned reader from [#349](https://github.com/n1024829/vllm-mi250/pull/349).
  The staged module hash begins `fc95036b03f1`. The current-main integration
  with `f1249c5` passed 91 focused CPU tests and reused the same reader.
- `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
  with the repository checkpoint checks, publisher formats and BF16 KV.
- Stock image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.
  SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
  Wheel SHA-256 `eda105891a0d6ab33ba7776117e5ac6b5fef83214a50b46c136e32c7e3db9c1f`.
  Installed site `e8b67ed484b5d8e92d86a89684bb84bfaa961f81db5883e6273bcb6678403d5c`.
- MI210 gfx90a, 104 CUs, HIP 7.16.26385, torch 2.13.0+rocm10.1.0,
  Triton 3.8.0+git669b31ac.rocm10.1.0 and vLLM 0.35.0+rocm101.
  Startup warned about an unavailable optional expert-parallel extension.
  The selected Mini backend and publisher formats passed the worker checks.
- Peak PyTorch allocation in the worker was 63,562,883,584 bytes (59.20 GiB), including
  engine cache and probe buffers. The experiment used 1,363 GPU seconds
  including both failures. The reader studies total 3,701 GPU seconds.

The cheapest next model experiment is a 4K native two-rank smoke on two
colocated MI210s, about 20–30 GPU minutes including startup. Check actual
rank layouts, generated IDs and rollback before any uninstrumented timing.
The compact component study saved 19–22% on its two short fixtures.
Communication, launch costs and the fraction of model time spent in the
reader make the effect on tokens per second uncertain.

## Reproduce the comparison

Use a fresh disposable build directory in a network-isolated MI210 batch.
Bind the verified Mini checkpoint read-only. Use the stock ROCm image,
no network access, private cache directories and the repository's current
MI210 Slurm rules. Obtain both Git objects before the allocation.
Run these commands from a checkout, with `WORK` set to an empty private
directory outside the checkout and `MODEL` set to the mounted checkpoint.

```bash
set -euo pipefail
umask 077
study=e9d03a944053e5ab044d392517ba668ac0534d13
reader=e2194c4ef1eeddc3fccc07097bcf854d80e07125
git archive "$study" | tar -xf - -C "$WORK"
git show "$reader:src/vllm_cdna2/models/inkling2_mini/q8_reader.py" > "$WORK/reader.py"
cd "$WORK"
export VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default
export VLLM_USE_RUST_FRONTEND=0 VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HOME="$WORK/hf" XDG_CACHE_HOME="$WORK/cache"
export TRITON_CACHE_DIR="$WORK/triton" TORCHINDUCTOR_CACHE_DIR="$WORK/inductor"
export VLLM_CACHE_ROOT="$WORK/vllm" RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798416000 MAX_JOBS=2
unset AMDGCN_USE_BUFFER_OPS
PYTHONPATH=src python -m scripts.mini_q8_quality stage . reader.py
python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -q -w dist .
sha256sum dist/*.whl
python -m pip install --no-deps --target site -q dist/*.whl
export PYTHONPATH="$WORK/site:$WORK" PATH="$WORK/site/bin:$PATH"
export ATEN_CPU_CAPABILITY=avx2 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
cat > site/sitecustomize.py <<'PY'
"""Private copy as sitecustomize.py only in the isolated model comparison."""
import os
import sys

args = sys.orig_argv[1:]
if (os.path.basename(sys.argv[0]) == "vllm" or args == ["-m", "vllm.model_executor.models.registry"]
        or "--multiprocessing-fork" in args):
    try:
        import torch
    except Exception as exc:
        raise SystemExit("torch-first bootstrap failed") from exc
    print("Mini torch-first", torch.__version__, flush=True, file=sys.stderr)
PY
vllm --version
python -u -m scripts.mini_q8_quality run "$WORK/evidence" "$MODEL"
```

The two inputs to the staging step are hash-checked. Keep all raw
responses and process logs private. To roll back, remove the opt-in,
discard the disposable build and state, and start with the regular
wheel. No production module in the checkout needs to change.
