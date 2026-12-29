# M2.42 · Short Nano eager checkpoint diagnostic

> **Historical procedure.** These early commands predate the qualified
> sharding configuration. Use the [ordered row-W2 procedure](2026-12-25-nano-tp2.md)
> and [integrated results](2026-12-26-nano-tp2-integrated.md) for current runs.

After [M2.41](https://github.com/n1024829/vllm-mi250/pull/54) checks the
packed reduction and [R1.21](https://github.com/n1024829/vllm-mi250/pull/51)
qualifies spawned engine startup, compare eager TP2 with the sealed
eight-decision CPU reference. This is a separate opt-in diagnostic.
Do not modify the 4K TP1 candidate, graph guards or sealed controller kits.

## Private CPU preparation

Use a clean checkout and verified installed wheel in the pinned offline
image. On an approved CPU runner with no devices, mount the locked model
at `/models`, the checkout's `tests/fixtures/nano-4k` at `/fixtures` and
only the same model config and Tekken files under `/nano-tokenizer`.
Use read-only mounts. Record the image, wheel and checkout identities.
Write to a fresh private output directory:

```sh
VLLM_TARGET_DEVICE=cpu VLLM_CDNA2_ENABLE=0 python - <<'PY'
from pathlib import Path
from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5_nano import qualification as q
model = Path("/models")
q.check_mount(model)
_, _, identity = q.inputs(Path("/fixtures"), model, verify=True)
save(Path("/private/identity.json"), identity)
PY
sha256sum /private/identity.json
```

Require independently verified digests, identical mounts and unchanged
file identities in the job. No public CI access to weights or receipts.

## Allocated run only

Require independent review of this head and a dedicated launcher, prior
CPU and device gates above, measured host memory fit and separate approval.
One node, two MI210s, one task, four CPUs, at most 128 GiB host RAM and
30 minutes (60 GPU-minutes), no overlap or retries. Require at least
56 GiB free per die before startup. The 0.85 utilization setting is a
planning target, not a hard cap. Vocabulary, attention and recurrent state
remain replicated. Abort if capacity or startup support is uncertain.

Run in a clean offline container with the verified spawn bootstrap and
the original Slurm assignment and masks. Use both physical devices 0,1.
Do not pass CPU overrides or any `VLLM_CDNA2_NANO_*` study variables.
Use a fresh private cache and a unique rendezvous port. Only after
validation of the worker and bindings:

```sh
export VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_NANO=1 VLLM_PLUGINS=vllm_cdna2
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export VLLM_ROCM_USE_AITER=0 VLLM_USE_RUST_FRONTEND=0 VLLM_NO_USAGE_STATS=1
python -m scripts.nano_tp2_eager /private/identity.json "$IDENTITY_SHA256"
```

Before engine startup, independently split expert zero's original W1 rows
and packed W2 columns, including scales, in every routed layer. Compare
the resulting two distinct digests with the loaded worker samples. This
detects swapped or duplicated halves even when shapes match. It samples
one expert per layer and does not replace full checkpoint verification.
Keep all sample digests private.

Require ranks 0 and 1, correct local W1/W2 and scale shapes in every
routed layer, matching rank samples, five locked prompts in forward and reverse order, exact
greedy IDs and finishes and every committed score within 0.10 nat.
Require clean accounting and release. Preserve failures privately.
Repeat with a fresh process under separate approval before any promotion.
Discard the temporary engine and environment to roll back. No speculation,
graph replay, throughput, MI250 or serving qualification follows.
