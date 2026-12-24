# M2.41 · Two-rank Nano expert reduction

The [original replay](2026-12-19-nano-implementation.md) simulated two
shards. Exercise the existing packed W2 kernel and a real RCCL sum before
loading weights. With E2M1 +1 and E8M0 scales one and two, the first
slot cancels to a small exact residual; rounding each partial to BF16
would erase it. The second slot probes the opposite end of the shard.
Use direct and grouped dispatch with reversed slots and padding.

## Qualification procedure

Follow [GPU access](../../CONTRIBUTING.md#gpu-access) and the current
[roadmap ownership](../../ROADMAP.md#mini-and-mistral-5-ownership). This
is a routine isolated MI210 job: it needs no per-run approval or separate
pre-run review, but it still requires pinned CPU checks, independently
verified wheel and SIF digests, the resource budget and the stop
conditions below. Use one isolated two-MI210 allocation, one task on one
node, four CPUs, 32 GiB host RAM, 15 minutes and no requeue. Never target
MI250 or another partition. Require physical 0,1, matching visibility,
4 GiB free per die and the original Slurm variables. The allocator cap
excludes runtime and communication buffers.

Use [the worker](../../scripts/nano-tp2-parity.sh) as the batch script
from a dedicated clean checkout with arguments `COMMIT SIF SIF_SHA256
WHEEL WHEEL_SHA256`: the full lowercase commit, regular SIF and wheel
files outside Git, and independently computed lowercase SHA-256 digests.
The wheel must be named `vllm_cdna2-*.whl`. The worker checks that the
checkout HEAD is `COMMIT`, that the working tree is clean and that the
spooled worker matches the reviewed revision, so keep Slurm output and
error logs outside the checkout. The worker mounts only the committed
driver and wheel and uses an ephemeral loopback rendezvous in an isolated
network namespace. Require the site to support loopback, Apptainer ROCm
and the two-device assignment. Confirm the scheduler and cgroup CPU,
memory and time budget independently before submission; `MemAvailable`
measures the host only.

The inner launch is shown for reference only; the worker owns it and it
never runs separately. It runs offline in the pinned container with the
exact built wheel installed into `/tmp/site` and with no model mounts:

```sh
export HF_HUB_OFFLINE=1 VLLM_CDNA2_ENABLE=0 VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTHONPATH=/tmp/site
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 /driver.py
```

Require both rank markers for BM 1 and 16 exactly once, exact local and
reduced FP32 values, clean exit and release. Stop on any error, discard
the process group and temporary container, and do not retry
automatically. Review the private Slurm transcript against the claim,
including the opening job, commit and artifact digests and the matching
completion line. A nonzero launcher exit invalidates all four records
even if present. Keep the transcript, artifact digests and build records
outside Git; remove temporary SIF images, sandboxes and rootfs directories
from the run directory after qualification. Retain the tested commit,
job ID, wheel and SIF identities for the #55 handoff.

No controller deployment, `sbatch` command or requeue is part of this
tool. The check is standalone and opt-in: it does not validate vLLM
startup, routing, full-model output, 4K graph replay, engine or serving
behavior, or MI250 performance. No production setting changes.
