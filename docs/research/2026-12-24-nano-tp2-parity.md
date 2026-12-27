# M2.41 · Two-rank Nano expert reduction

The [original replay](2026-12-19-nano-implementation.md) simulated two
shards. Exercise the existing packed W2 kernel and a real RCCL sum before
loading weights. With E2M1 +1 and E8M0 scales one and two, the first
slot cancels to a small exact residual; rounding each partial to BF16
would erase it. The second slot probes the opposite end of the shard.
Use direct and grouped dispatch with reversed slots and padding.

## Qualification procedure

Follow [GPU access](../../CONTRIBUTING.md#gpu-access) and the current
[contributing rules](../../CONTRIBUTING.md#milestones-issues-and-prs). This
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

## MI210 qualification · 24 December 2026

The standalone two-rank packed W2 diagnostic passed on two MI210 dies.
Tested commit `b3d383cbd029112c3b931b7eef73413bd4defac3` (on current main
`99017ed6d89e2ab3f6fa2079b5076c226d942abf`), pinned SIF SHA-256
`394fdd95065fd03353e67820444dbfc1662a6a2706f39df1bc15ed5c10709dae`, and
built wheel SHA-256
`51fc6fefc66356c176e8ad0d27ee5a79b858f5f114ffb086b5088cb2a23c1136`.

Slurm job `12181` on MI210 node `electra019`, `COMPLETED 0:0`, elapsed
1m30s, four CPUs and two allocated MI210 dies. The transcript contains
exactly one marker for each of `rank=0 BM=1`, `rank=1 BM=1`, `rank=0
BM=16` and `rank=1 BM=16`, the matching opening commit/artifact line,
and the completion line. Both ranks matched the exact local FP32 W2
values and the exact reduced FP32 cancellation values for both
dispatches, then exited cleanly with no residual process or allocation.

Two earlier submissions failed before the diagnostic ran and are not
counted as results: job `12175` failed with exit `127:0` because
Apptainer was not on the Slurm job `PATH`; job `12176` timed out after
15m17s during Apptainer SIF conversion because Slurm inherited the
shared-home `TMPDIR`. Re-submitting with Apptainer on `PATH` and
`TMPDIR=/tmp` plus `APPTAINER_TMPDIR=/tmp` produced job `12181`. Raw
logs, build records and artifact digests remain in the private run
directory outside Git. This tests only the standalone synthetic packed
W2 kernel and real RCCL FP32 sum; it makes no full-model, engine,
routing, 4K replay, serving-default or MI250 claim. The tested commit,
job ID and artifact digests are ready to hand to #55.
