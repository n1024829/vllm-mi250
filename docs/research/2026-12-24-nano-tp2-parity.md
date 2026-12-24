# M2.41 · Two-rank Nano expert reduction

The [original replay](2026-12-19-nano-implementation.md) simulated two
shards. Exercise the existing packed W2 kernel and a real RCCL sum before
loading weights. With E2M1 +1 and E8M0 scales one and two, the first
slot cancels to a small exact residual; rounding each partial to BF16
would erase it. The second slot probes the opposite end of the shard.
Use direct and grouped dispatch with reversed slots and padding.

After review, pinned CPU checks, independent wheel and SIF verification
and approval, use one isolated two-MI210 allocation, one task on one node,
four CPUs, 32 GiB host RAM, 15 minutes, no requeue. Require physical 0,1,
matching visibility, 4 GiB free per die and the original Slurm variables.
The allocator cap excludes runtime and communication buffers. In the
offline pinned container with the exact installed wheel and no model mounts:

```sh
OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --max-restarts=0 scripts/nano_tp2_parity.py
```

Require both rank markers for BM 1 and 16 exactly once, exact local and
reduced FP32 values, clean exit and release. Stop on any error, discard
the process group and temporary container. No controller integration.
This does not validate vLLM startup, routing, full-model output, 4K graph
replay or MI250 performance. No production settings change.
