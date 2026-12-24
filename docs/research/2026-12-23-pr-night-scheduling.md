# R1.10 · Draft scheduling on CDNA 2 · 23 December 2026

The [controller revision](https://github.com/n1024829/vllm-mi250/commit/3fce37c33492a80986f53c3c413bf134fd349de5) started a single job at a time across the MI210 and MI250 partitions. Slurm reported one MI210 node with one GPU, another with two and one MI250 node with eight. The login process was restricted to one allowed CPU. Scheduling previews accepted requests for one and two GPUs. See the [operator guide](../guides/pr-night.md) for commands and rollback.

The first queue pass submitted nothing. The reviewer accepted historical Nano results from a wheel built at `90a5265`. The [updated code](https://github.com/n1024829/vllm-mi250/compare/90a5265...8b616b54c5eacdcebf2d50814c02743f7d8aea6f) changed graph replay accounting and the diagnostic runner. A targeted second campaign requested new evidence on [draft #2](https://github.com/n1024829/vllm-mi250/pull/2) at `8b616b54c5eacdcebf2d50814c02743f7d8aea6f`.

| Synthetic probe | Slurm job and build digests | Hardware | Result |
| --- | --- | --- | --- |
| Graph | [11933](https://github.com/n1024829/vllm-mi250/pull/2#issuecomment-7984141745) | One MI210 | Completed, exit `0:0` |
| Prefill | [11934](https://github.com/n1024829/vllm-mi250/pull/2#issuecomment-7984243186) | One MI210 | Completed, exit `0:0` |

Both jobs reported one visible gfx90a device and matching worker markers. The worker used the pinned runtime, an isolated wheel build, default profile and disabled plugin activation. Each job had a 15-minute limit. The results cover synthetic checks only. They do not establish performance, full-model parity or sustained serving. The temporary container and caches are discarded on exit.

## Follow-up and acceptance

The follow-up adds current-commit pass summaries, direct probe selection, the independent Mini sampler checks and an MI210 restriction for the full GPU suite because its registration test asserts the device name. Pinned Linux validation passed Ruff, Bash syntax, the wheel build and 804 CPU, 463 draft CPU and 269 runtime CPU tests. The CPU tier includes 44 controller tests.

Allow 15 minutes each for the independent sampler check and a relevant Mini two-rank check, plus queue time. Require matching job accounting and markers, exactly one or two visible gfx90a devices respectively and successful completion of the requested tests. Verify publication only after an actual reproduced failure passes serial validation and the head check. Require a same-partition retry. Keep the PR in draft while these paths remain unverified.

To roll back, stop the campaign and verify the job has left the queue. Restore controller and worker together. The earlier GPU-only configuration also needs the launcher, review policy and `gpu-only` marker. Keep job data outside Git.
