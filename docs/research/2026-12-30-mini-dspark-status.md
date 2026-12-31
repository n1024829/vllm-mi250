# Inkling 2 Mini DSpark status and handoff · 30 December 2026

**No production qualification is claimed.** Issue #84 was halted and closed as
too large in scope, and PR #85 was closed unmerged. The tested work is preserved
on parked branches for focused follow-up issues under the refactored milestones:

- [Inkling 2 Mini - production baseline](https://github.com/n1024829/vllm-mi250/milestone/1):
  256K context and TP2 on the shared profile, with 4K performance targets.
- [Inkling 2 Mini - production targets](https://github.com/n1024829/vllm-mi250/milestone/10):
  1M context and TP4, with full-context performance targets.

The old 512K context, TP8, TP4×DP2 and native DP2 scope was dropped from these
milestones. No serving default or `configs/` file was changed.

## Device evidence

- **MI250 inventory passed.** Slurm job `12819` completed `0:0` in 13m20s on
  `electra018` from commit `4101743` artifacts (source
  `35cc486b74ae5c5ac9a73477dcedea17825add897b9e84d72c6f4a0ea0ffc6ce`, SIF
  `1bc94f9c5eba70e64fe6016bbe781284ded6c196cb0b5969e5d648b448df1210`, wheel
  `7c335441b26df1c54583d7d35107610cb0aa9af8379dd1464a70704d5e07ef5f`). Offline
  review from the exact attempt worktree returned `inventory-qualified` with no
  failures. The evidence manifest covered 198 files; raw evidence and hashes are
  preserved in the private run record.
- **Topology.** 8/8 gfx90a dies, 28/28 enabled xGMI edges, NUMA nodes
  `2/2/2/2/6/6/6/6`, package pairing from `sysfs:serial_number`:

| Package | Dies | BDFs |
|---|---|---|
| `package0` | 0, 1 | `0000:29:00.0`, `0000:2c:00.0` |
| `package1` | 2, 3 | `0000:2f:00.0`, `0000:32:00.0` |
| `package2` | 4, 5 | `0000:ad:00.0`, `0000:b0:00.0` |
| `package3` | 6, 7 | `0000:b3:00.0`, `0000:b6:00.0` |

  ROCr indices 0..7 map to KFD nodes 8..15, `card1..card8`, and render minors
  128..135. The non-AMD AST display `card0` (`0000:6b:00.0`) is filtered from
  the GPU BDF join. Optional `lspci`, `rocm-smi` and ROCm version files were
  unavailable and warned; the accounting summary lives outside the evidence
  manifest. Inventory made no model, serving, capacity or performance claim.
- **MI210 TP1 validation only.** Slurm job `12344` completed `0:0` in 9m16s on
  `electra019` from commit `55ec1f8` (source `4aab8db3...`, SIF `de55fc3c...`,
  wheel `e04b3f78...`). Direct 4K greedy Mini DSpark C1/C4, TP1 layout/counts,
  FULL graph widths and teacher consistency passed. This is TP1 MI210
  regression evidence only, not MI250, TP2/TP4/TP8, long-context, probabilistic
  serving or performance qualification.

### Failed attempts and halted queue

All of these are preserved failed/non-result attempts, not evidence of a
qualified path:

| Job | Attempt | Failure | Branch fix |
|---|---|---|---|
| `12423` | inventory | sbatch invocation omitted the gate argument | queue corrected |
| `12793` | inventory | wrapper heredoc pipeline swallowed the `tee` line | `8c69b39` |
| `12798` | inventory | Apptainer SIF extraction filled compute-node `/tmp` | `ad65aaf` |
| `12806` | inventory | AST DRM display card was joined against KFD GPU BDFs | `4101743` |
| `12820` | TP2 gate | worker KFD snapshot hit EPERM on hidden GPU nodes under ROCr visibility | `2c3a537` |

Pending MBayes jobs `12838` inventory, `12839` TP2, `12840` TP4 and `12841` TP8
were cancelled before execution when #84 was halted. Other-user MI210 jobs were
untouched. There is no TP2/TP4/TP8, 256K/512K/1M, probabilistic or performance
device result from this workstream.

## Preserved branches and starting points

- **`origin/dev/mini-dspark-mi250`** is parked at `72c1168`. It is based on the
  older main commit `cd84468` and must not be merged wholesale. Useful groups:
  - TP admission, profiles and TP2/TP4/TP8 contracts: `cec378b`, `439f1b9`,
    `74d0523`, `fc20ede`.
  - MI250 inventory, TP gates and fixes: `bda174c`, `298a95c`, `a28ee7c`,
    `55ec1f8`, `8c69b39`, `ad65aaf`, `4101743`, `847b0cd`, `2c3a537`.
  - Long-context helpers, runner and reviewer: `297ee34`, `69b0e97`, `b6750c8`.
  - Queue/evidence notes and documentation: `b2bb04a`, `28ed819`, `53944c6`,
    `15ad8ac`, `12ec57c`, `8086171`, `2ec4cd1`, `72c1168`.
- **`origin/dev/pr84-phase2-runner`** is preserved at `f838b66`; its two commits
  were cherry-picked onto `dev/mini-dspark-mi250` as `69b0e97` and `b6750c8`.
- Future issues start from current `main` and port only their named scope from
  these parked branches, preserving the exact CPU tests, evidence notes and
  failure records.

## Child issues

Baseline milestone:

- #326 Record current status and handoff (this docs-only outcome).
- #327 Add 256K shared-profile TP2 DSpark admission and long-context contract —
  port from `cec378b`, `439f1b9`, `74d0523`, `fc20ede`; only 256K/TP2 shared
  scope.
- #328 Qualify MI250 TP2 placement and worker gate — port inventory/TP gate and
  fixes `bda174c`, `298a95c`, `a28ee7c`, `55ec1f8`, `8c69b39`, `ad65aaf`,
  `4101743`, `847b0cd`, `2c3a537`; MI250 hardware blocked.
- #329 Qualify probabilistic DSpark serving through 256K — start from
  `cec378b`, `298a95c`, `55ec1f8`, `74d0523` and the M1.5 evidence; resolve or
  explicitly waive the first-token gate.
- #330 Tune 256K shared-profile TP2 serving to baseline targets — start from
  `439f1b9`, `297ee34`, `74d0523`, `69b0e97`, `b6750c8`; measure the 4K
  targets (>1.3x DSpark, >50 C1, >80 C2 aggregate) and 256K prefill/capacity.
- #331 Publish 256K shared-profile TP2 deployment config and docs.
- #316 remains in this milestone.

Targets milestone:

- #332 Add 1M context TP2/TP4 profiles, runner and capacity contracts — start
  from `297ee34`, `74d0523`, `69b0e97`, `b6750c8` and the worker/review fixes;
  omit 512K/TP8.
- #333 Enable and qualify TP4 Mini DSpark — start from `cec378b`, `298a95c`,
  `a28ee7c`, `55ec1f8`, `74d0523`, `2c3a537`; TP4 only, MI250 qualification
  blocked on hardware.
- #334 Meet 1M TP2/TP4 capacity, prefill and full-context DSpark targets —
  >1.5x DSpark, >50 C1, >80 C2 aggregate at full 1M context, cold prefill
  <=720s, no cancellation/preemption.
- #335 Publish 1M TP2 and TP4 deployment configs and docs.

#84 and #85 are closed with pointers to this handoff. No unqualified runtime
code, config or serving default was merged.
