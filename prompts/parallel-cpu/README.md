# Mini CPU work in parallel

**Open one local Codex chat per task.** A–G all start from the same merged code and can proceed independently. Start A–D together if you have four chats. E–G can start immediately too. They have lower priority for the next MI210 session. Run H once, after the branches you want are ready.

| Task | What it will settle offline | Later hardware check |
|---|---|---|
| [A · Response limits](A-responses.md) | Which responses truncate, which violate the tool contract and how to score shorter thinking | Five original controls and nine variants on ordinary Mini |
| [B · Independent reference](B-reference.md) | Whether the score evidence can be traced back to its inputs and what is still missing | Compare a verified independent reference with Mini |
| [C · DSpark](C-dspark.md) | How to tell an intentional zero-proposal call from missing execution evidence | Cache-off smoke, eager and graph after ordinary checks pass |
| [D · Scheduler](D-scheduler.md) | How to judge a reversed-order budget repeat without accepting a partial scan | Repeat 512 → 4,096 → 2,048 → 8,192 |
| [E · Paired prefill](E-prefill.md) | When weight reuse helps and when planning or register costs may outweigh it | Fixed 512-token component screen |
| [F · Decode fusion](F-fusion.md) | Whether the end-to-end comparison can detect a real 5% gain on the current parity build | Fusion A against its own matched control |
| [G · Long context](G-context.md) | How to compare fixed targets when 256K outputs diverge | BF16 retention and fixed-target checks on the selected build |
| [H · Integration](H-integrate.md) | Combine finished branches and verify the offline handoff | No device work in H |

## Copy into separate chats

Each line is a complete launch instruction. Use the project checkout containing these files. For another environment, the linked files contain the full assignments.

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/A-responses.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/B-reference.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/C-dspark.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/D-scheduler.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/E-prefill.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/F-fusion.md.
```

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/G-context.md.
```

### After the chosen branches finish

```text
Read prompts/parallel-cpu/README.md and execute only prompts/parallel-cpu/H-integrate.md. Integrate the completed CPU branches locally and leave main and GitHub unchanged.
```

## Shared instructions for every task

1. **Isolate the work.** Inspect Git status and worktrees before writing. The common base is the local commit that first added this file. Resolve it with `git log -1 --diff-filter=A --format=%H -- prompts/parallel-cpu/README.md` and verify its tree is `d27f1de4fd4f7553bb93a8a361c4b9f6ed16421b` on either local or published history. Record the SHA. Use the branch named in your prompt and a separate worktree from this base. Resume your own existing worktree if compatible. Never reset another checkout. Use the project's normal Codex worktree location. Keep the original checkout available for read-only inputs. Do not use a stale remote branch as the base.
2. **Stay local and CPU-only.** No VM, provider, GPU, live server, queue, network fetch, uploads or tool execution from model output. No changes to serving defaults, runtime pins, plugin sources, model weights, previous evidence, ledgers or acceptance thresholds. Run only the assigned task. A–G must leave shared files such as `TASKS.md`, `scripts/parity-handoff.py`, `cdna2/serve.py` and common test fixtures to H. Report any needed shared edits. Use the named files in your brief for tracked changes.
3. **Use local inputs read-only.** Start Python in your own worktree with its root first on `PYTHONPATH`, then its `tests` directory. Confirm `cdna2.__file__` resolves there. The original checkout has `.venv/Scripts/python.exe` for controller tests and `staging/dflash-cpu/Scripts/python.exe` for optional CPU PyTorch work. Check availability first. Use the local `staging/vllm-0.35.0` and tokenizer files only if needed. The historical MI210 evidence is under `runs/wiline-mi210-20261213T1415Z-dev/` in the original checkout. Prefer its report and redacted summaries. Keep paths, raw IDs, full prompts, private logs and weights out of commits.
4. **Share the desktop.** Use a fresh ignored `runs/` subdirectory in your worktree for outputs, temporary builds and caches. Set `HF_HUB_OFFLINE=1`, `UV_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`. Keep thread pools small. No full-model forwards or duplicate checkpoint copies. Only E needs the optional offline Triton compiler. If a dependency or historical input is missing, finish the synthetic cases, identify the gap and avoid claiming a measured result.
5. **Finish with evidence.** Use deterministic fixtures and include negative tests. Run the focused tests from your worktree with `python -m pytest --tier cpu -q` followed by the specified test paths. Keep optional PyTorch and Triton imports out of controller test collection. Rehearse the new code locally and run `git diff --check`. Record commands, outcomes, evidence limits and the smallest remaining hardware question in your assigned report. Commit your own changes locally on your branch and return its name, SHA, tests and blockers. Do not merge other branches in A–G or push anything. H handles the combined suite and packaging.

The [current plan](../../TASKS.md) and [13 December diagnostics](../mi210-diagnostics.md) define the original controls. Results from CPU simulations, earlier device runs and any future hardware measurements must stay distinct. No task can grant production approval.
