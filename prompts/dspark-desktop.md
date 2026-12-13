# Prepare Mini DSpark experiments on the desktop CPU

Work autonomously in the local `vllm-mi250` repository while a separate MI210 campaign is running. Implement and test the tools, run a small real-weight CPU study, and leave a reproducible handoff for the next GPU session. The main question is whether DSpark can improve realistic Mini conversations while preserving greedy outputs and the benefit of cached history.

## Keep the live campaign independent

- Stay offline and CPU-only. Leave the VM, provider, GPU, queues, watchdogs, campaign archives, ledgers and existing evidence untouched. Do not wait for the VM, connect to it, launch hardware jobs, fetch weights, push, publish or merge.
- Inspect Git status and worktrees. Use a dedicated worktree on a fresh `codex/dspark-desktop` branch from the current commit, or resume the worktree for this task. Record the base SHA. Preserve concurrent edits. Read the original checkout's latest `TASKS.md`, `prompts/mi210-diagnostics.md`, `scripts/mi210/long_cache.py`, `cdna2/serve.py` and local evidence where available. Identify relevant uncommitted differences separately and keep the implementation compatible with the committed base.
- Reuse the original checkout's staged inputs and Python environments read-only. Run the new code from your worktree and verify import paths. Use fresh output directories under its ignored `runs/`. Keep logs, checkpoint paths and raw token traces local. Preserve the runtime pins, vendored source, serving defaults, ordinary Mini gates and existing DSpark comparison.

## 1. Start a bounded acceptance study early

Check available RAM, disk and CPU load. Verify the local Mini target and separate 54-tensor MTP using the existing locks. Look for `staging/mini-fcd43a4`, `staging/dspark-mini-mtp`, `staging/dspark-a/site` and `staging/dflash-cpu/Scripts/python.exe`. Check the staged draft source against the selected revision. Use one model process at a time, initially up to four CPU threads. Run the study in the background while doing the remaining work, monitor progress and collect the results.

Extend the short CPU replay in `cdna2/dspark_cpu.py` and `scripts/dspark-greedy.py` through a separate workload manifest. Preserve the original three controls. Start with two distinct short examples each for prose, code, maths, reasoning and tool selection. Use the pinned tokenizer and native chat formatting where applicable. Never execute generated tools. Pilot one case, then aim for two seven-proposal steps per example within the replay length limits. Save each case as it finishes. Record any cases that cannot fit and cover them in the planned GPU suite.

Compare the emulated draft with the independent draft calculation. Verify committed IDs with fresh target-only greedy replay, prioritising each category and any divergence. Report coverage, proposals, accepted prefix lengths, acceptance by position, accepted tokens per step and first mismatches by case and category. Include zero-acceptance cases. Distinguish early stops from errors. Treat these small CPU samples as diagnostic. The CPU target is uncalibrated against MI210 and recomputes the prefix with caching disabled.

## 2. Investigate prefix caching

Trace the local restrictions in `cdna2/speculation.py`, `cdna2/dspark.py` and the launcher through the pinned vLLM 0.35.0 scheduler, hybrid cache managers, shared DFlash/DSpark input preparation and vendored draft KV writes. Identify which restrictions are project policy, upstream limitations or unresolved correctness risks. Cite files and functions.

Check the ordinary Mini result for a 262,144-token history with retention interval 16,384. Establish what must be retained or recomputed for all three target passes and the draft's local and full layers when a prefix is reused. Cover aligned and unaligned branch points, distinct suffixes, partial hits, eviction, reset, chunk boundaries, rejected slots and mixed requests. Build CPU tests with identifiable synthetic rows to detect omissions, stale values and cross-request contamination. Document where a simulation cannot verify live behaviour.

Keep public DSpark caching disabled. If the design is viable, prepare an isolated, opt-in device probe with a cache-off control, exact output checks and evidence of actual cache hits. Otherwise identify the first concrete blocker and the smallest experiment that could resolve it. Avoid a full 256K CPU forward.

## 3. Prepare and rehearse the GPU benchmark

Add a separate diagnostic harness using the existing comparison and dispatch checks. Keep the original two-prompt 1,024/128 benchmark and its positive-acceptance requirement intact. For representative workloads, retain valid zero acceptance separately from missing counters. Support natural stops, tool framing, held-out cases and variable input and output lengths. Pair ordinary and DSpark using identical inputs, builds, settings and stop policies.

Prepare a staged plan for one MI210, Mini TP1, BF16 KV, greedy sampling and seven proposals. Require the current ordinary Mini prerequisites, then cache-off smoke, eager and decode-graph comparisons in order. Verify warmups, recovery, exact IDs, reversed engine order, target FULL replay and live draft execution separately. Keep cached long-context tests separate. Plan concurrency at 1, 2, 4 and 16 with overlap evidence and explicit graph coverage checks. Mark unsupported configurations clearly.

Rehearse locally with fake engines. Prove that mismatched IDs, missing evidence, live eager fallback and incomplete pairs suppress speed claims. Include successful zero-acceptance, natural-stop and mixed-length examples. Ensure dry runs cannot start a server or contact a VM.

## 4. Build and test a break-even calculator

Accept measured paired results and clearly labelled hypothetical inputs. Compare time to first token, decode rate, end-to-end latency, peak HBM and throughput by workload and concurrency. Estimate the generated length needed to recover extra first-token latency, using only tokens after the first for the decode term. Estimate required accepted tokens per step from ordinary token cost and combined draft and verification cost. State assumptions, account for the bonus token and partial final blocks, and handle ties, impossible thresholds and missing data.

Validate the arithmetic with synthetic fixtures and use the historical matched eager pair as a worked example if available. Never combine the old 37.66 tokens/s graph figure with eager DSpark as a paired comparison. Do not extrapolate the 1K latency penalty to 256K.

## Finish locally

Run the CPU and draft CPU tiers, targeted failure tests and a full offline rehearsal. Record exact commands, versions, hashes, results and limitations. If one task is blocked, complete the others. Leave the local code, tests, workload manifest, calculator, evidence and a concise report. Recommend the smallest next GPU experiment, its prerequisites and stop conditions. Separate CPU observations, simulations, historical device results and outstanding hardware questions. Finish without starting the GPU phase.
