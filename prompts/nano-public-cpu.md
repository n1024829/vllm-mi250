# Investigate Mistral 5 Nano layer-zero parity on a small CPU

Work from https://github.com/n1024829/vllm-mi250 using only public files. Your job is to give the maintainer a concrete way to isolate or fix the first recurrent-state difference on MI210. Spend as many reasoning tokens as useful reading code and checking your argument. Keep machine work tiny. A precise diagnosis with a regression case is valuable even if you cannot run code or push a branch.

## Start from the evidence

Record the full commit SHA you inspect. This brief was prepared against `2c0ae1b79be983bebd61c69fcce2989601abbe4b`. If main has advanced, check relevant changes first and avoid duplicating a fix. Read the Mistral 5 Nano section of `README.md`, the current decision in `TASKS.md` and the opening of `nano/README.md`. Treat older prompts as history. Private `runs/` files and checkpoints are unavailable.

At that revision the pinned CPU replay passed 40/40 decisions. The best GPU run with widened projections passed 39/40, missing JSON token 8. A later kernel matched 768 standalone projection checks yet passed 34/40 full-model checks. Recurrent state differed at layer zero. These are separate observations. The public summary does not establish where the first arithmetic difference occurred, what caused the JSON miss, or whether every tested kernel is in Git.

## Keep execution small

Prefer browsing individual files or a shallow checkout. Use one worker and one numerical thread. Aim for under a minute of local computation in total, excluding reading and reasoning. Use existing dependencies only. No model downloads, inference, builds, full test suites, large sweeps, GPUs, remote machines or paid compute. If PyTorch is absent, use a tiny standard-library example or supply unrun test code and expected outcomes. Label it clearly. Continue the source review either way.

## Answer one question

**Given identical input rows and initial state, where could the CPU and device paths first produce different recurrent memory, and what is the cheapest way to tell why?**

1. Follow one target token from `nano/cdna2_nano/model.py` (`gdp`, `gdp_window`) through `cdna2/mistral5_cpu.py` (`gdp`, `gdp_step`, `decay_logits`), `cdna2/mistral5_launch.py` (`recurrent`) and `cdna2/mistral5_ops.py` (`delta`). Distinguish the normal, serial-projection and widened paths, including `nano/cdna2_nano/stable.py`. Check which code actually executes under each flag. Identify shared helpers that limit the independence of comparisons.
2. Make a compact side-by-side table of operations that can affect memory. Check history and slot selection, convolution and SiLU, casts, normalization, beta and decay, reduction order, the three ordered updates and snapshot writes. Separate operations affecting only the current readout from ones that can change the current state. Check whether each suspect can occur during single-token, depth-zero execution. Cite exact paths and symbols. Rank at most three explanations by evidence and give a falsifying observation for each.
3. Work through the strongest explanation. Give a minimal deterministic fixture with explicit inputs, expected intermediate values or invariants and a negative control. Prefer a test that calls a real repository function. For example, use one head with sparse nonzero entries, nonzero initial memory and non-orthogonal keys so update order matters. Keep the real dimensions where the code requires them. Compare the first differing intermediate and final state separately. Explain any simulated rounding or reduction assumptions. CPU emulation cannot establish the GPU instruction sequence.
4. Check existing coverage in `nano/tests/test_followup.py`, `nano/recurrent_check.py`, `nano/rounding_probe.py` and `nano/trace_compare.py`. Propose only the missing diagnostic or regression. If you can demonstrate a defect, supply a minimal fix and a test that fails before it. Otherwise give an opt-in probe or exact instrumentation diff and the smallest future paired capture that distinguishes the remaining explanations. Specify where to capture, which inputs must match and how to interpret each outcome. Stop comparisons after the first token mismatch. A fingerprint difference alone gives no error magnitude.

Preserve the frozen reference, exact token and stop checks, 0.10 nat bound, two clean passes and rollback requirement. Leave serving defaults, MTP, Mini, release archives and unrelated files alone. Do not claim GPU parity or speed from synthetic examples.

## Return work I can integrate

Lead with your verdict, confidence, base SHA and the first action you recommend. Separate verified observations from hypotheses. Choose one delivery route.

- **Chat or read-only access** — Give a self-contained handoff I can paste into Codex. Include file and function anchors, the proposed edits as a unified diff or precise replacement snippets, a regression case, the exact command to run from the repo root, expected results and what would disprove your conclusion. No inaccessible local paths.
- **Fork with write access** — Work on a focused branch in your own fork. Include the small test or diagnostic with the change. Return the fork URL, branch, commit SHA, changed files and copyable fetch and cherry-pick commands for the maintainer. Keep the original repository untouched. If you cannot publish the fork, return the chat handoff.

Finish with commands actually run and their outcomes, checks left unrun and the single smallest remaining maintainer check. Keep the report concise enough to paste back into a coding session.
