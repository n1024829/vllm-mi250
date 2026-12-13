# G · Design the 256K fixed-target comparison

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-context`. This task can start immediately. It needs no live scores from B or budget selection from D.

**Make it possible to tell a cache reuse problem from different generation paths.** Both [BF16 builds](../mi210-diagnostics.md#bounded-prefill) answered four lookups correctly, yet every one of the 18 generated sequences differed. Directly comparing log probabilities after the generated prefixes diverge can be misleading.

Read `scripts/mi210/long_cache.py`, `cdna2/mini_chat.py`, `cdna2/serve.py`, `tests/tiers/cpu/test_long_cache.py` and the previous redacted long-context summaries where available.

1. Prepare a dry manifest and CPU verifier for a common history, distinct suffixes and a short predetermined continuation. Bind the exact input digest, prefix, target token, absolute position, build, scheduler budget, cache settings and score definition. Compare cold versus reused history within one build before comparing measured versus parity. Require identical teacher-forced prefixes for a score comparison. Report the first mismatch without guessing its cause.
2. Distinguish the historical 262,144 + 512 + 256 diagnostic from the optional 262,144 + 8,192 chat profile. Model 64-token alignment and interval 16,384. Reproduce cold, fresh suffix, exact repeat and reset accounting on synthetic fixtures. Explain the historical 262,592 repeat hit. Do not assume that every real chat will have that hit count.
3. Use compact synthetic input data to test a changed prefix, target shift, wrong cache hit, missing score, non-finite value, reset failure and identical final answers with divergent generated IDs. Reject a 512 budget for a new 256K diagnostic. Accept a tested budget above 512 as an input without choosing D’s winner. Exercise existing validation code without calling a server.
4. Report what the old evidence can establish and the smallest additional score capture needed on device. Keep edits between checkpoints, speculative caching and 1M work paused. Do not run a 256K CPU forward.

**Own only** `scripts/cpu_context.py`, `tests/tiers/cpu/test_cpu_context.py` and `prompts/parallel-cpu/results/G-context.md`. Run your new tests plus `tests/tiers/cpu/test_long_cache.py`. Include a dry invocation, a redacted comparison and an example refusal.
