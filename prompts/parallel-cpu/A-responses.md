# A · Diagnose Mini response limits

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-responses`. This task can start immediately.

**Build an offline report that explains why each Mini response passed or failed and what to try next.** The JSON request needed 258 tokens with a 256-token limit. The no-tool request needed 173 with a limit of 128. These two prompts account for three failures per mode because JSON runs with both cache settings.

Read `tests/inkling_helpers/mini_probe.py`, `mini_response.py` and `mini_cases.py` in the same directory, `scripts/mi210/held_out.py`, `cdna2/mini_frames.py` and the [short plan](../mi210-diagnostics.md#short-dspark-plan). Existing checks already validate individual receipts. Reuse them.

1. Implement a CPU-only comparison of the five locked controls, nine thinking-budget variants and the separate headroom, held-out and direct-wording tests. Accept local receipts where available. Produce a redacted table keyed by case, mode, cache setting and intervention. Report unavailable rows explicitly. Never fill missing GPU observations with simulated values.
2. Separate native framing and stop reason, raw and parsed calls, visible text, expected content and prefix agreement. Show the first intervention, reopened thinking blocks, exhaustion and final END/EOS. Distinguish a refusal to call a disabled function from an incorrect direct answer.
3. Use synthetic cases to prove that a longer answer, a changed prompt or a successful budget variant cannot replace a failed original. Cover missing markers, a duplicated variant, reordered cases, changed prefixes, early stop, repeated thinking and zero allowance. Confirm the original fixture and lock files are unchanged.
4. Recommend one response policy to investigate, state what would refute it and say which observations require new generation. Keep the original 256/128 limits and five-control decision intact.

**Own only** `scripts/cpu_responses.py`, `tests/tiers/cpu/test_cpu_responses.py` and `prompts/parallel-cpu/results/A-responses.md`. Run your new tests plus `test_mini_thinking.py`, `test_mini_response.py` and `test_mini_held_out.py` from the CPU tier. Include a working offline CLI example.
