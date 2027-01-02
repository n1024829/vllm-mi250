# Mini chat effort checks, 2 January 2027

Run `python -m tests.helpers.mini_effort` in the pinned vLLM 0.35.0
runtime with the locked Mini checkpoint available read-only at `/model`.
The probe uses the installed chat request model, Inkling 2 renderer and
checkpoint tokenizer. It never submits a request or executes a tool.

## CPU results

All 32 combinations of the four original tool choices and eight effort
settings rendered the expected directive. The probe reads the leading
system frames and compares the full prompt IDs. An effort-like string in a
user message cannot satisfy the check.

| Request effort | Rendered value |
|---|---:|
| Omitted | 0.9 |
| none | 0 |
| minimal | 0.1 |
| low | 0.2 |
| medium | 0.7 |
| high | 0.9 |
| xhigh | 0.99 |
| max | 0.99 |

The six original controls matched both request and rendered prompt
hashes in [the locked fixtures](../../tests/helpers/mini_locks.json).
These lengths include chat formatting.

| Request | Input tokens | Output limit |
|---|---:|---:|
| Recall, low | 1710 | 256 |
| Recall, none | 1708 | 256 |
| Tool disabled, low | 26 | 128 |
| Tool auto, low | 118 | 128 |
| Tool required, low | 114 | 128 |
| Tool named, low | 121 | 128 |

The 119 pinned renderer and effort tests also cover invalid effort,
duplicate directives, stale IDs and changed tool choices. Another 29 CPU
reasoning and recall checks passed. These are input checks. Zero rendered
effort does not guarantee zero reasoning tokens.

## Live comparison still required

Keep [the original failures](2026-12-17-readiness.md) and budgets. Run
the installed Mini 4K model tests for tool choice, JSON and recall with
cache off and on. The tool-choice test records requested and effective
effort, prompt length and hash alongside the existing response checks.
A stale or missing HTTP prompt fails the check. Keep traces private.
Retain the original low-effort JSON budget of 128 and recall limit of
256. Separate changed effort, longer budgets and tool-only turns in
reports. Never credit those as repairs of an original failure.

The shared #484 suite is still needed for live target-only and official
DSpark coverage, streaming, inert results, cancellation, recovery,
concurrent and longer profiles, latency and per-effort quality. TP2
sampler evidence stays with #329. No deployment or parser changes.
Rollback by running the original model tests on the base revision.
