# Fix Inkling 2 Mini and DSpark before the next MI210 rental

Work autonomously through implementation, regression testing, packaging and a local rehearsal. Finish with a decision on readiness for device testing and a copyable prompt for the next GPU session.

**This is an offline task.** Do not start, contact, schedule or modify a VM, spend money, create credentials, publish results, commit or push. Never execute generated tool calls. Keep Ergo, Tiny Ergo, Inkling 2 Small, DFlash2, multi-GPU and long-context work parked. Preserve all concurrent edits, previous bundles and evidence. Leave serving defaults unchanged.

## Establish the baseline

Read `prompts/mi210-next.md`, `prompts/mi210-parity.md`, the Mini parity section of `TESTING.md` and the private report and commands in `runs/wiline-mi210-20261213T0808Z-parity/`. Start from `789569f` and check for later relevant fixes before editing. Use a clean export plus an explicit diff of only the intended changes. Record the base commit, diff digest and resulting source hashes. Do not package the active working directory.

Reproduce both failures before fixing them. Use the previous run's `guard.py`, `guard.json`, `bounded-raw.patch`, `history.py` and `historical.json` as evidence. Some scripts assert the old failures and site hashes. Write fresh regression tests that import the actual rebuilt implementation. Keep historical evidence immutable.

## 1. Bound attention memory without changing the arithmetic

Fix the raw attention path in the optional `mini-parity` build. The required case `test_inkling2_rel_attention[1-False-48-8-16-None-prefill]` needs 1,091,971,584 bytes of partials, exceeding the 1 GiB guard. Keep the guard, original test geometry, reference tolerances and bitwise checks.

- Review the proposed split across whole KV-head groups. Integrate a bounded solution into the maintained patch and build process, including `cdna2/data/mini-parity.patch` and the backend lock. Leave the measured control, vendored source, gated serving path and draft arithmetic unchanged.
- Preserve grouped-query mapping, head order, packed K/V strides, bias, FP32 output and log-sum-exp, padding and empty requests. Bound temporary allocations and avoid unnecessary copies. Confirm that an indivisible oversized group still fails safely.
- Exercise all 13 raw launcher shapes, the actual failing dimensions with metadata, just-below/at/above-limit cases, odd KV groups and normal calls. Compare grouped and whole execution bitwise on affordable inputs. Report calculated peak scratch including temporary output separately from measured HBM. Retain the original full-size GPU regression.

## 2. Resolve the named-tool finish reason

Trace the pinned vLLM 0.35.0 request parser and `resolve_finish_reason` through the serving response, `tests/inkling_helpers/inkling_api_contract.py`, model tests, evidence readers and supervisor. Determine whether the project promises a stricter external contract than native vLLM.

For the native contract, expect `stop` only for a correctly completed forced named call with the expected function and arguments. Require `tool_calls` for actual automatic and required calls. With `none`, require no call, normal completion and a visible answer. Preserve any documented stricter client contract with an explicit, separately tested compatibility adapter if needed. Record the raw finish reason and the contract used. Keep the historical verdict intact.

Do not accept either finish reason indiscriminately, rewrite captured evidence or classify a length cutoff as success. Test all four choices, raw and parsed agreement, EOS, truncation, malformed arguments, missing, duplicate and wrong calls, and reasoning leakage. Include streaming where supported. Check a known-good named frame against the pinned resolver and the real validator together.

## 3. Investigate recall, no-tool truncation and numerical parity

- Preserve all 11 original low-effort cases, including the unchanged 1,710-input/256-output recall fixture and its hashes. Preserve the original 128-token no-tool request. Investigate token framing, reasoning termination, repetition, parser state and visible output. Fix any demonstrable implementation bug. Keep the 512-token no-tool control, changed effort and alternate recall budgets diagnostic only.
- Prepare minimal redacted diagnostics for unresolved failures. A longer budget previously rescued no-tool but recall still exhausted 2,386 outputs. Avoid repeating expensive controls without a new hypothesis. Preserve raw data privately and never expose reasoning text in exports.
- Repeat the fixed-input CPU checks at positions 2, 5 and 6, including layer 0 attention and layer 5 convolution history. Test 832/833 keys, 13/17 splits, both page sizes, 144 teacher rows, eight-query verification, shuffled KV pages, both batch orders and the 2,049-key mixed tail. Keep the 512-token chunk probe and all twelve live planner transitions in the device plan.
- Preserve all 16 greedy, streamed and teacher winners, score gaps strictly below 0.02 and isolation gaps strictly below 0.10. Do not claim device parity from CPU interpretation. Keep production qualification open without independent calibrated scores.

## 4. Rebuild and rehearse the complete handoff

1. Run the scoped controller and Torch tests plus new regressions. Verify local Mini hashes, the separate 54-tensor MTP, both sites against pinned vLLM, Triton CPU interpretation and offline gfx90a compilation. Report unavailable checks honestly.
2. Build fresh measured and candidate sites from the same source snapshot. Verify only target attention differs in the backend. Produce a newly named archive and SHA-256 sidecar. On a clean extraction run `sha256sum -c SHA256SUMS` and `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 scripts/parity-handoff.py verify` before writing anything there. Require exactly 17 jobs, `execution_authorized=false` and no parked workloads. Update the next-run instructions to identify the new bundle unambiguously.
3. Run `python3 scripts/dspark-rehearse.py --method dspark "$fresh_output"` with fresh output outside the extraction. Require only ordinary and DSpark arms, seven proposals, cache off, two prompts in reversed engine order, three warmups and five timed requests per full start with 1,024 input and 128 output tokens each. Verify recovery, both slot orders, exact IDs, a positive total accepted count, counters for all seven positions and unchanged eager evidence. Check live draft phases separately from FULL target replay. Inject failures and verify they block speed claims.
4. Audit the previous supervisor, gates and exporter against the rebuilt plan. Remove stale hash and test-inventory assumptions. Rehearse registration, real receipt formats, wrong or missing workers, failed/skipped/incomplete JUnit, timeout, reconnect, duplicate launch, deadline refusal, lost protection, labelled cleanup, transfer limits and redacted archive verification. Confirm an ordinary failure blocks DSpark and throughput while independent diagnostics can finish. Keep credentials, identifiers, prompts, unrestricted traces, raw tensors and weights out of exports.

## Deliverables

Leave scoped source changes, regression tests, reproducible commands, a verified replacement bundle and a private report with pass/fail/blocked counts, remaining risks and evidence paths. Distinguish readiness for a diagnostic GPU run from eligibility for DSpark benchmarks and production qualification.

Provide a short next-session prompt naming the verified source and archive. Keep the one-MI210, TP1, BF16 KV, 4,096-context and offline-container settings. Carry forward the rental controls in `prompts/mi210-next.md`. State what is still needed for fresh authorisation, an absolute UTC deadline and independently verified graceful provider shutdown. Never reuse the expired exception or infer permission from the project balance. Stop here without launching GPU work.
