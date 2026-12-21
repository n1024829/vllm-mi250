# M2.7 · Nano performance screen on one MI210

**Update.** The [MI210 screen](2026-12-20-nano-screen-mi210.md) completed in both launch orders. The combined path advances to 4K qualification under separate approval.

**Local preparation only, 20 December 2026.** The integration branch combines [decode graphs](2026-12-20-nano-decode-graphs.md) at `dfae312`, [prefill](2026-12-20-nano-prefill-4k.md) at `396e2ab` and the [runner](2026-12-20-nano-performance-runner.md) at `7ece9bd` on main `23d00c9`. The [prior eager results](2026-12-20-nano-4k-mi210.md) set context only. Keep serving on Mini.

## Prepared inputs

| Item | SHA256 |
|---|---|
| Transfer ZIP | `5614dc35d147d0b6a43f39078264cd7df589135864757bc0749e66a5e7e548ad` |
| Kit manifest | `56b26d0f040a5e7fa7485915d14b889e845b5d688f2a11f1f144978743800dfb` |
| Wheel | `c3dd607c7a0d7688f653bb5f5b15ec0db6d30d9aec9abe49e9dcf369ed4fb72b` |
| Stock image | `6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` |
| Extended reference | `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317` |

Use the 619,929-byte integration archive with its matching standalone controller, preflight helper and kit. Keep checkpoints, private paths and raw evidence outside Git. Each rebuild needs fresh checksums. The [original guide](2026-12-20-nano-4k.md) describes the checkpoint and read-only tokenizer mounts. Its earlier ZIP, launcher checksum, default queue and rental budget do not apply here.

The integrated wheel passed lint, formatting, build, artifact and bare import checks, 642 CPU, 446 draft CPU and 255 pinned runtime CPU tests. These include CPU routing across all four modes, cache and slot reuse, cancellation, interpreter arithmetic, offline gfx90a compilation and rejection of partial replay or prefill. Static checks verified the pinned vLLM 0.35.0 source tree and bindings. Local hash checks cover all eight Nano files and eleven required Mini files. The separate Mini draft is absent and unnecessary for this campaign.

Both bundled offline preflights passed in the disconnected stock image. Nano reported both candidate declarations, verified the checkpoint and references and exercised the 4K completion and chat renderers. Mini verified its checkpoint and both CLI budgets. The stock ROCm image warned about an unavailable CPU extension during CPU-only startup. No GPU kernel or live server ran. A separate throwaway source build with a comment in `prefill.py` passed the repair comparison with exactly that single changed module.

## Admission and timing

Obtain fresh approval for a single 120-minute paid ceiling, the optional Mini job and one reviewed replacement including a possible narrower diagnostic. Arrange independent shutdown and active monitoring. The controller does not start or stop a VM. If a provider cutoff is unavailable, resolve the fallback and its billing risk with the operator before starting. Count boot, staging and cleanup from the start of billing.

Verify the retained host, fresh evidence directory, stock digest, mounts, checkpoint inventory and free space using the bundled `nano-prestage.py --host` procedure. A stopped disk has not been inspected. A cache miss can consume the budget. Stop early if the desired campaign cannot fit. The controller reserves 440 seconds and admits the matrix with at least 98 work minutes remaining. With the full 120-minute cutoff that leaves at most 14 minutes 40 seconds for startup. Use the earlier deadline if the shutdown safeguard requires it.

After approval use the [session procedure](2026-12-20-nano-performance-runner.md) with **`--campaign screen-all`** and, only if approved, `--mini-boundaries`. Omitting the campaign selects the legacy queue. Keep BF16 TP1, two slots, 512 scheduled tokens, 4,096 total tokens per request, eager host, prefix cache off and no speculation.

| Order | Fresh engines |
|---|---|
| 1 | eager → graph → prefill → combined |
| 2 | combined → prefill → graph → eager |

Budget 83–109 minutes for verification and eight workers before startup and shutdown. Simulations with three minutes startup, four minutes verification and 10 or 13 minutes per worker left 33 or 9 minutes respectively. The slower example has only 100 seconds beyond the reserve. Neither simulation predicts device performance. A slowdown can prevent the final control. Do not extend the deadline.

A second estimate uses the two retained eager receipts. Subtract trace, the second extended pass, isolation, text and the 4K boundary from each worker total. Add three times the two-prompt prefill check as a proxy for six timed suffixes. This gives 746 and 629 seconds per engine. Four of each plus the previous 172-second verification would take **94.5 work minutes**, leaving 15.1 minutes after three minutes of startup and the reserve. New compilation, capture and device contention can change this. The earlier workers ended with 4.35 GiB of device memory free. Watch free memory as well as peak PyTorch allocation when the graph is resident.

## Acceptance

- Require exact greedy IDs and stops and at most 0.10 nat absolute error per decision against the original 40 and extended 320 decisions. Verify both eight-token continuations from the longer prefixes before timing. Require repeatable per-mode digests across fresh launches.
- For each of three warm trials on each input require the expected counter deltas. The graph handles all 63 or 7 decode steps. The 62- and 63-token suffix prompts trigger 32 recurrent and 8 sparse prefill calls when enabled. The original 6- and 7-token prompts stay on the short path. Disabled counters must stay flat. Reject capture during warm timing.
- Report both orders separately, with medians and min–max for TTFT, effective prompt rate, warm decode rate and total latency. Record load, capture time and peak allocation separately. Compare like prompts to their own eager control. Require a gain on both relevant prompts in both orders before claiming success. Record any regressions.
- Screening cannot establish 4K latency or qualify a deployment. The suffix probes exercise the new kernels on short prefixes. A subsequent separately approved qualification must exercise 4,088 + 8, concurrent requests, HTTP, 4,097 rejection, recovery and clean restarts. The graph now warms its short bucket again after the 4K qualification case. Long-context quality, sustained load, memory headroom, MTP and deployment rollback remain open.

## Failure and rollback

Only an explicit Nano rejection opens the repair path. While awaiting review, run at most one approved 20-minute Mini boundary job at 511/512/513 and 767/768/769 with budgets 512 and 1,024. Both command lines pass the pinned parser. Check client timings and unambiguous queue and prefill metric deltas. There is no DSpark job. The controller checks once more for an approved fix on Mini exit and does not wait idle.

Use the [event-bound repair procedure](2026-12-20-nano-4k.md). The implementation allowlist now includes the three new graph and prefill modules. The controller, launcher, reference, locks, profile and acceptance code remain fixed. With at least 98 work minutes retry the whole matrix. With 48 to under 98 work minutes run a fresh paired diagnostic of the rejected mode against eager, choosing graph if the control failed. Retain the original rejection. A diagnostic cannot complete the matrix. Simulations covered graph, prefill and combined rejection, Mini, replacement verification and both diagnostic orders. With less time, no approved repair, an infrastructure failure or a second rejection, stop.

On every exit collect private evidence, stop the rental immediately and verify provider shutdown. Leave both optimisation flags and the Nano profile disabled. If testing a routed environment later, restore the approved Mini image and route and verify health and a known completion before traffic.
