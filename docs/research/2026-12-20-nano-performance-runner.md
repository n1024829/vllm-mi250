# M2.6 · Nano target performance rehearsal · 20 December 2026

**CPU rehearsal only.** The shortest useful experiment is a 60-minute paired screen of one available candidate. Prefer graph first because the [short diagnostic](2026-12-19-nano-ordered-mi210.md) suggests a large opportunity and has no corrected 4K evidence. Allow 120 minutes to screen the complete matrix or qualify one selected build with margin. Keep production on Mini.

## What the previous run cost

The [20 December MI210 results](2026-12-20-nano-4k-mi210.md) cover roughly 115 minutes of a 150-minute window. The first three builds failed the English score gate at decisions 39, 26 and 47. The first two were the original and one replacement under supervision. Two later builds ran independently. Only the fourth passed target and HTTP. MTP never ran. Neither a previous pass nor a repair diagnostic counts toward this campaign.

The following audit uses elapsed seconds from the retained stage records. Direct totals include startup and teardown. The load, extended and timing columns are components of those totals.

| Attempt | Verify | Direct total | Load | Two extended passes | Timing |
|---|---:|---:|---:|---:|---:|
| Staged | 274 | 491 | 351 | failed first | — |
| First repair | 189 | 468 | 306 | failed first | — |
| Second repair | 182 | 439 | 280 | failed first | — |
| Final A1 | 172 | 1,037 | 353 | 250 | 151 |
| Final A2 | shared | 930 | 249 | 256 | 167 |

HTTP cost 404 seconds between A1 and A2. The final sequence alone took 42.4 minutes. The 4,088 + 8 request took 137 seconds with 135 seconds to first token, about 30 input tokens/s. The mixed restart took 170 seconds. Peak allocation reached 54.16 GiB. English decode medians fell from 2.812 (2.803–2.822) to 2.514 (2.379–2.705) tokens/s, code from 2.744 (2.731–2.766) to 2.403 (2.359–2.696). The cause is unknown. A single launch order could easily mislead.

Mini previously lacked the separate draft. Default passed, untuned failed two teacher comparisons. The one-way 512 then 256 budget study found a 278–299 ms increase at 769 only with the smaller budget. It measured client times and cannot establish a scheduler cause.

## Time and selection

Assume a staged MI210, cached pinned image, 3–5 minutes for one first hash, 10–13 minutes per screen engine or 16–18 minutes per full engine, and 7–10 minutes for HTTP. Screen estimates remove one extended pass, trace, isolation, text and 4K, and add six suffix trials. No speedup is assumed. The clock starts at the approved cutoff calculation, including any startup already spent. Withhold five minutes for shutdown plus 140 seconds for cleanup. Admission floors below are remaining **work** minutes. A floor cannot guarantee completion.

| Approved minutes | Selection | Work floor | What fits |
|---|---|---:|---|
| 60 | `screen-graph`, `screen-prefill` or `screen-combined` | 48 | Four launches and one verification, roughly 43–57 minutes. Tight at the slow end. No HTTP or qualification. |
| 90 | `qualify-graph`, `qualify-prefill` or `qualify-combined` | 80 | Four full engines and one HTTP, roughly 74–87 minutes. Start only with a warm host and little startup delay. A slowdown can lose the final control. |
| 120 | `screen-all` | 98 | Eight launches, roughly 83–109 minutes. Alternatively qualify one selection with margin. No promise of both campaigns or a full repair. |

Use separate approvals for separate campaigns. For a required qualification prefer 120 minutes over the tight 90-minute plan. Defer speculation and TP2. Never fill unused time by starting an unapproved second run.

## Local verification

Ruff 0.14.10 lint and formatting, Bash syntax, offline wheel and sdist checks, bare imports and reference verification passed. The installed wheel passed 622 CPU, 423 draft CPU and 237 runtime CPU tests inside the disconnected pinned project image without device access. The standalone rehearsal wheel SHA256 was `6435752e6ec1f7c2f9a54f92e3b334df20f3d8714f63d5875491ffbb1a2074f1`. Synthetic workers exercised dispatch, changed references, rejection, missing results, crashes, timeout cleanup, approved replacement and recovery. Rebuild and verify the integrated kit independently.

## Compatibility review

The updated standalone wheel passed 630 CPU, 423 draft CPU and 237 pinned runtime CPU tests, with both candidates correctly unavailable. Wheel SHA256 `6d65d0576fb4da0b0b51e123a86041472ec1fa2f82171b925e8ee97430cc3ef4`. A separate temporary build used the candidate sources and tests from both PR heads and detected both flags. That build passed 630 CPU, 442 draft CPU and 250 pinned runtime CPU tests. Neither test build includes any GPU pass.

The original runner could reject a valid graph qualification after the 4K request evicted the short graph. It also accepted a partially optimized trial if the phase counters increased. The revised runner incorporates the relevant [M2.7 fixes](https://github.com/n1024829/vllm-mi250/commit/03a6a15) and adds an exact dispatch check for the isolated 4K request. It measures capture during suffix and boundary requests and verifies a fresh short English completion after the long request, outside warm timing.

The contracts below apply to [M2.4](https://github.com/n1024829/vllm-mi250/pull/8) at `dfae312` and [M2.5](https://github.com/n1024829/vllm-mi250/pull/9) at `396e2ab`. Disabled paths must stay at zero. Check each warm trial live and again when reading its evidence.

| Request | Graph body replays when enabled | Optimized prefill calls when enabled |
|---|---:|---:|
| 6 or 7 in, 64 out | 63 | 0 |
| 62 or 63 in, 8 out | 7 | 40 |
| 4,088 in, 8 out, isolated after short requests | 6 | 320 |

The first token comes from prefill. A cold 4K graph consumes one decode step warming up before six replays. Each of the eight prefill chunks runs 32 recurrent and eight attention layers. Mixed requests have a different schedule and retain the overlap and output checks. A local CPU simulation exercised both candidate controllers with synthetic caches and stubbed kernels and reproduced these counts. Device dispatch and memory still require separate qualification.

Reviewed repairs can change the candidate modules `decode_graph.py`, `prefill.py` and `prefill_attention.py` within the original fixed wheel layout. The controller, tests, launcher, locks and references stay outside the repair allowlist. Mini preflight now validates both scheduled-token budgets.

## Integration and evidence

Build one integrated wheel with M2.4 and/or M2.5. Use the [kit and preflight procedure](2026-12-20-nano-4k.md) with the new wheel, matching standalone `session.py`, launcher and new manifest hash. Retain the exact checkpoint, stock image, original oracle, plan, and extended reference SHA256 `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317`. Run both offline checks before approval. The Nano check reports literal flag declarations in the wheel. This standalone branch has neither candidate. A missing declaration skips that arm and dependent combinations. Stop before booking if the desired selection is absent.

For an independently approved run on an already staged dedicated Linux host, append `--campaign SELECTION` to the existing `session.py approved-session NANO MINI KIT SHA256 EVIDENCE RUN_ID STOP_EPOCH` invocation. Omission retains the older M2.3 workflow, including speculation. Use a new approval ID and empty evidence namespace. No VM actions are implemented.

- All direct workers use the fixed eager BF16 TP1 host, two slots, prefix caching off, 512 scheduled tokens and `VLLM_CDNA2_NANO_4K=1`. Explicit `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K` values in that order are 00, 10, 01 and 11. Check `target.decode_graph.replay_count` and `target.model.ordered.prefill_count` for positive deltas only on enabled paths during parity, warm trials and standalone 4K. The direct counter contract cannot inspect the separate HTTP worker. HTTP inherits flags and verifies outputs.
- Screen in eager → graph → prefill → combined order then reverse, omitting unselected or unavailable modes. Each arm starts a fresh process. Verify the checkpoint once per build on the read-only mount. Recheck file identity, references and wheel in workers. Reuse the loaded engine after clearing caches between stages. Reject changed IDs or stops, nonfinite scores or absolute error above 0.10 nats against either independent oracle. Require 40 short and 320 extended decisions plus the two eight-token suffixes before timing.
- Three untraced trials each cover English and code at 64 decisions plus both suffix prompts. Report median and min–max per launch for TTFT, prompt tokens divided by TTFT (effective prefill rate including scheduling), warm decode excluding token one and elapsed time. Report load, peak PyTorch allocation and host duration of observed `torch.cuda.graph` contexts separately. Missing capture or recapture during warm trials invalidates graph results. Keep each launch separate. Require an improvement in the intended metric on both prompts in both orders before claiming a benefit. Report regressions alongside gains.
- Qualification runs eager → selected → selected HTTP → selected → eager. Require two clean 320-decision passes on **each** direct engine and a stable per-mode digest across restarts. Repeat text, chat, overlap, live cancellation and recovery. Compare standalone 4,088 + 8 against fresh eager and repeat with concurrent English on restart. Require HTTP completion, chat, 4,088 + 8 equality and 4,097 rejection. These synthetic boundary checks establish consistency only. They provide neither a long-context oracle nor a repeated 4K speed estimate.
- `status.json` records `attempted_order` before launch and `order` after success. The same distinction applies to legacy MTP failures. Only complete comparisons get `orders`. `screened` is diagnostic. Missing evidence, timeout, crash or changed inputs stop the queue. Per-stage caps are 600 seconds for verification, 1,080 for screening, 1,500 for qualification and 900 for HTTP, clipped to work remaining. Preserve raw receipts privately.

## Recovery and rollback

Only an explicit rejection opens a repair opportunity. Use the existing event-bound `approve-fix` process after CPU review. The controller accepts one implementation-only replacement, verifies immutable kit contents and starts again from hashing. A late qualification repair may get a paired screen with 48 work minutes left. It cannot earn qualification. No approved fix means immediate exit after any authorized fallback. The launcher reaps workers and bounds container cleanup. The operator remains responsible for shutdown.

Opt into `--mini-boundaries` only with separate allowance inside the same approval. If awaiting repair with at least 20 work minutes, run at most one isolated 20-minute Mini job. At 512 then 1,024 scheduled tokens compare three synthetic prompts per length (511/512/513 and 767/768/769), single and both batch orders, then eight-token streams in both length orders. Record client TTFT, time per output token and total alongside single-request server queue and prefill histogram deltas. Reject missing or ambiguous counts. This is one budget order only. Offline Mini preflight checks draft presence, size, hash and header when supplied. No DSpark test is scheduled even if valid.

For rollback stop the experiment, clear both new flags, remove the Nano profile and flags, restore the approved image and Mini route, then verify health and a known completion. Deployment rollback, actual optimized dispatch, graph memory headroom, Mini server metrics and device performance remain unverified. No route, model registration or production default changes here.
