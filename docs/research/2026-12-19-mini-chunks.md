# Mini prefill and shared context · 18 December 2026

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Target 3,000 fresh input tokens/s at 1K–4K, stretch 5,000.** Measure from client submission to first token, with server prefill reported separately. The [original goal](prompts/mini-prefill-desktop.md) of 8,000 is historical. The [existing candidate](MINI-LOAD.md) remains diagnostic. No serving profile has been promoted.

## What the earlier measurements support

The [compact analysis](scripts/mi210/review_compact.py) verifies the December closeout and the individual sidecars, recomputes both orders and checks paired ratios against the recorded parity summaries. The local audit under `runs/decision-audit-20261218T183609Z/` contains the decision register, coverage, tables and private command history. Git excludes the run directory.

| Fresh input | Candidate client tokens/s | TTFT | Needed for 3k | Needed for 5k |
|---:|---:|---:|---:|---:|
| 1,024 | 1,844 | 555 ms | 341 ms | 205 ms |
| 4,096 | 1,876 | 2,183 ms | 1,365 ms | 819 ms |

That leaves **214 ms at 1K and 818 ms at 4K** to save for 3k. The server counter alone exceeds each budget. Even doubling a phase would require it to occupy about 77% or 75% of current elapsed time respectively if the rest stays fixed and there is no overlap. The [older summed kernel shares](MINI-PREFILL.md) cannot establish that condition. A second expert improvement alone may fall short. Measure the other BF16 projections, attention and scheduling in the same build.

- **768 needs a factorial comparison.** Four of six paired repeats were slower. Dropping any one repeat preserves the positive median TTFT delta within either order, narrowly in the second. Server time follows the same direction. Only one input was repeated per length. Launch order, length order, time and prompt composition are confounded. Subtracting two different prompt lengths cannot isolate the tail.
- **The shared cache fix passed its diagnostic.** Preserve the 16 spare positions, draft tail at the shared boundary, separate mixed-step accounting and all accuracy gates. The cold path schedules 4,096 at a time. The full chunks and 32-token branches are ineligible for either short optimisation. A 512-token warm suffix has a different history and cache policy.
- **Keep the BF16 router.** The [wave64](MINI-WAVE64.md) microbenchmark and finite queue answer different questions. One four-client application control had an unusually high TTFT tail. Full overlap of outstanding requests does not imply all four streams are decoding. The compact exports lack per-candidate overlap and raw scheduling timestamps.
- **Keep greedy drafting.** At target temperature 1.0 the probabilistic screen lost a natural completion at each load and exceeded the four-client TTFT guard. The greedy finalist has different seeds and prompts. Fixed-length speed, valid framing, natural stopping and correct answers each need their own evidence.

## New offline work

[Build four isolated wheels](scripts/mi210/chunk_sites.py) from the verified packed BF16 parent. Every arm has identical kernel definitions and observation hooks. Only the eligible widths differ. The original load package and installed plugin remain untouched. The [CPU launch tests](tests/tiers/cpu/test_chunk_probe.py) exercise the generated forward, both formats and projections, three loop passes, incorrect metadata, graph decode, mixed batches and unsupported inputs. The 511 case stays grouped despite the wider range in the older desktop experiment. A 513 prompt is 512 + 1.

| Eligible shape | NVFP4, 44 visits | MXFP8, 4 visits |
|---|---|---|
| 512 | Paired 16-row tiles | Paired 16-row tiles |
| 256 | Single tile, integer decoder and lookahead | Paired 16-row tiles |
| Disabled or unsupported | Existing dispatch | Existing dispatch |

A paired visit charges one plan for W13 and W2 together. The worker records successful launches after selection and flushes one list per solo prompt chunk. Profiling is off during timing. Both modes still carry evidence overhead. The [old load profile](scripts/mini_load_device.py) uses 64 inputs and 64 outputs on the packed control, requires graph launches and combines projections. It cannot time a 256-token tail.

The [new reducer](scripts/mi210/chunk_report.py) checks every selected kernel in order against the single expert stream, splits W13 from W2, and rejects absent planner, attention, other projection, CPU or GPU evidence. Other projection and attention labels use kernel names and need review against the installed image. It reports union, overlaps and gaps separately for host events and GPU kernels. A GPU gap is not proof of a CPU stall. Per-chunk host spans cover target submission through entry into proposal handling. Trace times include profiling overhead. Keep full traces private.

### Extra experiment after the two component wins

The [expert review](EXPERT-FEEDBACK.md) proposed variable reuse beyond pairs. [Offline prototypes](scripts/prefill_four.py) keep the same 16-row arithmetic and share a decoded fragment across up to three or four accumulators. The four-way variant splits a residual triple into two plus one. Neither is in a serving wheel.

| 512-token synthetic routing | Pair groups | Up to three | Four, two or one |
|---|---:|---:|---:|
| Balanced | 128 | 128 | 128 |
| Random, fixed seed | 189 | 128 | 189 |
| Skewed | 136 | 94 | 80 |
| Eight hot experts | 128 | 88 | 64 |

These are groups loading weights, not observed memory transactions or execution times. NVFP4 VGPR counts rose from 93 for pairs to 120 and 137. MXFP8 rose from 83 to 91 and 105. Both variants passed selected-column interpreter replay against an independent ordered reference on real weights and synthetic activations, 262,144 BF16 words each. No compiler spills. The load replay separately checked 869,376 words. Check actual per-expert tile counts before paying for larger kernels. Prefer testing three first if triples dominate. Stop on spills, changed output, lost occupancy without a timing benefit or negligible reuse. Wider rows do not help if every expert has at most two tiles.

## Offline reproduction

Use fresh ignored directories and the staged CPU environments from [TESTING](TESTING.md). Supply a verified copy of the Mini load sites under `$work/sites`. The historical inputs and the results are local only. Use Triton 3.9.0 for offline work. The pinned ROCm runtime reports 3.8.0 with distribution build `3.8.0+git669b31ac.rocm10.1.0`.

~~~bash
python -B -m scripts.mi210.review_compact "$combined" "$study_summary" > "$work/review.json"
bash scripts/mini-load-offline.sh "$work/offline" "$work/sites"
bash scripts/prefill-four.sh "$work/sites" "$work/three" 3
bash scripts/prefill-four.sh "$work/sites" "$work/four" 4
python -B -m scripts.mi210.chunk_sites "$work/sites" "$work/chunks"
python -B -m scripts.mi210.chunk_package freeze "$work" "$work/release"
python -B -m pytest --tier cpu -q
~~~

Verify the independently recorded archive hash with `scripts.mini_study_package.extract_archive`, filename `mini-chunks.zip`, into a new directory. From its checkout run `python -B -m scripts.mi210.chunk_package dry "$inputs" "$out" --manifest "$manifest"` with absolute paths outside the extraction. This blocks network and process creation during simulation. The rehearsal exercises synthetic stream proofs and headroom admission. The CPU tests use separate fabricated traces and clocks. Actual Kineto symbols, instrumented worker execution, replay, HBM, quality and speed on MI210 remain unverified.

## Proposed jobs, no execution authority

Use the [supervised adapter](scripts/mi210/chunk_device.py) only after a fresh protected supervisor has admitted one offline image per job. Require fresh authorisation, billing reconciliation, independent shutdown protection and a hard UTC end. No prior exception carries forward. Keep a single lock, verified inputs, separate output and compiler directories, disk and transfer caps, continuous health and a **75-minute shutdown reserve**. No automatic retries. Review each receipt and cleanup before proceeding. The archive contains neither weights nor a live rental controller.

1. **S, short timing.** One MI210, TP1, packed NVFP4 W13/W2, BF16 KV, seven greedy proposals, greedy target, standard rejection, cache off, 512 budget, 8,704 window. Use `mode="timing"` and indices 0–7. Control → 512 only → 256 only → both, then the reverse with reversed lengths. Each start measures two passes over three distinct locked histories truncated at 256, 511, 512, 513, 768, 1,024, 3,840 and 4,096, 32 forced outputs. Require exact prompt and greedy output digests, stops, admission, all graph widths, no preemption, both formats, correct residuals and complete dispatch. Analyse each order separately with `audited` and `effects`. The interaction for matched seconds is both − 512 only − 256 only + control. Inspect per-prompt variation. A 256-only gain with a negative combined outcome implicates interaction. A 256-only loss identifies the first rollback. Require at least 5% lower paired median TTFT at 1,024 and 3,840, no median decode loss or boundary regression and independent accuracy before promotion. Report 4,096 separately. A diagnostic gain below 3k does not meet the milestone.
2. **T, attribution.** Separate fresh `profile` indices 0 and 3 for control and both, or substitute the implicated single-width arm. Same input zero across lengths, one pass. Inspect actual graph and kernel evidence. Reject incomplete traces. Never pool these with S. For a small first booking allow 45 min preflight, 8 × 45 min S, 30 min reviews and 75 min reserve, **510 min upper allocation**. Only add the separate 90 min T pair if time saved and remaining authorisation cover both and the reserve. Otherwise defer T. Abort on evidence failure. A single order is provisional. Avoid adding unrelated jobs.
3. **L and R, shared prefix.** Separate long allocation, `long` index 0, up to 165 min plus preflight, reviews and reserve. The [headroom run](scripts/mini_headroom.py) preserves the 262,928 window, 4,096 budget, 16,384 retention, target temperature 1 and greedy draft. Trace only cold full chunks 1, 33 and 64 of 65 calls. The last 512 rows stay separate. The profiled fill cannot qualify latency. Require cold/early-repeat retrieval hits 0, 262,144, 262,144 and 262,624 with all retrieval and score gates. Stop on a miss or clipping. After the warm 512 suffix, run the unprofiled 32-token branches for C1 then C4 at each seed. Require 262,144 hits, 256 outputs, shared decode overlap, all 15 admissions and the 168-row multi-reader limit. Report client→scheduler enqueue, queue to first scheduled admission, admission→first token and decode separately on a common monotonic host clock. Require a clean uninstrumented confirmation before any deployment claim.
4. **M, sampler.** Separate 4 × 45 min ceiling plus overhead and reserve. Use `sampler` indices 0–3 with the [paired reducer](scripts/mi210/sampler_repeat.py). Keep the original eight A/B cases, three warmups per load, TP1 packed BF16, seven proposals, target temperature 1, top-p 1, disabled top-k and standard rejection. Greedy then probabilistic at seed 181211, reverse at 181212. Each arm and seed has 16 fixed 32-output requests and 16 natural requests at original caps across C1/C4. Verify both graph paths, slot ownership, overlap, counters and memory. Blindly grade natural outputs, never execute them. Compare C1 elapsed only for joint completions, C4 aggregate once per group, by seed and pooled. Require no loss of completions or correct answers, TTFT ratio ≤1.05 at both loads, ≥5% primary gain and ≤5% loss on the other. Keep greedy on disagreement, missing reviews, empty pairs or fallback. Larger caps are separate. Fixed speed and acceptance cannot override the guards.
5. **W, later.** Independent starts, longer C4 steady refill queues and the same grouped control, reversed orders with matched output lengths. Report overlap and tail latency per arm and seed. Retain BF16 on drift or reversal. No need to repeat the router microbenchmark.

**D100 · Single-client decode after S/T.** Schedule the [bundled DSpark GPU comparison](MINI-100.md#gpu-test-order-and-budget) separately from the chunk jobs and their time allowance. Profile five builds, then time the selected individual change and the combined build with fresh 4K packed controls in both orders. The target is 100 application decode tokens/s on one MI210. Keep the shared 256K reader study first and pause background transfers throughout the comparison.

**Q and V remain separate release work.** Require authenticated reference scores, blind quality and tool review, full installed admission, isolation, cache reset and cancellation, exact single-folder shard and draft replay, sampler distribution and rollback before sustained service. No precision change or port qualification follows from this package.

**Mistral 5 Nano runs last in a qualifying session.** The [host staging kit](prompts/mi210-nano.md#download-during-mini) reserves 64 GiB of the 72 GiB transfer allowance for Nano. Download during untimed checks and reviews. Pause downloads and verification before loads, warmups, profiling and timed comparisons. The jobs above alone cannot satisfy the Mini study audit. Budget [Small, Ergo and Nano](prompts/mi210-nano.md#session-budget) separately from the Mini timings and protect the same shutdown reserve.
