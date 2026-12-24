# M2.16 · Inkling 2 Mini teacher diagnostic · 21 December 2026

The historical Mini profile PR #20 is now [#1](https://github.com/n1024829/vllm-mi250/pull/1). The original result identifiers below are unchanged.

**CPU rehearsal only.** The [previous paired experiment](2026-12-21-mi210-followup-results.md) found the same untuned teacher gaps at positions 2 and 6 on both #20 and main. The default passed. The [earlier layer study](2026-12-14-review.md) found that bypassing split decode changed the first observed difference. Neither result identifies a root cause.

Run the [diagnostic](../../scripts/mi210_mini_diagnostic.py) once as an independent fallback when eligible Nano work runs out. Reserve 25–40 minutes with a 60-minute maximum work window plus teardown. Use a separately approved, supervised MI210 or one MI250 GCD, the pinned ROCm image, verified M2.16 wheel and read-only locked Mini checkpoint. Require an exclusive offline container, a hard external watchdog, healthy protection and a fresh private output directory name. No checkpoint or device is needed for the tests.

Inside the container set `HF_HUB_OFFLINE=1`, `VLLM_HOST_IP=127.0.0.1`, `VLLM_NO_USAGE_STATS=1`, `VLLM_CDNA2_ENABLE=0`, `ROCR_VISIBLE_DEVICES=0`, `ATEN_CPU_CAPABILITY=avx2` and `MINI_SESSION_ID` to the unique child name. Unset inherited experimental flags. The initial profile may be default or unset. Pass the fixed Unix work deadline from the host.

~~~sh
python -B /probes/mi210_mini_diagnostic.py --approved-mini-diagnostic \
  --checkpoint /models --output "/evidence/$MINI_SESSION_ID" --work-end "$WORK_END"
~~~

Each fresh TP1 eager worker uses 4K, cache reuse off, no drafting and the same 128 input IDs plus 16 decisions. Run default → untuned, then untuned with the existing unsplit diagnostic, then untuned → default. Verify worker build, real split layout, stream and layer tags. Require the default teacher winner and absolute log-probability gap below 0.02 at all 16 decisions, zero logical partial differences at layers 0 and 5 and exact control repeatability. The untuned runs must also reproduce their comparisons.

- Inspect the first changed layer and the layer 5 convolution history at decisions 2, 5 and 6. A mismatch after switching to unsplit can have a different origin.
- Replay both readers against the same captured stock inputs from each side at layers 0 and 5. Compare BF16 words against the observed output and against the same reader's teacher launch. Include split counts 1, 13, 17 and the observed stock count. The replay uses a compact logical cache and reconstructed bias. A live mismatch does not establish a kernel defect on its own.
- Exit 0 requires inspecting `result.json`. A teacher or cross-arm token mismatch records `rejected`. A `complete` result covers this diagnostic only. There is no throughput or qualification claim. Exit 75 with matching `overrun` receipt yields before a new worker with less than 600 seconds left or before replay with less than 180 seconds. Missing evidence, control drift, stream mismatch or other failure requires investigation.
- Retain raw traces, tensors and server logs privately. Shut down each worker before the next, restore the default profile, verify the final control and device release. Keep stock attention and the default unchanged.

CPU tests exercise both orders, controlled rejection and early yield, mixed flags, exact replay word counts and split layouts with synthetic tensors. They cannot verify service startup, hooks on the actual model, physical split choice or GPU arithmetic.

## Joint diagnostic with R1.1

For [the Mini profile draft, now #1](https://github.com/n1024829/vllm-mi250/pull/1) use this same
driver with the verified R1.1 wheel and add `--teacher-tile`. Allow 35-50
minutes within the same 60-minute limit. A sixth worker is inserted directly
after unsplit stock. Only this worker uses the teacher query bound for
unsplit singletons. Require evidence for each layer visit and position.
Missing wheel support, invalid live partials, cache misses or inexact
convolution replay invalidate the diagnostic. Check the actual split count
against the observed BF16 output, including counts outside 1, 13 and 17.
A passing fourth arm cannot override a failing ordinary stock control.
The standard five-worker run is still available with the M2.16 wheel.

## Device follow-up · 22 December 2026

**Outcome: completed diagnostic, status `rejected` (expected drift reproduced).** Slurm job `11811` ran on one MI210 (`electra025`) with the read-only locked Mini checkpoint and the merged M2.16 wheel (`bc82050d…`), in 13m56s. Raw evidence remains outside Git at `runs/pr30/evidence/mini-11811/`.

| Arm | Profile | Unsplit | bad decisions | max abs gap (nats) | token digest |
|---:|---|---|---|---:|---|
| 0 | default | False | none | 7.7486e-06 | `d2b256136093` |
| 1 | untuned | False | [2, 6] | 0.164523 | `d2b256136093` |
| 2 | untuned | True | [6] | 0.0440792 | `d2b256136093` |
| 3 | untuned | False | [2, 6] | 0.164523 | `d2b256136093` |
| 4 | default | False | none | 7.7486e-06 | `d2b256136093` |

- Both `default` controls matched exactly: no bad decisions, max gap 7.75e-06 nats, identical check digest `f1f61e06…` and token digest `d2b25613…`.
- Both ordinary `untuned` arms reported bad decisions at positions 2 and 6 with max gap 0.164523 nats; the unsplit arm moved the first difference to layer 5, left position 6 bad and had max gap 0.044079 nats. The untuned arms were repeatable (identical checks `b814ec54…`).
- Replay isolated the stock untuned reader: live split counts were 17 at layer 0 and 26 at layer 5; the parity reader matched live and teacher words at those counts, while the stock reader matched the teacher only at split 1 and differed at 13/17/26 (e.g. layer 0 position 2: 16 byte words differed at split 1; layer 5 position 2: 208 words differed at split 26). This confirms a split-geometry-sensitive difference in the untuned Mini attention path; it is not a serving change and the default control remains unchanged.
- No performance or qualification claim is made. Keep the default profile and the Mini rollback path unchanged; investigate the untuned teacher gap separately.
