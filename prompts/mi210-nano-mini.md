# One supervised MI210 run for Mistral 5 Nano and Inkling 2 Mini

Work from the current local vllm-mi250 workspace. Use a single authorised MI210 session. Answer two questions in this order.

1. Where does Nano first diverge around JSON input ID 2061, what persists afterwards, and can the isolated three-stream writer preserve the CPU result on device?
2. Can one Mini replica keep two independent 256K chats warm and decode concurrently with the selected BF16 reader? Measure what one person and a pair actually get.

## Before spending compute

Prepare everything possible on CPU while stopped. This prompt grants no spending authority by itself. Use fresh explicit approval for one boot and a hard duration or UTC end. If missing, finish preparation and ask once with a proposed time and cost based on current billing. Ignore old ceilings, timers, approvals and queued jobs. Read the last closeout, [host preflight](../REVIEW-RUNBOOK.md#host-preflight) and the previous supervision code in `runs/recheck19/`. Use fresh paths and deadlines. Never replay old boot scripts unchanged.

Plan backwards from the hard end. Protect the last 75 minutes for collection and shutdown. Set the work cutoff at end minus 75 minutes, provider Stop deadline at minus 30 and one-boot guest poweroff fallback at minus 20. Arm and read back the fallback before work. Reserve a full Mini window including both cold fills before allowing extra Nano work. Bound the whole container and its cleanup externally. The Mini launcher has individual timeouts and leaves the rental running. Admit only jobs that fit. Stop early when finished.

Use the current checkout and the required private inputs under `runs/`. If missing, identify the exact missing inputs before boot. Keep private data, traces, credentials and weights out of Git. Verify these SHA-256 values locally and after transfer before use.

| File relative to project root | SHA-256 |
|---|---|
| `runs/nano2061/layer0-kit.zip` | `55f45ba0114a257b1a626d0ddbe66ad63f9ea93a2472f17af46cc4d388b7ed58` |
| `runs/nano2061/p2/summary.json` (CONTROL_SHA256) | `fd82a2b545bf63493fb941d2f6ea5c1009f9426966ae96ef49bd9b3363893c15` |
| `runs/nano2061/writer_check.py` | `c5dbdc08b9d72c6246359886814e5625d67cee2e583099aba480461196559d18` |
| `nano/ordered_writer.py` | `ff2c915666e7ed2e2fb099b717a2e36021e9a576a22b1034ede2358ba18e1511` |
| `runs/nano-next/real.npz` | `0d72d5cf1f91e83c4c13942d53b32b305ab09588031d4f8fd0545c6ea45f4cf7` |
| `runs/mini-final/replica/fast-fill/mini-final.tar.gz` | `a00ad18f85f5d62c1ac2eadf5aa7beb73e96e597187626e1a4e8298b77f67e77` |

**Prepare two missing device checks before boot.** Read [Nano arithmetic and fusion](../nano/ORDERED.md), CPU evidence and JSON follow-up. Build separate, bounded, opt-in scripts for the non-JSON coordinates below and for GPU comparison of `ordered_writer.launch`. The existing JSON sidecar only covers JSON, and `nano/check_writer.py` only compiles or interprets. Rehearse fixture loading, CPU expectations, failure handling and packaging locally. Hash the new scripts and fixtures separately. Leave the sealed kit and plugin untouched.

After approval verify host identity, idle single gfx90a, storage, RAM, HBM, retained model hashes, pinned stock vLLM 0.35.0 ROCm 10.1 image, PyTorch 2.13.0+rocm10.1.0 and ROCm Triton 3.8.0. Run one isolated offline container at a time, read-only inputs, GPU 0, fresh private outputs, no exposed ports or downloads. Stop on safety, host, runtime integrity or deadline failure. Preserve partial results. A model-specific numerical failure closes that branch. Continue independent work only after verifying clean teardown and a healthy idle device.

## 1. Nano fixed-input probes and writer fusion

Follow the kit receipt and [stage interpretation](../nano/LAYER0.md#smallest-next-device-check). Extract in a clean root, place the verified writer_check.py beside that directory, and run inside the pinned container from the extraction root. Mount Nano at /model and a new output at /results.

~~~bash
set -euo pipefail
sha256sum -c --quiet SHA256SUMS
export CONTROL_SHA256=fd82a2b545bf63493fb941d2f6ea5c1009f9426966ae96ef49bd9b3363893c15
export PYTHONPATH=.:nano:scripts HF_HUB_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 300 python -B nano/layer0_study.py device /model plan.json control \
  /results/layer0 --sha256 "$CONTROL_SHA256"
~~~

Inspect fixture.json first. Stop Nano on a failed exact state. For both projection methods check native.archive_matches before attributing historical differences. Inspect native.changes[2], fixed_stages[2], fixed_x and fixed_recurrence. At input 3 (ID 2061), compare mixed residual, mean square, denominator, reciprocal square root, pre-cast product, BF16 input and projections. Test the split square root and reciprocal using the same denominator. Compare decay, each of three updates and the readout with the same CPU starting state. Save actual values, bit patterns and error sizes alongside hashes.

After the exact fixture passes, run from the same root.

~~~bash
timeout 300 python -B ../writer_check.py /model /results/writer.json --device
~~~

- Check the embedding digest and all three write and retention coefficients with fixed operands. CPU first write bits are 1016739651. The hypothesis predicts 1016739652 on device. Record what actually happens. Never install a one-step offset.
- Follow all 11 frozen JSON inputs. Check cancellation at position 4 channel 101 and position 5 channel 41. Check readout 5/988 with incoming history and current update isolated, and 10/575 with the final dot isolated. Track raw convolution history through position 6 and recurrent memory thereafter. Separate a matching residual from a matching state.
- With the prepared extra probe, inspect English inputs 6 and 8 at channels 221 and 726, code 10/180, French 3/631 at gated RMS, and English 2 readout 867. Use the same frozen histories, one-based positions including BOS and zero-based channels. The exploratory CPU rule matched 64/65 archived residuals and introduced the English 2 miss. Test a uniform rule across all 65 rows. Report regressions as well as fixes.
- Test the isolated fused writer against eager GPU with identical precomputed CPU coefficients and the frozen BF16 outputs. Keep the native GPU coefficient comparison separate. Check dense and expanded streams, BF16 and FP32 updates, cancellation and changed inputs. Preserve separate rounded FP32 products and disable contraction. Require bitwise agreement before timing. Report mismatches by row, stream and channel. If clean, alternate warmed eager and fused trials with synchronized device timing for single-token and multirow shapes. Report medians, variation and any spills. Keep wider fusion deferred.
- MI210 and MI250 support FP64 matrix operations. Keep FP64 as a numerical control. If relevant and time permits after Mini, inspect actual instructions and time wide matrix work separately from narrow decode. Offline 16-column code used FP64 MFMA and four-column code used vector FP64. Neither establishes throughput on device.

## 2. Mini final replica check

Follow [the current one-replica protocol](../PROBABILISTIC-DSPARK-SERVING.md#one-final-mi210-check-for-one-replica). Use the verified **fast-fill** archive above and the complete retained Mini checkpoint including mtp.safetensors. Run from a fresh host directory under the external supervisor. Set ARCHIVE to the verified absolute tarball path and INKLING2_MINI_CHECKPOINT to the verified Mini directory.

~~~bash
set -euo pipefail
tar -xzf "$ARCHIVE"
(cd mini-final && sha256sum --quiet -c SHA256SUMS)
bash mini-final/run.sh --run "$INKLING2_MINI_CHECKPOINT" "$PWD/mini-results"
~~~

Keep fused W13, seven probabilistic DSpark proposals, standard rejection, temperature 1, BF16 KV, 92% memory, stock async scheduling, 4,096 lone prefill budget and 64 per request under contention. Keep prefix caching on and periodic retention off. Run the packaged reader gate once. Require six bitwise cases and at each width at least 9/12 wins with median q8local/original time â‰¤0.95. Respect the built-in original-reader fallback on failure, timeout or insufficient gain. Report the reason. Verify the selected site hash and q8local widths 1 and 2 when selected.

Require both independent 262,144-token cold histories to retrieve their own code with zero cached tokens. Check one solo coding turn and a simultaneous two-user burst. Require report.passed, packed probabilistic worker, verified BF16 bindings, at least 262,144 cached tokens on every warm turn, positive generation overlap, valid decode rates and zero preemptions. Preserve reader.log, reader.json if produced, selection.json, server.log, report.json, HBM samples and launcher output. Record cold fill times, capacity, TTFT, per-user and aggregate burst rates, slowest response, caps and peak HBM. Label missing telemetry. Keep the shared-document C2/C4 reader, mixed KV, old D100 queue and multi-die deployment out of this independent-chat run.

## 3. Conditional Nano follow-up and closeout

Only after Mini, if time, approval and evidence support a uniform correction, test one isolated reversible Nano candidate against the original independent reference. Otherwise stop and analyse offline. Preserve the bounded cache checks in scripts/mi210/nano_full.py. Require all 40 greedy IDs and stops, every absolute log probability gap â‰¤0.10 nats and two clean independent target passes. Check JSON decision 8 for 1338 versus the prior 1291. The CPU 40/40 result and layer-zero matches cannot qualify the GPU. Require real rollback validation before any later native MTP benchmark. No speculative speed study or serving-default changes in this run.

Collect and verify each result locally as it finishes. Shut down jobs, verify no live containers and idle GPU, then issue a normal provider Stop with force unchecked. Retain disk and IP. Verify provider Activity shows VM Stopped / Success and the refreshed fleet shows Stopped. Guest shutdown alone cannot establish billing stopped. Report any unconfirmed stop immediately.

Return a short decision table for Nano arithmetic, writer correctness and timing, Mini reader choice and replica capacity. Include first divergent values, failed and skipped gates, links to checked evidence, exact commands, patches and the next CPU action. Distinguish measured MI210 results from MI250 estimates. Record usage, billing estimates and shutdown times in the private ledger. Keep raw evidence local.
