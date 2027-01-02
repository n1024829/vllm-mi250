# Nano single-slot pressure checks · 1 January 2027

One 262,016-token prompt plus 128 forced outputs needs **192 blocks**
under the [target-only packing rule](2026-12-28-nano-cache-memory.md).
The sparse group needs 187 pages, each with 1,408 positions. Each of
four recurrent groups needs one page for the whole sequence. Reserve
block zero. At 7,434,240 bytes per block, 192 blocks require
1,427,374,080 bytes before allocator rounding. This excludes the model, scratch, allocator
slack and any graph reservations.

## What the original workers actually mapped

Rechecked the [#62](https://github.com/n1024829/vllm-mi250/issues/62)
receipts at e335814. In each pair, the prompt digest, generated IDs,
chosen scores, top two, length stop and eight sampled attention errors
matched exactly between 512 and 256 chunks. Job 12512 forced eight
outputs at 64K. Jobs 12522 and 12524 forced 128 at 128K and 256K.
Only the [through-64K checks](https://github.com/n1024829/vllm-mi250/issues/102)
establish the earlier synthetic qualification. Neither a forced stop
nor agreement between chunk sizes establishes retrieval quality.

| 12524 chunk | Committed | Spare over 192 | Mapped bytes | Mapping tail | Peak live bytes | Final free bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 710 | 518 | 5,278,531,584 | 221,184 | 57,869,930,496 | 4,636,803,072 |
| 256 | 837 | 645 | 6,224,347,136 | 1,888,256 | 57,482,100,736 | 3,992,977,408 |

[Build and wheel identities](2026-12-28-nano-cache-memory.md#provenance)
apply to these one-MI210 TP1 eager runs. The smaller chunk left less
memory free despite its lower peak live allocation. The two workers
committed different pools. Neither measured recovery at the minimum.
The 76 MiB one-slot graph reservation from job 12858 belongs to a
separate **4K** experiment. Long context rejects graph replay.

## Scheduler check before running the model

Use the pinned 0.35.0+rocm101 runtime with PyTorch 2.13.0+rocm10.1.0.
Run `python -m pytest --tier runtime_cpu tests/runtime_cpu/test_nano_capacity.py`.
The scheduler, cache specs, request objects and hybrid allocator are real.
The model configuration is minimal, the token stream synthetic and the
grammar callback unrestricted. No GPU pages or weights are loaded.

An initial offline probe incorrectly passed 1,408 as the scheduler
alignment and failed the coordinator assertion. With prefix reuse off,
the recurrent block spans 262,144 tokens. Use the runtime resolver,
which returns 2,883,584 for scheduling and hashing, the least common
multiple of the two group sizes. This does not change the sparse stride.
The corrected 512-token probe also resolved the groups from the Nano
model with stand-ins for hardware and unloaded weights.

### Startup admission and scheduler pressure · 2 January 2027

With the context fixed at 262,144, the pinned cache planner reserves
block zero before checking whether one full request fits. At both chunk
sizes it rejected `num_gpu_blocks_override=191` during planning and
accepted 192. The five BLHNC views each start at byte zero and share
one 1,427,374,080-byte backing allocation. The installed allocator depends on how that budget is requested.

The pinned runtime disables extensible KV storage whenever
`num_gpu_blocks_override` is set. Explicitly requesting both raises an
error. The ROCm static allocator pads its request to 4096 bytes. A
meta-tensor check returned 1,427,374,080 storage bytes for the exact cap
and one extra 4096-byte page when the request grew by one byte. These
are allocation requests. Actual allocator blocks and reserved segments
must be measured on device.

With the uncapped extensible allocator, 192 blocks would map
1,428,160,512 bytes at the historical 2 MiB granularity. For that worker
check the actual committed block count, segment stride, granularity and
mapped bytes. For the capped worker require one shared static storage
and locate its live block in the PyTorch memory snapshot. Record requested
bytes, allocated block size and enclosing segment size separately. The
segment may also contain unrelated allocations. Never add static storage
to a live allocator total that already includes it. Check all views and
committed lengths before any long input.

The scheduler test deliberately bypasses startup admission. Given a
191-block pool, full-input reservation left the long request waiting
on its first step. Cancel the waiting request before testing short
recovery. At 192, all 191 usable blocks were occupied by the last
prompt chunk. The final output token ends the request without being
fed back, so the last computed position count is 262,143.

Both 512 and 256 passed on CPU. With 192 blocks the scheduler
cancelled the first request before its last prompt chunk and the second
after four synthetic outputs. A distinct queued request finished at
128 synthetic outputs. All 191 usable blocks returned after each
request. The 191-block negative control admitted a short request after
cancellation. Fault injection caught a stale position, reassigned live
pages, wrong owner, aliasing, null writes and incomplete release.
These checks cover scheduling and ownership only. GPU contents and
answer isolation remain unverified.

## Installed checks still required

1. Use fresh single-MI210 TP1 ordered eager workers with scalar indexing,
   one sequence, synchronous scheduling, full input reservation, depth
   zero and no prefix reuse. Keep the 4K opt-in and set the long selector
   to the exact context. Recheck the checkpoint, build, image, wheel,
   device contention and five short controls. Compare the original pool
   and a separately capped 192-block pool at the same chunk size. Check
   the actual physical commitment before long input. Stop if the mapping
   or group layout differs. Never submit the 191-block control to serving.
2. Run isolated controls before queueing distinct requests. In the
   correctness worker use [Slot](../../scripts/nano_capacity.py) after
   schedule, before applying outputs. Check release after each abort or
   finish. Cancel before the last prompt chunk and again after four
   outputs, then complete a queued replacement. Require no late output,
   no preemption, exact prompt and generated IDs, top two, chosen scores,
   stops, routes and state versus isolated controls. Check the null page,
   all 40 layers, sparse selections and the first decode. Repeat the
   original CPU attention checks. Stop on any unexplained difference.
3. At each boundary record live and peak allocation, reserved, slack,
   mapped and free bytes, scratch high water and actual dispatch. Keep
   instrumentation out of timings. After quality clearance use two clean
   passes with both launch orders, separate cold and warm TTFT and
   sustained decode medians and ranges. On failure retain evidence and
   restart at 4K. Clear the selector and pool cap, rebuild the verified
   4K graph and repeat its output, state, replay and memory controls.

No long graph, prefix reuse, new serving limit or multi-slot claim.
[Retrieval](https://github.com/n1024829/vllm-mi250/issues/389) and
[chat checks](https://github.com/n1024829/vllm-mi250/issues/472) remain
separate gates before promotion.
