# Nano at 16K on one MI210

**Keep the current serving limits.** On 29 December 2026 the ordered
prefill package passed the 16K survey in job 12786. After warm-up,
the median time to first token was 73.141 s. The separate retrieval
test failed. Three of four requests returned the required visible
answer. The middle request exhausted its 128 output tokens before
closing the reasoning block. The changed answer at the same position
succeeded. This experiment cannot distinguish a generation budget
problem from a retrieval or arithmetic problem.

## Protocol

[Issue #214](https://github.com/n1024829/vllm-mi250/issues/214)
tests one 16,384-token request. The earlier survey covered
consistency through 64K. Here the questions are whether the faster
prefill path runs at 16K, how much it costs and whether the model
can return the right answer on four new histories. The
[8K projection](https://github.com/n1024829/vllm-mi250/blob/c0ae4f5/docs/research/2026-12-28-nano-cold-panels.md#planning-one-step-to-16k)
was 69.59–75.93 s to first token. The
[declared stop](https://github.com/n1024829/vllm-mi250/issues/214#issuecomment-8172935372)
was any post-warm-up measurement over 95 s.

Start with [61fe392](https://github.com/n1024829/vllm-mi250/commit/61fe3928a9176957670ab8c45ece33159ed9c8b1)
on 73d7637. The private integration
`7c03ab08be218c148b4d146b24ad3211d8cebf6f` uses the
[#169 package](https://github.com/n1024829/vllm-mi250/pull/207)
from job 12753 and the [#150 grading functions](https://github.com/n1024829/vllm-mi250/blob/cfadabd/scripts/nano_retrieval.py).
The only Nano model code change from the 8K integration is to move
the private length guard to 16,384. Use the pinned image with SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Keep the locked checkpoint, tokenizer and publisher precision.

Use eager TP1 on one MI210 with one active sequence and scalar
indexing. Keep prefix reuse, graph replay, decode fusions and MTP off.
For the 512-token chunk worker, set `LONG_CONTEXT=16384`,
`COLD_16K=1` and `PREFILL_KERNEL=wide16_expert128_qkv` with the
`VLLM_CDNA2_NANO_` prefix. Only the private integration understands
this combination. Retain the ordered QKV and streamed expert paths.
Bind the signed panel kernel only around measured or audited calls.
Restore the original binding on exit. Keep the 256-token reference
on the existing eager path with both prefill overrides unset.

The physical budget requires a null block, four recurrent blocks
and twelve sparse blocks for up to 16,384 positions at 1,408
positions per sparse block. A physical block occupies 1,408 × 5,280
bytes. Round 17 blocks up to the 2 MiB mapping granularity for a
127,926,272-byte lower bound. Record live commitment and mapping
separately. The largest signed panel scratch allocation is 84 MiB.
Graph storage is zero.

### Survey

Use the 16,376-token input and eight forced outputs from jobs
12412 and 12505. Both 256 and 512 chunk runs in those jobs agree
on input identity, token IDs, scores, top two and finish. Require
exact agreement with them on each survey call. Clear all 72 state
entries before requests and check the five original short controls.

In a separate audit worker, verify all 31 full chunks and the
504-token tail. Count 3,072 QKV, 1,792 streamed expert and 2,560
signed panel calls. Compare all panel outputs bitwise in FP32 and
stored BF16 against the ordered implementation. Verify no spills on
four shapes at both lengths and both output types. Check router
choices and gains and record intermediate state histories. On the
first decode step compare all eight sparse layers to the CPU, with
exact selected index sets and attention output tolerances of 0.002
absolute and 0.01 relative.

Start a fresh worker for the first survey request and three
cleared repetitions without the audit hooks. Measure time to first
token (TTFT), prompt rate including that first token, steady decode
over the other seven tokens and total elapsed time. The 256-token
reference is reserved for retrieval. This design measures
feasibility and does not establish a paired speedup.

### Retrieval

Use [the four fixtures](https://github.com/n1024829/vllm-mi250/blob/61fe392/scripts/nano_register_16k.py)
with 16,256 input tokens and up to 128 greedy outputs, allowing
natural EOS. Freeze the four prompt hashes and offsets before
generation and require the same inventory in subsequent workers.
The middle and swap cases differ at the target answer. Require the
same sparse CPU checks as for the survey. Audit the 384-token tail
and all full chunks on the optimized path. Retrieval times include
these checks.

Grade the full raw answer and visible answer separately. The raw
grade requires the answer and EOS with no other special tokens.
The visible grade requires exactly one nonempty delimited reasoning
block before the answer and EOS. These formats are mutually
exclusive. Reject wrong, partial, ambiguous and punctuated answers,
invalid delimiters and truncation. Independently decode the output
bytes with the pinned Tekken vocabulary. Require four correct
visible answers before running the reference. For each history
require identical output IDs and natural stops between workers and
a maximum chosen log probability difference of 0.10 nat. Check a
fresh 4K rollback after each job.

## Results

Both Slurm jobs used one MI210 with four CPUs. No other visible
allocation overlapped job 12786 on its node. The image and private
model integration were unchanged between jobs.

- **12759 failed** before the first audited block. The grading
  examples replaced the saved block function in the worker.
  Admission, the frozen prompt hashes, short controls and fresh
  rollback passed. No timing data came from this job. Wheel SHA-256
  `056ea6c9d97ff2f33d20288328704df0549dabcf11a43b97c41de5bc1df27a8a`.
- **12786 failed** at the four-answer gate after 27 min 20 s.
  [The repair](https://github.com/n1024829/vllm-mi250/issues/214#issuecomment-8178524770)
  gave the examples local scope, checked the six original callable
  bindings and required the original four prompt hashes. Wheel SHA-256
  `204e28e6c675a1f1f9b45d212d0234c7d67703de678c729d2f147f78c15dc030`.

### Survey dispatch and time

The audit finished before timing started. All 2,560 panel outputs
matched at both precisions, with the expected 3,072 QKV and 1,792
streamed calls. Across the 16 shape, length and type combinations,
each kernel used at most 59 reported registers with zero spills.
All 896 routing observations matched stable CPU top-ten selection
and normalized gains. The worker saved digests for 1,024 recurrent
outputs, histories and memories each. These digests document the
trajectory of this arm only.

The eight first-decode sparse index sets matched the CPU. The
largest absolute attention output difference was 0.015625 and
passed the combined absolute and relative tolerances. The audit
and all four survey generations matched the earlier decisions,
scores, top two and length stop exactly.

| Survey | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s |
| --- | --- | --- | --- | --- |
| First | 99.483 | 164.611 | 6.411 | 100.575 |
| 1 | 73.128 | 223.937 | 6.415 | 74.219 |
| 2 | 73.141 | 223.895 | 6.415 | 74.233 |
| 3 | 73.151 | 223.866 | 6.413 | 74.242 |
| Median (range) | 73.141 (73.128–73.151) | 223.895 (223.866–223.937) | 6.415 (6.413–6.415) | 74.233 (74.219–74.242) |

The first request includes first-use costs in a new worker. Each
of the next three measurements was within the 8K projection and
below the 95 s cutoff. Prompt rate divides 16,376 by TTFT. The
seven intervals after the first token measure eager decode at
16K. The short-prompt graph benchmark uses a different workload.

### Retrieval gate

Each row passed dispatch and all eight sparse comparisons. The
last column is the largest absolute difference from the CPU
attention output. Retrieval timings include the audit hooks.

| Case | Position | Outputs | 512 TTFT s | 512 decode tokens/s | 512 max error |
| --- | --- | --- | --- | --- | --- |
| Early | 10.14% | 91 | 72.84 | 5.527 | 0.00390625 |
| Middle | 50.01% | 128 | 72.81 | 5.566 | 0.000244141 |
| Late | 89.80% | 98 | 72.84 | 5.522 | 0.00195312 |
| Swap | 50.01% | 122 | 72.82 | 5.523 | 0.0078125 |

The early, late and swap cases stopped naturally with correct
visible answers. An independent check of the raw ID sequences
confirmed a single opening delimiter, no closing delimiter and
no EOS in the middle case. The visible grade was **3/4** and
the raw grade **0/4**. The unchanged acceptance rule prevented
the 256-token reference run. Cross-arm token and log probability
comparisons remain unavailable. Consistency through 64K on
earlier synthetic inputs does not establish a retrieval result
on these prompts.

### Memory and rollback

| Sample | Committed blocks | Mapped bytes | Peak allocated bytes | Peak reserved bytes | Minimum free bytes |
| --- | --- | --- | --- | --- | --- |
| 512 audit | 726 | 5,398,069,248 | 57,730,468,864 | 57,984,155,648 | 4,557,111,296 |
| 512 survey | 726 | 5,398,069,248 | 57,730,468,864 | 57,984,155,648 | 4,582,277,120 |
| 512 retrieval | 726 | 5,398,069,248 | 57,730,468,864 | 57,984,155,648 | 4,582,277,120 |

Both workers started with 726 committed blocks and the same
mapping. The 17-block lower bound describes a single request.
The live pool can hold more blocks than that minimum. Peak
allocated bytes and mapped bytes are separate measurements.

All five short controls passed in both 16K workers. The audit
worker cleared state and verified its original bindings on exit.
The failed retrieval assertion prevented the final in-process
reset check in the second worker. The separate stock 4K worker
passed all five controls and reset checks after each job. Its
peak allocation was 58,152,810,496 bytes.

## Decision

Retain the public fixtures and negative result. No private length
override or signed panel binding enters serving. The next useful
diagnostic would keep the four histories and the original 128-token
grades intact, then separately test whether allowing a longer
continuation produces a natural answer. A longer continuation needs
a larger context allocation for these exact inputs. It cannot
qualify this 16K configuration.
