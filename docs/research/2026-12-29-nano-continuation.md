# Why the middle 16K answer ran out of tokens

On 29 December 2026 Nano returned the correct six digits on the
previously truncated request. It needed **13 more output tokens**,
including EOS. With a 512-token allowance it reproduced all 128
original decisions, closed the reasoning block at token 138, answered
at 139–140 and stopped at 141. The changed answer at the same offset
still stopped at 122. Both responses included reasoning and failed the
strict raw grade.

This explains the truncation on one frozen history. The
[original 128-token test](https://github.com/n1024829/vllm-mi250/blob/a28f5c1/docs/research/2026-12-29-nano-prefill-16k.md)
remains a failure with three of four visible answers and zero of four
raw answers. Its unconfirmed final in-process reset and the earlier
12759 failure remain on record. Neither the early nor the late
history was repeated. Keep the existing context limits.

## Frozen comparison

Follow the [declared protocol](https://github.com/n1024829/vllm-mi250/issues/246#issuecomment-8182115686)
in this order. Check the original inventory and both 16,256-token
prompts, including the answer change. Run the changed-answer control
first. Compare the chosen IDs, log probabilities and both ranked
candidates exactly with 12786 through each original decision. Regrade
each prefix at the old cap before inspecting the continuation.
[The checker](../../scripts/nano_continuation.py) requires a valid
greedy trace and stop condition. Independently reconstruct the visible
answer from Tekken bytes. Accept only the six requested digits after
one closed reasoning block followed by EOS, ignoring surrounding
whitespace. Check raw output separately.

| History | Original stop | Identical decisions | New stop | Raw | Visible | First token | Elapsed |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| Changed answer | EOS 122 | 122 | EOS 122 | Fail | Pass | 76.213 s | 101.054 s |
| Middle | Length 128 | 128 | EOS 141 | Fail | Pass | 72.708 s | 101.641 s |

The second first-token time passed the 95 s post-warm-up stop.
These are single observations with correctness instrumentation and
a concurrent worker on the other GPU. There is no speed comparison,
paired launch order or throughput claim.

## Execution and rollback

Slurm MI210 allocation 12831 and its single-GPU step 12831.2 completed
with exit 0. The step took 11 min 50 s. Start from the 12786 integration
`7c03ab08be218c148b4d146b24ad3211d8cebf6f` and add the public
[checker at 1ce8c4e](https://github.com/n1024829/vllm-mi250/commit/1ce8c4ef5518b98482a7df08faac5a56b29646dd).
In private revision `c93ce4ddd3fb62cce370c08d73cc4b88f510e2a4`
the isolated length guard allows the next supported reservation,
32,768. The maximum possible request was 16,768 tokens. The longest
observed was 16,397. Keep the original locked model, tokenizer and
publisher precision. Use eager TP1, one sequence, greedy sampling,
scalar index and 512-token chunks. Disable MTP, prefix reuse, graph
replay and decode fusions. Use the same private `COLD_16K` switch and
`wide16_expert128_qkv` panel path as 12786.

- All five short controls passed. Each long request used 31 full
  chunks and one 384-token tail. Checked all 80 signed panel bindings
  and their 2,560 calls, 3,072 QKV calls, 1,792 streamed expert calls
  and 1,280 prefill dispatches per request.
- At the first decode step all eight sparse layers on each request
  selected the same 2,048 positions as the CPU reference. Attention
  passed the existing absolute 0.002 and relative 0.01 tolerances.
  Maximum absolute differences were 0.0078125 and 0.000244140625
  respectively.
- The worker mapped 5,398,069,248 bytes for 726 blocks against a
  29-block minimum of 216,006,656 bytes. Panel scratch was 84 MiB.
  Initial peak allocation was 58,152,810,496 bytes. Both long calls
  peaked at 57,730,468,864 bytes.
- The worker drained requests, cleared state, checked bindings and
  restored all temporary hooks. A fresh stock 4K worker passed the
  five controls again and peaked at 58,152,810,496 bytes. No change
  to model code or serving defaults ships with this diagnostic.

## SHA-256 records

| Artifact | Digest |
| --- | --- |
| Runtime image | `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96` |
| Worker wheel | `5f78808384cc38bfc99b825e1f969bcd350012778b7cd7d769624d2f9cb1f405` |
| Frozen input inventory | `b4589b8f561d202d669993c451bb149ab385a1b43ff70cc38babee7335085959` |
| Original evidence inventory | `e714de49fb2b7efe37ce8c10bc7a78eb39f4308615a9b54e6b2b3a685f75b271` |
| Trial manifest | `d2f132037fd8f5c6832047103004a1602b1ce618977fcb6056324f4c04ed13c5` |
