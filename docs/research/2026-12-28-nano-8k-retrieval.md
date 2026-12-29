# Nano independent retrieval at 8K · 28 December 2026

**The raw six-digit requirement failed on every generation.** The
separately registered visible-answer test passed on all four new
prompts in both workers. All 349 generated token IDs, including the
reasoning spans and natural stops, matched across chunk sizes. The
largest chosen log-probability difference was zero. This is a result
for four registers at 8K with one active request. Leave #62 open.

## Original raw-answer test

Job 12653 stopped after its first worker. Each raw response included
a reasoning block before the correct six digits. All four failed, so
the 256-row follow-up on these prompts did not run.

### Reproduction

[Issue #150](https://github.com/n1024829/vllm-mi250/issues/150) uses a
different task from the forced synthetic continuations in #92.
On one MI210, job 12653 ran the #92 worker at `9669bd5` with
`scripts/nano_retrieval.py` at `61bca06`. Local integration
`0da35de8703ceb0acf62c489f5f8e20989af2979`, runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel SHA-256
`e81bd779767fff95d8d5d77788cc0deb9a9b10876a399c709cdb0703c2c37f1a`.

Use the sealed Nano model and Tekken v15 tokenizer from the 4K controls.
Run the ordered eager target on one request at a time with the long
context selector set to 8192, 512 batched rows, scalar index, graph,
prefix caching, accelerated prefill and MTP off. Run all five short
controls. Build all prompts using `fixtures(tokenizer)` before any
retrieval. Compare the digest of each token list. Clear all 72 caches
between requests. Greedy generation allows EOS and at most 128 new
tokens. Do not truncate a prompt or force a response.

The register assigns a code to each unit and bay. Nearby entries can
share either part of the key. Each requested pair occurs once in the
register, each expected answer occurs once in the complete user
message. The middle substitution changes just the answer digits.
The offsets below are zero-based, in a total of 8,064 prompt tokens.

| Case | Offset | Prompt SHA-256 prefix | Generated with EOS | Raw exact | Visible diagnostic | TTFT s | Decode t/s |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: |
| Early | 836 | `630885fa552052` | 82 | Fail | Correct | 149.296 | 4.901 |
| Middle | 4,028 | `ca8913db12615c` | 106 | Fail | Correct | 147.611 | 4.902 |
| Late | 7,220 | `a797347874f4e6` | 89 | Fail | Correct | 147.882 | 4.899 |
| Substitution | 4,028 | `174bfb53187abf` | 87 | Fail | Correct | 147.624 | 4.901 |

Times are single instrumented observations. The first decode input at
length 8,065 checked all eight sparse attention layers against CPU.
All 32 selected index sets matched exactly. Attention outputs passed
the #92 bounds of 0.002 absolute and 0.01 relative tolerance. Peak
Torch allocation was 57,869,929,472 bytes, with 710 committed blocks
and 5,278,531,584 mapped bytes. The fresh one-request 4K rollback
passed all five controls and reported 58,152,810,496 allocated bytes.
Slurm recorded failure 1:0 after 19m35s as expected for the raw gate.

The visible diagnostic inspected the locked vocabulary bytes of the
two tokens between the closing marker and EOS. These were the six
requested digits. This observation was made after the failure. It
does not change any original grade.

## Separate prospective visible-answer check

[Declared protocol](https://github.com/n1024829/vllm-mi250/issues/150#issuecomment-8148959810)
uses `fixtures(tokenizer, version=VISIBLE_VERSION)` with a different
key, answer set and seeded register. Retain the raw grade from
`correct` and independently require `visible_correct` on all four
requests. The second grade requires one complete nonempty reasoning
span, no other special tokens and exactly the requested six digits
after trimming outer whitespace, followed by EOS. No constrained
decoding, prefix or post-hoc search for a number.

Keep the same engine, tokenizer, limits, controls and sparse checks.
Proceed to a fresh 256-row worker only after four visible passes at
512. Compare the original prompt hashes, every generated ID, stops
and chosen log probabilities, including the reasoning tokens. Require
the same answers with absolute score gaps at most 0.10 nat. Restore
4K in a fresh worker even on failure. Keep the two verdicts separate.

### Visible answers and cross-chunk agreement

Step 12703.0 completed with exit 0 in 32m38s on 28 December.
One MI210 ran the ordered eager worker and a separate MI210 in the
same Slurm allocation ran other diagnostics. The step used #92 at
`2780b12` with the fixture and grader from `d736e57`. Private revision
`647f146da3a4215bf6d06c02413984713e140b13`, same image as 12653,
wheel SHA-256
`37377691406caf55e7d0c385a5ec4f482f04e77d7ed4f301ff85b586fe118997`.
The independent check replayed the grade from locked vocabulary bytes.
Both workers passed the five controls. All four prompt hashes matched
across workers and differed from the first study. The score check
includes every generated ID, with a predeclared limit of 0.10 nat.

| Case | Offset | Prompt SHA-256 prefix | IDs including EOS | 512 TTFT s | 256 TTFT s | 512 decode t/s | 256 decode t/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Early | 836 | `5ba164b0fd11ca` | 72 | 151.191 | 153.331 | 5.122 | 5.111 |
| Middle | 4,028 | `90be31dff91249` | 100 | 149.658 | 151.973 | 5.115 | 5.122 |
| Late | 7,220 | `214eb497a62a1d` | 92 | 149.825 | 151.874 | 5.149 | 5.116 |
| Substitution | 4,028 | `ab7ac00566f98c` | 85 | 149.614 | 151.875 | 5.121 | 5.113 |

The eight sparse layers on the first decode input passed the same
CPU selection and mixture checks on all eight requests. Maximum
absolute error was 0.0078125 under the combined absolute and relative
tolerances above. The middle substitution changed the answer as
required. Each response contained exactly one reasoning block, the
six requested digits and EOS. All eight failed the raw grade.

| Chunk | Peak allocated bytes | Committed blocks | Mapped bytes | Minimum free bytes after request |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 57,869,929,472 | 710 | 5,278,531,584 | 4,636,803,072 |
| 256 | 57,482,099,712 | 837 | 6,224,347,136 | 4,131,389,440 |

The two workers reserved different cache pools under the same memory
policy. Times are diagnostic single observations in the required
512-then-256 sequence with CPU checks. They do not establish a speed
comparison. A fresh worker with the 8K override removed restored the
4K limit, passed all five controls and reported a 58,152,810,496-byte
peak. Serving behavior and the default context limit are unchanged.
