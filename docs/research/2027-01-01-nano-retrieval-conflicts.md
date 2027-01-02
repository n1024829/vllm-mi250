# Nano at 16K copied the requested entry but kept listing other codes

[Issue #389](https://github.com/n1024829/vllm-mi250/issues/389) remains blocked at 16K.
Both capped responses in [MI210 12861](2026-12-29-nano-retrieval-pairs.md)
contained the correct entry among unrelated codes. Neither response closed its
reasoning segment or delivered a visible answer. Keep the 4K serving limit.

## What the saved decisions establish

On 1 January 2027 the CPU readers reproduced the two manifests, response
digests, original grades, dispatch counts, memory checks, Slurm outcomes and
fresh stock 4K rollbacks. Re-encoding with the [locked Tekken file](../../tests/fixtures/nano-4k/nano-plan.json)
reproduced all eight 16,256-token prompts. Both studies used a single MI210,
TP1, greedy target only, no prefix reuse, cleared state and a 512-token cap.
The linked reports give the image, wheel and integration revisions. Neither
study tested a 32K input.

| Job and input | Visible | Raw | First requested code, output tokens | Reasoning close | Finish |
|---|---:|---:|---|---|---|
| 12861 early | 0/1 | 0/1 | 113–114 | absent | cap 512 |
| 12861 early swap | 0/1 | 0/1 | 97–98 | absent | cap 512 |
| 12861 middle, late, late swap, middle swap | 4/4 | 0/4 | 37–38 each | 96, 96, 97, 82 | EOS 99, 99, 100, 85 |
| [13042](2026-12-31-nano-matched-placement.md) middle, early | 2/2 | 0/2 | 37–38, 35–36 | 89, 87 | EOS 92, 90 |

Output positions start at one. Use the original [trace and grading checks](../../scripts/nano_continuation.py).
The visible grade requires the delimited reasoning segment, exact trimmed
digits and natural EOS. The raw grade allows only the trimmed answer before
EOS. Report both independently. The [earlier 128-token failure](2026-12-29-nano-prefill-16k.md)
also stands even though a separate continuation stopped at 141.

To reproduce the diagnostic, map each isolated run of six ASCII digits in
decoded output to the unique zero-based record index in its own register.
Treat special tokens as separators. Both failures began with indices
**20, 49, 42, 43, 115, 41**. Entries 20 and 49 shared the requested unit
but had other bays. Entry 115 was the target. Each output copied the
complete requested key and value once. In both, the characters immediately
before and after that literal differed from the register. In all six visible
successes the first code was correct and the requested code appeared four times.

At the first occurrence of the requested digits, subtract the runner-up
log probability from the winner's for each of the two digit tokens. The
margins were 13.521 and 14.846 nats for early, 12.564 and 12.987 for its
swap. Neither closing token 35 nor EOS 2 appeared in either position of
the saved top two on any of the 1,024 decisions across the two failures.
These are conditional margins during copying. They cannot establish final
answer selection or bound numerical error. See the [earlier swap analysis](2026-12-30-nano-early-swaps.md)
for the first divergence before the digits.

All 64 first-decode sparse comparisons across the two jobs passed. The
receipts cannot establish which records were selected later or rule out
execution errors over the full history. The matched early success had seven
earlier same-unit entries, versus four for the failing register. Their
presence alone cannot explain the failures. Key, distractors and register
also differed between studies.

## Frozen diagnostic for the next available MI210 slot

Test whether moving two same-unit distractors ahead of an early target
changes which code appears first and whether the model finishes. Use
[four new registers](../../scripts/nano_register_conflicts.py) with 1,157
entries each. Within each pair, exchange whole equal-bay records at
20 ↔ 220 and 49 ↔ 249. The before arm has two same-unit distractors
before the target, the after arm has zero. Each exchange moves both the
unit and its associated code. Preserve every bay position, register
inventory, query and target at entry 115, zero-based answer offset 1,648.
There are four independent registers and eight paired histories.

Rebuild the digest of the mapping from case name to prompt SHA-256
and offset using the repository digest function. Require
`af66105f93afdb969eb4367c8c7e876fe041f639d9aa2ca79ca6ce7c36ab0e13`
and the following execution order before generation.

| Case | Token array SHA-256 |
|---|---|
| 727_before | `65f133be02d4b147bb1cc1f010ec7bd258b7bef5476faa64415cace26cb40e64` |
| 727_after | `0bf0d9e00b0442e10e3c819916f2e826f4565a4e434489a367ef0e07b8ffadee` |
| 748_after | `90de226ec4f9021c4e312155902ceef083701f79e6693693ca325fc9754e4a8b` |
| 748_before | `195f173c0ba12d78959cf8610a641acd246c098395a6d67f8a40c0176dac536d` |
| 762_before | `753c06f63ec9d50fafaf1ba0e4103493e238e5e2eec9c092f10ec3203499ebc4` |
| 762_after | `a9c33c86d357f2748c992bfa2cc5d7013400f3aba61d575875cc89a75cf50a07` |
| 791_after | `7b909920992adbb2867f2250ab9736ee6e32b9d4c67ab6c21a48e5f2a07b3ba0` |
| 791_before | `258c4dfb03a76f7547e72a1955eac38c5a3387758ca28e15c0987ebf4db7cdb1` |

Use the 13042 ordered eager settings above, 32,768 worker headroom, one
request at a time, 31 chunks of 512 plus 384, no retry. Check five short
controls, clear state for every input and verify 1,280 prefill, 3,072 QKV,
1,792 streamed expert and 2,560 signed panel calls per case. Require the
eight first-step CPU sparse sets to match exactly and attention to meet
the existing elementwise absolute 0.002 and relative 0.01 tolerances.
Stop on broken dispatch, missing evidence, state or memory failure,
unexplained drift or warm first-token time above 95 seconds. Retain all
failures. Restore bindings and verify fresh stock 4K short controls.

Require 8/8 exact visible answers with natural EOS at the unchanged cap.
Record strict raw grades, caps and stops separately. Compare the first
code, requested code count and closing-token ranks within each pair,
reporting ranks beyond the saved top two as unknown. These observations
cannot rescue any miss. Even a clean diagnostic cannot supersede the
independent failures or qualify a length. Keep 32K and longer tests
blocked pending 16K resolution and the applicable [#105 checks](2026-12-28-nano-quality.md)
under [ADR 0002](../decisions/0002-numerical-qualification.md). No change to
inference, serving, speculation or defaults.

## Reading the diagnostic

Use `diagnose(row, answer, token_bytes)` with the locked Tekken vocabulary's
raw bytes for each ordinary token. It validates the complete greedy trace
before scanning for isolated six-digit ASCII runs. `first_code` preserves
leading zeroes and unregistered codes. Only a missing run gives `None`.
`requested_count` includes reasoning and visible output. For each decision
in order, `close_ranks` and `eos_ranks` report 1 for the winner, 2 for the
runner-up or `None` for unknown. Use the original grades for every verdict,
including capped histories that contain the requested code.
