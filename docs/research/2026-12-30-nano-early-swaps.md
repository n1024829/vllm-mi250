# Nano at 16K reproduced both early entries but never finished the answers

On [job 12861](2026-12-29-nano-retrieval-pairs.md) each early response
contained the exact requested key and its six-digit value, including
the changed value after the swap. Each occurrence was inside an
unfinished reasoning block. Neither response delivered a final answer.
The [original test](https://github.com/n1024829/vllm-mi250/issues/260)
still failed with 4/6 visible and 0/6 raw passes. Keep 16K retrieval
unqualified.

## What changed when only the answer changed?

Each prompt has 16,256 tokens and 1,157 entries. Rebuilding the
[fixtures](../../scripts/nano_register_pairs.py) verified that only the
two tokens encoding the six digits changed in each pair. The first
changed input offsets are 1,648, 8,130 and 14,598, zero based. Output
positions below are one based, including the opening delimiter.

| Placement | Common output prefix | First different choice | Changed chosen scores | Max absolute change, nats | Changed second IDs | Margin at divergence, original / swap in nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 62 | 63 | 59 | 0.488691 | 9 | 0.034489 / 0.112431 |
| Middle | 36 | 37 | 32 | 0.153839 | 2 | 12.499818 / 13.722017 |
| Late | 36 | 37 | 35 | 0.135915 | 3 | 12.928888 / 13.320397 |

Compare the saved chosen log probabilities and runner-up IDs only
while tokens match. At the first disagreement, subtract the runner-up
log probability from the winner's within each run. Early reversed
the same two candidates well before emitting the digits. Middle and
late first diverged on the first token of the answer itself. The score
changes compare **different inputs**. They measure sensitivity to
the swap and provide no estimate of numerical error.

## What appeared before the stop or cap?

Count standalone runs of exactly six ASCII digits, including repeats.
Special tokens separate runs. Require an exact copy of the complete
requested register entry at the first match. In all six outputs the
paired alternative occurred zero times and every detected code belonged
to that prompt's register. No generated text is reproduced here.

| Placement | First matching digits | Requested occurrences | Other code occurrences | Repeated 16-token windows | Finish | Visible |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Early | 113–114 | 1 | 35 | 0 | Length 512 | Fail |
| Early swap | 97–98 | 1 | 33 | 28 | Length 512 | Fail |
| Middle | 37–38 | 4 | 1 | 0 | Stop 99 | Pass |
| Middle swap | 37–38 | 4 | 1 | 0 | Stop 85 | Pass |
| Late | 37–38 | 4 | 2 | 0 | Stop 99 | Pass |
| Late swap | 37–38 | 4 | 2 | 0 | Stop 100 | Pass |

For each output subtract the number of distinct overlapping 16-token
windows from the total. No output ended with two identical consecutive
blocks of any positive length. As a follow-up, map the detected codes
to register indices. The requested code came fifth on both early runs
and first on all four later runs. The longest sequence of codes in
consecutive register order was 31 for early and six for early swap.
The two early failures share excessive listing, with different degrees
of literal repetition.

## Limits and next test

Copying the right entry among many does not demonstrate that Nano
selected it as the answer. The first-step sparse checks verified
implementation agreement at eight layers on each request. They did
not record which entries were selected throughout generation or show
what caused the listing. There was only one key per depth, so placement,
key and distractors are confounded. These exploratory observations do
not justify changing decoding, grading or the output cap.

The cheapest new placement comparison is a fresh register with a
single new target key. Exchange its complete entry with a same-length
distractor between early and middle positions. Freeze the two prompt
hashes, hold the query and all other entries fixed and keep the same
512-token cap and stop rules. Record the visible and raw grades
separately from entry occurrence. A middle-only success would motivate
replication with independent keys and reversed launch order. Two cases
cannot qualify a context length.

## Evidence and rollback

[Issue #307](https://github.com/n1024829/vllm-mi250/issues/307) used
CPU analysis of the original six private decision histories only.
Rechecked the original job, log and output digests, prompt manifest,
score and top-two alignment, finish, grading and 4K rollback. The
original MI210 job at `d9e61d86422f75bcfb25691c66c396584e9e5ea5`
remains failed with exit 1. Its image, wheel and memory measurements
are in the [original report](2026-12-29-nano-retrieval-pairs.md).
The [tokenizer lock](../../tests/fixtures/nano-4k/nano-plan.json) and
manifest SHA-256
`7b5232ae9026bc5ecb84aaa605617b6f9623075706d88843e3d702a35ff7a31d`
matched. Independent counts checked window repeats and exact answer
spans. Exhaustive suffix checks covered 2,046 short binary sequences.
All 18 truncated traces were rejected. No new generation, timing claim
or runtime change. Removing this report leaves serving unchanged.
