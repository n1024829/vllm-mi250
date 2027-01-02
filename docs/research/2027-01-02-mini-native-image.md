# Mini native image admission, 2 January 2027

[The 16K candidate](../../configs/mini-image-4096-16k.yaml) is a CPU-tested
experiment on the 2048-pixel branch. Keep #458 device qualification as a
prerequisite. This profile has no GPU capacity or output claim.

Use `target_profile="mini-image-4096-16k"` with an explicit
`max_model_len=16384` in the Mini launcher. The profile admits one still
image, one active sequence, one TP1 target and 512-token chunked prefill.
The loader budget is 16,777,216 pixels. The Mini processor checks both
axes against 4096 before padded patch creation. No resampling, processor
cache, prefix reuse, speculative decoding or vision graphs are enabled.
Reject larger images and requests for multiple images. Original bytes
remain subject to the media loader before Mini checks individual axes.

| Source pixels | Visual positions | Encoder rows | Other prompt tokens with one output |
|---|---:|---:|---:|
| 2560 × 1440 | 2304 | 9217 | 14078 |
| 3440 × 1440 | 3096 | 12385 | 13286 |
| 3840 × 2160 or rotated | 5184 | 20737 | 11198 |
| 4095 × 2161 | 5665 | 22661 | 10717 |
| 4096 × 4096 | 10609 | 42437 | 5773 |

Round each dimension up to a multiple of 40. The product of the tile
counts gives the visual positions. Add one marker and include every chat
template token in the remaining budget. Each extra output token costs one
of the other prompt tokens. Encoder rows include four patches per position
and one class row.

## Profiling failure and repair

The first runtime check passed real 4096 image preprocessing but failed
profiling. The pinned upstream dummy builder ignored both 4096 overrides
and supplied 2048 × 2048. That would profile 2704 visual positions.
The Mini builder now requests a real full-size dummy only for the explicit
4096 profile. The smaller profiles retain upstream behaviour. The regression
test reproduces the upstream cap and checks the actual profiling grid,
patch tensor, encoder compute and cache budgets, refusal with chunking
disabled and rejection at the full prompt limit.

## Remaining device gate

After #458, run `python -m tests.helpers.mini_image_reference --native`
in the locked #447 component environment. A single full square FP32
score tensor across 16 heads would take 107.34 GiB. The reference
bounds each score tensor to 1.30 GiB by taking up to 512 queries at
a time against **all** keys. This is a per-tensor estimate. The implementation
under test still uses stock attention. Verify 422 BF16 tensors, 23 non-causal
calls, exact normalized patches, exact merge placement and worst per-row
relative L2 at most 0.05 for the encoder, projection and merged inputs.
Stop on failure.

Separately verify actual full-size server warm-up and upstream media
rejection before heavy allocation. Require two clean device passes,
#456 held-out answers, time to first token, throughput, memory, full
context, cancellation, recovery and rollback to the smaller qualified
image profile and text. Do not combine with other experimental modes.
