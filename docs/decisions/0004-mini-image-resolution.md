# ADR 0004 · Bound Mini image inputs and inspect larger drawings in the client

**Proposed · 1 January 2027**

## Decision

The CDNA2 plugin accepts bounded still images. An optional client owns document rendering, region selection and page coordinates. This keeps PDF dependencies out of the serving runtime and lets an operator inspect a drawing larger than the native image limit. The [roadmap](../../ROADMAP.md#larger-images-and-technical-drawings) lists qualification targets. The existing text defaults stay unchanged.

## Size the request

In the [pinned processor](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/inkling2/processing.py), a partial 40-pixel cell is padded. For width W and height H, the decoder receives V = ceil(W / 40) × ceil(H / 40) visual positions plus one marker per image. The [encoder](../../src/vllm_cdna2/models/inkling2/backend/vision.py) processes four 20-pixel patches per cell and one classification token per image before merging.

| Input in pixels | Visual positions | Encoder rows | Intended test |
|---|---:|---:|---|
| 640 × 640 | 256 | 1,025 | Initial single-image control |
| 1280 × 1280 | 1,024 | 4,097 | Detail crop |
| 1920 × 1080 | 1,296 | 5,185 | Desktop screenshot |
| 2048 × 2048 | 2,704 | 10,817 | Proposed overview ceiling |
| 3840 × 2160 | 5,184 | 20,737 | Wide high-resolution input |
| 4096 × 4096 | 10,609 | 42,437 | Proposed native ceiling |

Bound each side, decoded pixels, image count and the combined padded positions before allocating patches. Include markers, chat formatting, text, output and any speculative reserve in admission. Reject overflow explicitly. Never silently shrink or stretch the supplied image. A 4096-token context cannot hold the largest two examples. Test a larger context separately, starting with 16,384 tokens if supported.

Match the processor, launcher, scheduler and profiling limits. Verify the largest real input and its workspace on MI210. Small dummy images and decoder capacity alone cannot establish that the encoder fits. Full attention work grows quadratically with encoder rows per image. Measure actual latency before choosing a kernel or a batch size.

## Inspect a drawing

- **Overview.** Preserve the source and page transform. Fit the long side within the active profile, aiming for 2048 pixels after qualification. Avoid upscaling small originals. Extract embedded text positions and vector geometry where available.
- **A specific question.** Give the model a bounded region tool with page number, a box in declared page coordinates and a requested resolution. Render from the vector source or crop the original raster. Aim for 1280–2048 pixels per detail when supported. Return the box and scale with each crop. Use sequential calls until joint requests qualify.
- **A full inventory.** Start with 1280 or 1600 pixel tiles and 15–20% overlap. Map observations back to the page, reconcile duplicate detections by position and content, and flag gaps or conflicts. Keep an overview for relationships across tile boundaries. Tile encodes lack full-page attention and need their own quality evidence.

Limit pages, decoded bytes, tool calls, tiles and total visual work. Preserve source references for critical dimensions. Show ambiguous readings with a crop for human verification. Never infer a missing tolerance from a low-resolution overview.

## Qualification and rollback

Apply [publisher precision](0001-preserve-publisher-precision.md#inkling-2-mini-vision-weights) and the [image checks](0002-numerical-qualification.md#inkling-2-mini-image-input). Qualify each resolution, sampler and concurrency combination separately. Scope embedding reuse to authorised sessions and compatible pixels, preprocessing, model revision, layout and dtype. Bound retained bytes and invalidate on incompatible changes.

Disable reuse and batching independently, purge affected state and replay serial uncached inputs. Restore the smaller qualified profile or text-only serving on failure. Revisit the proposed limits when measured drawing accuracy, memory or latency justifies a change.
