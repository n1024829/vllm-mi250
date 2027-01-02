# Mini repeated image questions, 2 January 2027

The [4K image control](../../configs/mini-image-4k.yaml) already has an
encoder cache. Keep one dedicated engine per authorised session for this
experiment. No new cache, document storage, Mooncake or serving changes
are needed for the first comparison.

## Observations

In [MI210 run 13320](../models/inkling2-mini.md#chat-results-on-1-january-2027)
at `079d0ce`, the eight graded requests on each fresh image server each
encoded 96 BF16 rows. After cancellation of a red request, both servers
encoded another 96 rows on the blue repeat and **zero** on the red repeat.
The red answer and output IDs matched the original with a natural stop.
This counts encoder events between the recorded worker add and release.
The 4K run disabled decoder prefix caching. Both logs reported a 27.3%
aggregate MM cache hit rate. That counter cannot identify which requests
avoided encoding. The repeated questions were identical.

A separate [256K diagnostic in #537](https://github.com/n1024829/vllm-mi250/pull/537)
at `58d13e16` failed in job 13427. Moving the red image from offset 4048
to 64 produced zero decoder KV hits and zero encoder calls. This violated
the original cold-encode assertion. The image key and patches matched
and the answer was red. Processor caching was disabled but decoder prefix
caching was enabled. Preserve the failed verdict. Neither run measures
a different-question speedup.

## Pinned CPU checks

Run the following inside the pinned vLLM 0.35.0 CPU runtime with this
checkout available. The 2 January run used image digest
`sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.

```sh
python -m pytest --tier runtime_cpu tests/runtime_cpu/test_mini_image_cache.py tests/runtime_cpu/test_processing.py
```

All 11 cases passed. Tests use the pinned renderer UUID rule, Mini image
processor, processor-only cache and scheduler encoder manager. The two
question suffixes use different token IDs. The table shows the second
lookup for identical pixels, without caller UUIDs.

| Processor budget | Prefix caching | Processor hit | Encoder manager hit |
|---|---|---|---|
| 0 | Off | Disabled | No |
| 64 MiB | Off | Yes | Yes |
| 0 | On | Disabled | Yes |

With both disabled the renderer generates a fresh key per item. Enabling
either allows content keys. Clearing the processor cache leaves an encoder
entry available. Changing one pixel, crop, layout, model identifier or
processor options changed the key in the tested cases. Explicit identical
UUIDs gave the same key even for different pixels. Use trusted loaded PNG
bytes and omit UUIDs. Never key by URL. A decoder cache salt does not
scope the encoder manager, which indexes the image identifier.

Under pressure the scheduler kept a shared entry alive after one owner
released it, evicted the unreferenced entry first and cleared all entries
on reset. A new manager missed even when content keys agreed. These
checks cover bookkeeping. They do not execute HTTP cancellation, IPC,
device allocation or embedding computation.

## Bounded MI210 comparison

Use the #447 one-image 4K TP1 BF16 control with prefix caching off in
both arms. Pass `--mm-processor-cache-gb 0` for the uncached arm and
`--mm-processor-cache-gb 0.0625` for the bounded reuse arm. The latter
budgets 64 MiB per cache copy, up to 128 MiB for one API process and one
data-parallel engine under the pinned replication rule. The observed 512
encoder row limit can hold five 96-row images or two 256-row images.
At width 2304 and BF16 this is 2,359,296 bytes of logical row payload.
Measure actual retained storage, allocator peaks and KV capacity separately.
Freeing a request makes unused entries evictable. They can otherwise
survive until shutdown. Drain and destroy the worker, engine and API
processes between sessions, revisions, settings, layouts or dtype changes.
Use the same teardown for purge. Keep the text-only profile for rollback.

1. In fresh processes ask for the square colour, then ask what colour
   fills the centre. Repeat with blue, a changed PNG fetched from the
   same fixture location, and a crop. Require cold misses on both arms,
   a warm encoder hit only in the reuse arm and zero decoder KV hits
   throughout. Count processor hits, scheduler references and actual
   worker encoder calls independently.
2. Compare each question with its own uncached control. Require exact
   embedding rows, prompt and answer IDs, correct colour and natural
   stops. Check two simultaneous readers, cancellation of one reader,
   release, pressure beyond 512 rows, eviction, slot reuse, purge,
   session and revision restart, invalid requests and text rollback.
   Stop on drift or stale data.
3. Only after passing correctness, repeat in both fresh launch orders.
   Record cold and warm latency distributions, medians and ranges,
   retained memory and available capacity. Keep the original profile
   unchanged. No live different-question comparison has run yet.
