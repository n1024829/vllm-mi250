# M2.30 · Nano residual writers in graph decode · 22 December 2026

Integration of [M2.18](https://github.com/n1024829/vllm-mi250/pull/3) at
`af6987a` and [M2.29](https://github.com/n1024829/vllm-mi250/pull/16)
at `5024dfa`, with the [M2.19 reference](2026-12-22-nano-c4-reference.md) at
`7a16219`. Retain both independent diagnostics. Recheck any later
dependency changes before device tests or review. No GPU evidence yet.

## Admission

Use the [sealed 4K kit](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline)
and this branch's installed wheel in the pinned image. Keep TP1, BF16, 512 scheduled
tokens, 4,096 positions and no speculation or prefix caching. Configure the
eager host before startup. All flags below have prefix `VLLM_CDNA2_NANO_`.
The 4K target must be enabled. C4 needs both `C4=1` and four scheduler slots.
Keep the usual two slots for C1. No production profile changes.

| Diagnostic | GRAPH_4K | FUSION | GRAPH_WRITER |
|---|---|---|---|
| Eager reference | 0 | off | 0 |
| Eager writer | 0 | c1=b64w1,c4=b128w2 | 0 |
| Graph reference | 1 | off | 0 |
| Graph writer | 1 | c1=b64w1,c4=b128w2 | 1 |

Set `C4_REFERENCE=1` only for the unfused four-slot eager reference.
Omit the c4 assignment on a two-slot engine. The explicit graph writer switch
prevents two experiments from combining accidentally. The graph stores its
own policy. Warm up and capture again whenever the active row count changes.
The 128, 2,048 and 4,096 attention buckets still select distinct body captures.
C2, C3, mixed prefill, padded rows and ordinary observed forwards use the
unfused writer. No host metadata read occurs inside the writer capture.

The [existing kernel](../../src/vllm_cdna2/models/mistral5_nano/ordered_writer.py)
retains separate FP32 multiplies and one BF16 store. Eager dispatch increments
`fusion_calls`. In graph mode, `decode_graph.writer_counts` separates warmup
and capture launches from the writer nodes submitted by successful graph replay.
Those counts do not measure execution time. An incomplete capture poisons the
engine. Never retry its partially updated state.

## CPU checks

The local fixture simulates four live rows, drain to two, then three, one
and back to four. It checks synthetic BF16 words, policy isolation, prefill
and invalid slots, missing writer calls, clean restart and restored controls.
A separate trace fixture exercises route, cache and recurrent state fingerprints.
The 14-writer geometry search produced six candidates per width. These tests
cannot establish real capture support, device arithmetic or a speed gain.

Repeat all three CPU tiers in the [pinned environment](../guides/testing.md).
Save the verified [offline search](2026-12-21-nano-offline-search.md) report
outside Git. The writer, selector, interpreter and search sources are unchanged
from M2.18. Keep the original report and check the current source hashes.

~~~sh
python -m vllm_cdna2.models.mistral5_nano.offline_search --verify > "$SCREEN"
~~~

## Device sequence

Run only as Slurm jobs. Start after unfused M2.19 capacity and M2.29 graph
parity. Reserve ten minutes on one allocated MI210 for the standalone M2.18
probe. Run from the checkout inside the pinned runtime with the matching
installed wheel and an external ten-minute limit.

~~~sh
VLLM_CDNA2_ENABLE=0 HF_HUB_OFFLINE=1 python -m scripts.mi210_nano_writers \
  --approved-synthetic --screen "$SCREEN" --wheel "$WHEEL" --sha256 "$WHEEL_SHA256" \
  --stop-epoch "$(( $(date +%s) + 590 ))"
~~~

Reject any changed BF16 word, failed control or missing completion. Then run
the [untimed comparison](../../scripts/nano_graph_writer.py) on one allocated
MI250 die. Expect 60–90 minutes per four-launch comparison including weight
verification, with an external limit of 120 minutes per width. Use the locked
checkpoint, matching tokenizer mount, wheel and manifest and a new private
directory for each campaign. The first choices are geometry candidates.
Run once with `ROWS=1 WRITER=b64w1` and again with `ROWS=4 WRITER=b128w2`.

~~~sh
set -eu
mkdir "$OUT"
arm() {
  python -m scripts.nano_graph_writer run "$MODEL" "$KIT" "$MANIFEST_SHA256" \
    "$ROWS" "$1" "$OUT/$2.json"
}
arm off a1
arm "$WRITER" b1
arm "$WRITER" b2
arm off a2
python -m scripts.nano_graph_writer compare "$OUT/a1.json" "$OUT/b1.json" "$OUT/b2.json" "$OUT/a2.json"
~~~

Require exact IDs and stops and at most 0.10 nat per committed token against
the eight-decision oracle. C4 reverses arrival order after cache reset.
Each launch needs six cold and seven warm body and vocabulary replays.
The tracing callback records stable device tensors inside capture. A device
counter must advance for each decode. After each step, compare byte digests
for all 44 block outputs, 28 route tensors and live state across 40 cache
layers, plus completion and score digests across all four processes.
Stop on any mismatch, allocation failure, missing report or timeout.

Run [M2.29](2026-12-22-nano-c4-campaign.md) and the unfused M2.19 reference
on the same integrated wheel before the full writer comparison. Keep the
unfused and writer summaries separate. After the trace passes, run the
extended writer check with a fresh output folder on one MI250 die.

~~~sh
python -m scripts.nano_c4_campaign "$MODEL" "$KIT" "$MANIFEST_SHA256" "$EXTENDED" \
  --writers c1=b64w1,c4=b128w2
~~~

This instrumented screen cannot qualify full serving. Require the extended
M2.29 and M2.19 checks on the integrated candidate, including cancellation,
drain and refill, both orders, long prompts, HTTP and memory headroom. Allow
another 90–150 minutes per policy after parity. Before any performance claim,
remove tracing, keep replay in both arms and record warm TTFT, per-user and
aggregate decode rates, tails, peak memory, median and range in both orders.
Report the commit, wheel and image digests, hardware, fixture IDs, launch
order and measured dispatch. Unset GRAPH_WRITER, FUSION and C4. Restart the
two-slot engine with empty caches. Check health, known output, C1 replay and
zero writer counts. Restore the previous wheel and profile on failure.
