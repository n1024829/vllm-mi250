# Mistral 5 Flash on one MI210 · 27 December 2026

## First device result

Job 12421 ran [the two initial checks](2026-12-26-flash-mi210.md) on one AMD Instinct MI210 for 3 minutes 31 seconds. It used commit `76fc162ef7fd8af9825c7ed89f5f4aa809aff4ce` and wheel SHA256 `517996f390b18b939d2b3d71271b7689c560b27d8904b7e33971dad6d69b8464`. Both sampled target layers matched CPU exactly, including the ten ordered layer-5 experts. Peak allocated memory was 942,684,160 bytes. These were independent synthetic inputs.

The job failed in the full draft. Hidden relative L2 reached 0.0102116484 against the 0.01 limit, with maximum absolute difference 0.203125. The original exception did not identify which step or operation first diverged. Keep that failure open until a device rerun passes. No threshold changed.

## Candidate

Commit `878c96157af13e7a9104a43dfb99f4fd0f4b755c` uses wheel SHA256 `0ad46418ed001af17a197ce31d108d4d3a47e5966006669ea40ab948e8ef2c55`. Both runs use image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, PyTorch 2.13.0+rocm10.1.0, AVX2 and one OpenBLAS thread.

- Dense BF16 matrix-vector products use [eight FP32 accumulators](../../src/vllm_cdna2/models/mistral5_nano/ordered_mv.py) per row. On this CPU the reduction restarts every 4,096 columns. Sum the panel results in FP32 before rounding. Packed MXFP4 experts use the [four-accumulator kernel](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py) on a compact bank in the selected order. No checkpoint conversion or expert pruning.
- The CPU interpreter matched one eight-row FP32 tile at each of seven reduction widths from 1,536 to 22,528. Both expert directions matched the interpreter's truncated BF16 store convention. Device round-to-nearest still needs checking. Four dense and two packed specialisations compiled offline for gfx90a.
- A CPU rehearsal split the actual full draft projections into those panels, retaining CPU packed expert execution. All three tokens, 30 ordered expert selections, hidden states and KV rows matched the CPU control. Maximum logit difference was below 0.00000859. This isolates a candidate arithmetic change. It cannot establish the cause of the earlier GPU failure.

## Bounded target generation

A new private Linux history used the [M3.1 procedure](2026-12-22-flash-history.md) at eight threads with tiktoken 0.14.0. All four positions reproduced offline on Linux. Its manifest and hidden hashes differ from the original Windows history. Keep the two fixtures separate. The single eligible depth-one CPU proposal was rejected. This sample is too short to estimate acceptance.

Capture the 56 physical layer outputs and 36 ordered routes at each position only after the two CPU implementations agree. During generation, start with the prompt and feed back the generated greedy IDs. Compute the full gate before loading the selected ten experts per routed layer. Abort on a route mismatch or missing range. Check all layer outputs, hidden rows, logits, greedy decisions and the final range inventory against the private references. The command cannot download weights.

The installed wheel completed the CPU stream offline. All 224 residual outputs, all four hidden rows and every logit in three full-vocabulary decisions matched exactly. All 144 ordered ten-expert routes and all three generated IDs matched. The largest selected log-probability error against the independent scan was below 0.00005934 nat. The target inventory covered 1,044 cached ranges totalling 38,046,953,850 bytes. Each position used 31,026,464,848 logical layer bytes including repeated weights. This count excludes embeddings, readout and workspace and does not measure peak memory or transfer bandwidth.

Use the installed wheel and fresh private output paths. The first two commands run on CPU. The last two require one MI210 Slurm allocation.

~~~sh
module=vllm_cdna2.models.mistral5_flash
manifest=cf550859e375507a8cc9e50fe51a11e6c07563b60e8b60a025f01e5a734eef34
layers=73adb440808b053063741023021055718ff6d73a3b015471985f58898a3639ad
python -m "$module.stream" "$FLASH" "$HISTORY" "$PRIVATE/layers.safetensors" \
  --mode capture --manifest "$manifest"
ref=(--manifest "$manifest" --reference "$PRIVATE/layers.safetensors" --sha256 "$layers")
python -m "$module.stream" "$FLASH" "$HISTORY" "$PRIVATE/cpu.json" --mode cpu "${ref[@]}"
python -m "$module.mi210" "$FLASH" "$PRIVATE/draft.json" --mi210 --mode ordered
python -m "$module.stream" "$FLASH" "$HISTORY" "$PRIVATE/stream.json" --mode ordered "${ref[@]}"
~~~

Job 12458 requests one MI210 for up to 40 minutes. Require exact ordered routes and greedy IDs, relative L2 at most 0.01, maximum absolute logit error at most 0.1 and absolute selected log-probability error at most 0.1 nat. If an ordered check fails, repeat that check with `--mode assisted` to isolate state arithmetic. Assisted execution keeps the dense, gate, packed expert and vocabulary products on GPU and computes small state operations on CPU. An assisted result cannot clear an ordered failure.

Serving stays disabled. Return to offline CPU replay by omitting the device commands. No timing comparison, throughput, general prompt coverage or serving qualification is claimed.

## Ordered retry result

Job 12458 ran the candidate above on one MI210 for 8 minutes 57 seconds. The ordered draft matched all three synthetic token IDs and all 30 ordered expert selections. At step 2 (zero-based), hidden relative L2 reached 0.01282112 against 0.01, with a maximum absolute error of 0.15625. This failed the screen.

The assisted draft matched all three IDs, all routes and every KV word. Worst hidden relative L2 was 0.00006342, maximum logit difference was 0.00070239 and peak allocation was 9,665,481,728 bytes. Moving several operations together prevents identifying the cause from this run alone.

Both target modes stopped at position zero on an ordered route mismatch. The ordered path reached checkpoint layer 23 and the assisted path reached 56. The log cannot distinguish reordered winners from a changed set. Neither path reached a target decision. The [CPU follow-up](2026-12-27-flash-cpu.md) measures the corresponding margins and adds host diagnostics for the next run. The [later aligned screen](2026-12-27-flash-aligned.md#mi210-parity-results) tests a separate mode with the same original limits.
