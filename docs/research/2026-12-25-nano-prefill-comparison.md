# Nano prefill comparison on MI210

**Owner: Mobocop.** This protocol defines the next comparison. The aim is to reduce elapsed time to the first correct token while preserving the state used by decode.

## Isolate the cost

Use the [paired MI210 measurements](2026-12-21-mi210-qualification-results.md) to reproduce the ordered prefill control. Compare each candidate against that control on the same revision. Keep TP1, one active request for timing, 512 scheduled tokens, prefix reuse off and speculation off. Freeze the decode path and expert layout. Log exact graph and prefill flags. Do not use old timings from another die as the control.

| Workload | Why it matters | Evidence before timing |
|---|---|---|
| 256 and 257 live keys together | Peer padding changes attention width | Repeat [isolation checks](2026-12-22-nano-prefill-boundary.md) with each request alone and both orders |
| 511, 512 and 513 input tokens | A one-token final chunk can resemble decode | Check chunk dispatch, cache positions and final recurrent state |
| 2,048 and 2,049 live keys | Sparse selection starts above the shortlist width | Check causal masks, stable ties and the selected positions |
| 4,088 + 8 | Seven full chunks and a 504-token tail | Compare all generated tokens and the first decode state |
| 3,968 + 128 | Separate prompt savings from steady-state decode | Use matched repeated and natural text fixtures, reporting them separately |

## Experiments

1. M2.5 and M2.47. Profile the [ordered path](2026-12-20-nano-prefill-4k.md). Separate prompt kernels, host gaps, graph capture and the first decode step.
2. M2.50. Change only GDP prefill to chunked FP32 WY updates. Compare readout and recurrent state at every chunk boundary. Record the extra workspace per layer.
3. M2.51 and M2.60. Test tiled multi-query attention with bounded scratch. Change index selection independently. Check cache bytes and masks, including the short last tile.
4. Combine only passing paths, then measure again without profiling. Require two clean parity passes with exact greedy IDs and stops, unchanged routes and a 0.10 nat chosen-token bound. Run both launch orders in fresh processes through MI210 Slurm.

Record cold and warm TTFT, device prefill time, prompt rate, output rate, total elapsed time and peak allocation. Give medians and ranges across repeated trials. Check that the shorter prompt phase does not shift a regression into decode. Restore the ordered baseline and verify dispatch after reload. Report inconclusive or negative results with the tested revision and remove rejected paths.
