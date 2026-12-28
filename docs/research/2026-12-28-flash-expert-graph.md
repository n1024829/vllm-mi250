# Flash resident expert graph on MI210 · 28 December 2026

[Issue #186](https://github.com/n1024829/vllm-mi250/issues/186) · [Graph plan](https://github.com/n1024829/vllm-mi250/issues/185)

Job 12717 completed on one MI210 in 3m15s. In separate processes it loaded rank 7 then rank 0 of the official draft expert bank. Each rank held all 512 global expert IDs. Each test exercised IDs 0–9 and 502–511. The graph read the ordered IDs from device memory and computed ten slots. It performed MX input preparation, packed W1 (1,536 to 896), BF16 rounding, routed activation, MX preparation and packed W2 (896 to 1,536). The final FP32 partials precede inter-rank reduction. No weight transfer occurs in replay.

## Results

| Rank | Maximum W1 relative L2 | Maximum W2 relative L2 | Median replay, µs | Range, µs |
|---:|---:|---:|---:|---:|
| 7 | 1.115e-8 | 3.598e-8 | 47.57 | 47.45–51.05 |
| 0 | 1.022e-8 | 5.578e-8 | 47.43 | 47.38–50.79 |

Each rank passed five replays using synthetic BF16 inputs seeded with 186. Change IDs alone, change the input, reverse the original IDs and restore the original pair. CPU checks decoded the original matrices before slicing and compared each FP32 slot at relative L2 ≤ 1e-5. W2 used identical rounded W1 operands. All MX inputs and restored partials matched exactly. No BF16 words differed after rounding either projection. The bank occupied 748,683,264 bytes per rank. Each process peaked at 751,052,288 bytes allocated and 752,877,568 bytes reserved by PyTorch.

Times are **diagnostic**. GPU events measured ten blocks of 100 graph replays with the original fixed inputs after correctness checks, excluding input updates and capture. ROCm reported an intercept queue using a system-memory ring. There was no competing implementation or speedup comparison. The test excluded router selection, rank collectives, slot combination, model output and serving. It establishes no full-model capacity or token rate.

A separate CPU interpreter run (12722) used the first locked draft route. Rank 0 changed one W1 BF16 word. Replaying the accumulation on expert 183, local row 506 gave 0.017272919416427612, matching the FP64 dot. The CPU FP32 matvec returned 0.01727294921875 at the BF16 midpoint. The difference disappeared after activation and MX preparation. Preserve that comparison separately from the MI210 routes. The earlier MI210 job 12712 ended with signal 9 and produced no result.

## Reproduction

- Tested commit `5e5445c8bd82ac20ab16658b600360d8270f93b6` on main baseline `8f0c2d6`.
- Image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Installed wheel SHA256 `265c539d0f5ba2660f929a06e58c737748ec1b025750f2e49f599da73aff1896`.
- Flash revision `418b84aa0a1f4c912fe220f544f515a44b259389`. The [draft lock](../../src/vllm_cdna2/data/mistral5-flash-full.lock.json) authenticates the segments.
- Report SHA256 for rank 7 was `61b659b68dadf7cbeb116796a555cefd6667832de21a7221fd9f5c43eff00538`. Rank 0 was `b92b6dfe071da7d65b3567a233319c75fad7136ac47f13766167c8cc2ef0b395`.

Within an isolated MI210 Slurm allocation, point FLASH at the verified offline draft fixture with the locked tokenizer in its parent. Use the installed wheel and a fresh process for each rank.

~~~sh
export ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for rank in 7 0; do
    python -m vllm_cdna2.models.mistral5_flash.check_expert_graph "$FLASH" --rank "$rank"
done
~~~

Roll back by omitting the diagnostic. Existing GEMV callers retain BF16 stores. Flash serving remains disabled.
