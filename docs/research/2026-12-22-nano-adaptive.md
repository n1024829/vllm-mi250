# M2.24 · One Nano expert bank across row counts

This extends the [M2.22 layout](2026-12-21-nano-petit-layout.md) at e4dc961. Existing 32/8 measurements used different physical storage. They cannot predict the latency of reading eight outputs from a 32-column tile.

For the ordered TP1 4K target with both Petit widths set to 32, set VLLM_CDNA2_NANO_SINGLE=32/8 before construction to try 32 W1 and eight W2 outputs per wave. Each width may be 8, 16 or 32. The setting is optional. A projection with ten routed slots uses the single-position pair, including the last row of a prompt if it is issued alone. Larger calls keep 32/32. The reader advances one full 32-column group at every K step. The loader and resident weights are unchanged. The dispatch counter records the launched width for adaptive calls. Graph replay bypasses Python.

## CPU evidence on 22 December 2026

Python 3.12, CPU PyTorch 2.16.0, Triton 3.8.0 and AVX2. Ruff and the wheel build passed, along with 741 cpu and 469 draft_cpu tests. The pinned vLLM runtime was unavailable. The focused module passed 18 tests in isolation using the following command.

~~~sh
ATEN_CPU_CAPABILITY=avx2 python -m pytest --noconftest -q tests/runtime_cpu/test_nano_petit.py
~~~

This checks storage guards, transitions through 1, 2, 17, 512 and 1 positions with unchanged tensor identities, and offline generic and aligned gfx90a code generation. The interpreter compared BF16 words with the row-major control at K=768 and 4096, including subtiles beyond the first wave. All 16 R1.8 builds for control and fixed-storage variants were spill-free. The interpreter truncates BF16 stores. Repeat in the pinned runtime and on hardware.

## Qualification and rollback

Budget 20 minutes on one Slurm die for the R1.8 projection screen, then schedule full-block and 4K runs separately. Require two clean passes, exact route and slot agreement, successful control restoration and lower short-row medians in both orders without prefill regression. Check decoded IDs, stops, the existing 0.10 nat bound, graph replay, time to first token, generation speed and peak memory. No device timings or default change here.

Unset VLLM_CDNA2_NANO_SINGLE and rebuild the engine and graphs to restore M2.22. To restore row-major control also clear both Petit widths and reload the checkpoint.
