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

## Device component screen · 22 December 2026

One gfx90a GCD on AMD Instinct MI250X / MI250 (`electra018`), Slurm job `11858`, 104 CUs, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0. The SIF was built from commit `5c71099` (`vllm-cdna2-0.2.0.sif` SHA-256 `6ea02b473f6fb8ac904f5847b3c00f364675a6e0571f12eee3c1050daf4aeb2e`; installed wheel SHA-256 `a2b5356fbf749c9e5fd46d73b222b878460b3e3ee0336fa52551590292693d56`). The published R1.8 driver from `0479c50` was exported unmodified into a clean `5c71099` checkout (`scripts/expert_screen.py` SHA-256 `d4fb27de005160c5a075d96d278c06c432c3136e89a24546a84c17a2c5e4f52a`). Compile and bench evidence remains outside Git under `runs/pr40/` (`compile.jsonl`, `bench-11858.jsonl`).

Offline compilation emitted all 16 gfx90a code objects and all 16 were spill-free. The full matrix (`python -m scripts.expert_screen nano --mode bench`) ran both seeded weight/route fixtures, exact BF16 parity and control rollback before and after every measurement, five interleaved trials in both launch orders AB/BA, all 12 row counts (1 through 512/504) and widths 8, 16 and 32 for both W1 and W2. All 72 comparisons matched BF16 output words exactly and restored the control; no mismatch, incomplete write or rollback failure occurred. Speedups are control / candidate medians (above 1 means the candidate is faster).

**W1**

| Rows | Width 8 AB / BA | Width 16 AB / BA | Width 32 AB / BA |
|---:|---:|---:|---:|
| 1 | 1.00x / 1.00x | 1.02x / 1.02x | 1.05x / 1.05x |
| 2 | 1.00x / 1.01x | 1.04x / 1.05x | 1.14x / 1.16x |
| 4 | 0.97x / 0.95x | 1.04x / 1.04x | 1.21x / 1.20x |
| 8 | 0.81x / 0.81x | 1.10x / 1.11x | 1.28x / 1.29x |
| 16 | 0.71x / 0.71x | 1.21x / 1.22x | 1.47x / 1.46x |
| 17 | 0.70x / 0.70x | 1.22x / 1.22x | 1.47x / 1.47x |
| 32 | 0.68x / 0.68x | 1.29x / 1.30x | 1.61x / 1.60x |
| 64 | 0.67x / 0.67x | 1.31x / 1.31x | 1.65x / 1.65x |
| 128 | 0.70x / 0.70x | 1.28x / 1.28x | 1.60x / 1.60x |
| 256 | 0.68x / 0.68x | 1.22x / 1.22x | 1.51x / 1.51x |
| 504 | 0.67x / 0.67x | 1.21x / 1.21x | 1.49x / 1.49x |
| 512 | 0.67x / 0.67x | 1.20x / 1.20x | 1.49x / 1.49x |

**W2**

| Rows | Width 8 AB / BA | Width 16 AB / BA | Width 32 AB / BA |
|---:|---:|---:|---:|
| 1 | 1.02x / 1.02x | 1.01x / 0.99x | 0.93x / 0.91x |
| 2 | 1.17x / 1.17x | 1.20x / 1.21x | 1.11x / 1.06x |
| 4 | 1.24x / 1.23x | 1.67x / 1.67x | 1.64x / 1.62x |
| 8 | 1.46x / 1.46x | 1.98x / 1.99x | 2.19x / 1.98x |
| 16 | 1.43x / 1.44x | 2.24x / 2.26x | 2.53x / 2.53x |
| 17 | 1.37x / 1.36x | 2.10x / 2.11x | 2.44x / 2.44x |
| 32 | 1.40x / 1.40x | 2.46x / 2.45x | 2.97x / 2.98x |
| 64 | 1.41x / 1.41x | 2.52x / 2.53x | 3.23x / 3.23x |
| 128 | 1.44x / 1.44x | 2.60x / 2.60x | 3.51x / 3.51x |
| 256 | 1.37x / 1.37x | 2.37x / 2.37x | 3.56x / 3.57x |
| 504 | 1.38x / 1.38x | 2.35x / 2.35x | 3.51x / 3.51x |
| 512 | 1.38x / 1.38x | 2.35x / 2.35x | 3.51x / 3.51x |

At one row, the intended `VLLM_CDNA2_NANO_SINGLE=32/8` pair improved both orders: W1 width 32 was 0.096 ms against the 0.101/0.100 ms control (1.05x both orders) and W2 width 8 was 0.142/0.140 ms against 0.145/0.144 ms (1.02x both orders). W2 width 32 regressed at one row (0.91–0.93x), and W1 width 8 regressed from 8 rows upward (0.67–0.81x), confirming that width 8 must stay restricted to W2 single-row calls. At prefill rows (504/512), the retained 32/32 storage and execution remained much faster than the row-major control in both orders (W1 1.49x, W2 3.51x at 512 rows), so the screen shows no prefill regression.



### Full-model dispatch probe

Slurm job `11866` (3m35s, same SIF/wheel and one MI250 GCD) loaded the staged locked checkpoint with `VLLM_CDNA2_NANO_PETIT_W1=32`, `VLLM_CDNA2_NANO_PETIT_W2=32` and `VLLM_CDNA2_NANO_SINGLE=32/8` and recorded the actual projection launches; raw evidence is in `runs/pr40/evidence/single-probe-11866/result.json`.

- On the six-token English prompt, all 364 W1 launches used width 32 (`grid (10, 128)`) and all 364 W2 launches used width 8 (`grid (10, 96)`), both with `STORAGE=32`; the dispatch counter recorded 364 `("w1", 32)` and 364 `("w2", 8)` calls. The eight generated tokens and scores matched the sealed original reference (`parity: ok`).
- On an 18-token prompt above the 16-row boundary, prefill emitted 28 W1 calls at width 32 (`grid (180, 128)`) and 28 W2 calls at width 32 (`grid (180, 24)`) with `STORAGE=0`, then single-row decode emitted 28 W1 width 32 / 28 W2 width 8 calls with `STORAGE=32`. The counter moved by `w1/32` 56, `w2/32` 28 and `w2/8` 28. Peak allocated device memory was 58,154,992,128 bytes.

### Full Nano 4K qualification

Slurm job `11871` (36m15s, exit 0, same SIF/wheel) ran `run_4k run --campaign qualify-combined` with the experiment explicitly enabled (`VLLM_CDNA2_NANO_PETIT_W1=32`, `W2=32`, `VLLM_CDNA2_NANO_SINGLE=32/8`) against the locked checkpoint and the sealed fixtures from #43 (`nano-plan.json`, `original.json`, `reference.json`). The kit manifest SHA-256 was `d1c000ce2978d375817d0c9d4b732886690ade880fd3ee70622e5bd0c005c657` (kit wheel `a27a66de…`, rebuilt from `5c71099` and package-verified against the SIF-installed wheel); raw evidence remains outside Git at `runs/pr40/evidence/job-11871/`.

The run completed `verify` → `eager-1` → `combined-1` → HTTP → `combined-2` → `eager-2` in both orders with `status: complete`, `target_checks: passed`, `http: passed` (MTP was not part of this campaign and is reported deferred). Every direct arm passed the original 40 decisions, two clean 320-decision extended passes, both suffix replays, isolation, chat and the 4,088 + 8 boundary; all arms shared digest `064e92b8…` with maximum score error 0.000284 nats (well inside 0.10) and boundary digest `670fab971…` matching the eager reference with `max_error: 0.0`. Both combined arms passed capture/replay, isolation recovery and dispatch checks with expected graph and prefill counters (eager arms zero; combined parity delta graph 644 / prefill 80, timing delta graph 420 / prefill 240, mixed delta graph 47 / prefill 320). Peak allocated device memory was 58,154,992,128 bytes for eager and 58,238,894,592 bytes for combined.

Boundary 4K statistics (median and min–max over the two independent launches, in seconds and tokens/s; the two launches are reported separately in `status.json`):

| Phase | Mode | TTFT (s) | Prompt tok/s | Elapsed (s) | Decode tok/s |
|---|---|---:|---:|---:|---:|
| warm | eager | 68.693 (68.225–69.161) | 59.51 | 69.923 | 5.692 |
| warm | combined | 38.657 (38.634–38.679) | 105.75 | 39.286 | 11.116 |
| first | eager | 69.574 (68.604–70.544) | 58.77 | 70.806 | 5.684 |
| first | combined | 51.668 (38.852–64.485) | 84.31 | 52.457 | 8.870 |

For the short timing cases, combined mode reached about 13.19–13.26 decode tok/s versus 5.43–6.44 for eager (English/code medians; suffix prompts included), with first-token medians near 0.64–0.84 s versus 0.96–1.20 s and elapsed medians 5.55–5.74 s versus 12.10–12.71 s. Eager loads took 107–136 s and combined loads 106–129 s on this warm node.

This qualification verifies the adaptive experiment enabled, against the sealed references, at the 4K boundary including generation and prefill. It did not isolate a paired M2.22-disabled control in the same run, and the unset-flag rollback path remains CPU-tested; keep the flags off by default and review the remaining paired control before promoting anything.
