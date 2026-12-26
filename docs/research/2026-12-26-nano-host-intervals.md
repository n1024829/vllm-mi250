# Single-request Nano timing checks · 26 December 2026

For [#73](https://github.com/n1024829/vllm-mi250/issues/73), job 12321
at `6eed1f92579a98dac82b0e84cd299ce8d3a38cfe` completed in 12m10s
with exit 0:0. Ruff, wheel build, 928 CPU, 519 draft CPU and 332 runtime
CPU tests passed. The retry used Torch-first test imports after duplicate
LLVM registration in 12313.

- Image SHA-256: `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256: `04c6f60d601e3a9639182aca8c3b7f348617946d00c6b32f0e0052e2ca45654f`

The runtime trace ends the decode interval before the profiler's final
synchronization. The original profiling mode keeps its previous scope.
In a synthetic 40 µs step, device activity covers 22 µs and the union
of annotated host intervals covers 30 µs. Only 18 µs of host activity
falls outside device activity. Adding inclusive categories would count
overlapping waits and launches more than once.

A second synthetic step leaves 5 µs outside device activity, of which
only 3 µs coincide with recorded host work. The remaining gap is
unattributed. Neither value predicts a speedup.

Device qualification remains open. Compare single-request English and
code runs with fixed kernels and output lengths, recording first-token
latency separately. Use unprofiled eager and graph runs in both orders
for timing. Use traces to investigate gaps and preserve the original
profiling mode as the control.
