# Nano short-request scheduling and graph replay · 28 December 2026

**Graph replay cut median decode latency from 175–177 ms to 76 ms per
token** on a single MI210. The paired median reduction was 56.5–56.9%.
Peak PyTorch allocation rose by 168,845,312 bytes (161 MiB). This
diagnostic for [#73](https://github.com/n1024829/vllm-mi250/issues/73)
compares the existing ordered implementations. The optimized 4K prefill
comparison already uses graph replay. The gains cannot be added.

## Unprofiled measurements

Job 12564 took 26 min 16 s. It ran eager, graph, graph, eager in fresh
processes. Each process warmed each case once and measured three trials
per case. English used six prompt tokens and code used seven. Both
generated 64 tokens with EOS ignored. The reviewer verified all 24
trials including token parity and the 0.10 nat selected-score limit.
Offline replay reproduced the device report.

Cells show median (minimum–maximum) across three trials. CPU time is
for the whole request. Each paired change uses trial-matched ratios.

### Decode in milliseconds per token

| Input and launch order | Eager | Graph | Paired change (%) |
| --- | ---: | ---: | ---: |
| english, eager-first | 177.37 (176.30–177.50) | 76.40 (76.39–76.40) | -56.92 (-56.96–-56.67) |
| english, graph-first | 175.37 (175.14–175.90) | 76.28 (76.26–76.28) | -56.50 (-56.64–-56.45) |
| code, eager-first | 177.30 (176.64–177.38) | 76.40 (76.39–76.44) | -56.89 (-56.93–-56.75) |
| code, graph-first | 175.27 (175.14–176.14) | 76.28 (76.18–76.30) | -56.48 (-56.75–-56.44) |

### Time to first token in milliseconds

| Input and launch order | Eager | Graph | Paired change (%) |
| --- | ---: | ---: | ---: |
| english, eager-first | 958.55 (953.12–959.25) | 791.10 (787.31–791.31) | -17.47 (-17.51–-17.40) |
| english, graph-first | 948.03 (946.97–949.09) | 798.77 (797.68–801.10) | -15.84 (-15.86–-15.40) |
| code, eager-first | 1072.57 (1068.80–1075.74) | 909.51 (906.64–909.54) | -15.20 (-15.45–-15.17) |
| code, graph-first | 1066.47 (1063.79–1069.43) | 920.36 (811.65–925.24) | -13.48 (-24.10–-13.24) |

### CPU time in milliseconds

| Input and launch order | Eager | Graph | Paired change (%) |
| --- | ---: | ---: | ---: |
| english, eager-first | 13367.68 (13360.18–13437.33) | 5791.22 (5787.94–5792.61) | -56.68 (-56.89–-56.68) |
| english, graph-first | 13253.78 (13237.86–13273.67) | 5786.95 (5785.48–5788.03) | -56.33 (-56.40–-56.30) |
| code, eager-first | 13562.16 (13437.27–13571.33) | 5924.66 (5922.11–5925.78) | -56.31 (-56.34–-55.93) |
| code, graph-first | 13389.43 (13383.92–13390.93) | 5922.93 (5742.58–5926.66) | -55.77 (-57.09–-55.74) |

## Runtime traces

Eight separate Kineto traces covered both inputs and modes, with and
without host annotations. Each trace observed the fourth token and
verified eight more. The annotated schedule calls took 104–106 µs
with graph replay and 132 µs in eager execution. The measured scheduler
call alone cannot explain the roughly 100 ms difference in unprofiled
decode time. The annotated host intervals outside observed GPU work
covered 1.51–1.55 ms for graph replay and about 0.136 ms for eager.
The eager trace left more than 221 ms unattributed within the marked
step. The instrumentation changes timing and the marked host window
can end before device completion. Avoid converting these intervals
into a projected speedup or assigning all uncovered time to the host.

Job 12557 passed the unprofiled matrix and then failed the admission
check. Its diagnostic compared an external request name with internal
scheduler keys. The retry observed the internal ID returned by
`LLMEngine.add_request` and still required the original external ID on
every reply. The admission check required a positive scheduled token
count. Both jobs retained the same model implementation.

## Reproduction and limits

Use `9ee12bcba0ab5da3e6d98b0b5479fdd8248b81e9` with the
[review plan](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8090693127).
The private launcher used the ordered 4K TP1 configuration and scalar
index. Keep optimized prefill, speculation and both decode fusions
disabled. Toggle only `VLLM_CDNA2_NANO_GRAPH_4K`. Clear state between
requests and run traces separately after timing. Set the graph switch
to `0` in a fresh process for eager rollback. The tested checkpoint was
`734979ee6f2e51b194a223139ce58b00f7a6dde2`.

- Job 12564 wheel SHA-256 `601ee8c7b680dd9c89059ad75a210026d9b73f1f21d8ae6e6ea6e1cf81c7d896`.
- Runtime SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Job 12557 wheel SHA-256 `94e40f79e2bb14a38278a8d01cbef9aee9e26496c975f221238841a10aa46889`.

These short single-request measurements do not establish four-request
performance, long-context performance or production serving capacity.
