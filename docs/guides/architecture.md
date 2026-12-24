# CDNA 2 architecture

The vllm-cdna2 distribution and command use the vllm_cdna2 Python package and general plugin entry point. Python 3.11 is the common minimum. The controller reads packaged JSON locks. The worker registers lazy model paths. CPU imports require only the standard library.

| Previous setting | Runtime setting | Meaning |
|---|---|---|
| CDNA2_INKLING | VLLM_CDNA2_ENABLE | 1 registers the plugin, 0 leaves vLLM untouched |
| Built profile | VLLM_CDNA2_PROFILE | default uses parity attention, two-warp LUT experts and single-row linear tuning. untuned restores four-warp grouped projections and teacher-consistent stock attention (unsplit target decode with a 128-row query tile) |
| CDNA2_NANO | VLLM_CDNA2_NANO | 1 opts into experimental Nano with the plugin enabled |
| CDNA2_EVIDENCE_DIR | VLLM_CDNA2_EVIDENCE_DIR | Worker evidence directory |
| CDNA2_TRAFFIC | VLLM_CDNA2_TRAFFIC | Request instrumentation |
| CDNA2_TEST_WHEELS | VLLM_CDNA2_TEST_WHEELS | Offline test wheel directory |
| Fusion builds | VLLM_CDNA2_FUSION | Optional A, activation or B experiment, default off |
| Nano residual fusion | VLLM_CDNA2_NANO_FUSION | Opt-in C1 and C4 decode writers, default off |
| Nano four-slot experiment | VLLM_CDNA2_NANO_C4 | 1 admits a separate four-slot target with or without graph replay, default 0. |
| Nano graph writer | VLLM_CDNA2_NANO_GRAPH_WRITER | Set 1 only to [combine writer fusion with graph replay](../research/2026-12-22-nano-graph-writer.md), default 0. |

Set variables before process startup. Other operational CDNA2_ settings use VLLM_CDNA2_ with the same suffix. Preserve the model identifiers cdna2_inkling2, cdna2_dflash2, cdna2_nano and cdna2_nano_mtp, publisher architecture names, tensor keys and checkpoint revisions. VLLM_PLUGINS selects vllm_cdna2 when using an allowlist.

Generic kernels belong under kernels/common. Family packages own model contracts and share code between variants. Keep worker registration independent of CLI parsing. See the [testing guide](testing.md) for the evidence required before promoting a profile.

## Architecture decisions

[ADR 0001](../decisions/0001-preserve-publisher-precision.md) explains which weight conversions preserve the publisher's precision and when to reconsider custom quantisation. See the [decision index](../decisions/README.md) for all records.
