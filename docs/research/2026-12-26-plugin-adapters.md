# CDNA2 adapter inventory · 26 December 2026

Use the pinned vLLM 0.35 runtime. The [runtime comparison](https://github.com/n1024829/vllm-mi250/pull/67#issuecomment-8103495870)
records a target-only regression on 0.36. The [M1.1 Mini study](2026-12-22-mini-untuned-resolution.md)
provides the baseline for later extraction. Preserve publisher weights
and cache formats under [ADR 0001](../decisions/0001-preserve-publisher-precision.md).

| Local surface | Candidate or requirement | Decision |
| --- | --- | --- |
| General plugin and CLI | vLLM discovers the register hook. The project CLI also runs qualification and probes. | Keep lazy activation, the version and gfx90a checks, and both installed entry points. |
| Mini activation | The pinned upstream SiluAndMulWithClamp uses hard clamping and a single limit. Mini uses tanh caps of 4 and 25, applies sigmoid to the original gate and scales before BF16 conversion. | Compare the CPU formulas in test_mini_adapter.py. Preserve Mini semantics. |
| Shared Inkling expert dispatch | The backend imports Mini's activation and exposes its fusion module to MoE. Support depends on device, layouts and rank. | Move both call sites together only after equivalent dispatch and activation checks. Preserve the unfused fallback. |
| E4M3 conversion | The expert backend rounds scalar values and propagates nonfinite inputs. Block quantisation also produces scale metadata. | Require signed-zero, tie, subnormal, overflow and scale checks before consolidation. |
| Speculation | Mini DFlash and Nano MTP use separate registry and configuration hooks. | Keep registration and official target-only fallback. Recheck installed-wheel discovery and live rollback before removal. |

These are offline checks. No adapter was removed and no serving flags changed.
A future extraction needs matched Mini and Nano MI210 parity and timing with
the old wheel available for rollback.
