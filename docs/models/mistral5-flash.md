# Mistral 5 Flash

**Serving is disabled.** The [aligned MI210 screen](../research/2026-12-27-flash-aligned.md#mi210-parity-results) passed all 224 target residuals, 144 ordered routes and three greedy decisions on the four-position Linux history. Three synthetic draft steps matched the CPU hidden states and KV exactly. Use `--mode aligned` only for the bounded diagnostic. The [original ordered run](../research/2026-12-27-flash-stream.md#ordered-retry-result) failed.

CPU replay covered all 512 draft experts and 262,144 vocabulary rows on synthetic states. Three short target histories reproduced offline. The [MI210 draft verification](../research/2026-12-28-flash-draft-results.md) matched the two longer frozen histories at depths one through three, including all ten target-only fallback checks and exact cache recovery. Depths two and three each accepted four of eight eligible proposals. No third slot was eligible. Representative acceptance and throughput remain unknown.

The [CPU follow-up](../research/2026-12-27-flash-cpu.md) reproduced the layer-56 swap on CPU and isolated the effect of normalized expert weights. A resident TP8 replica would use an estimated 48.60 GiB per GCD for weights. Longer device histories, integrated speculative decoding and measured MI250 memory use remain open.

[Real target history procedure](../research/2026-12-22-flash-history.md) · [Study](../research/2026-12-19-mistral-5.md) · [Roadmap](../../ROADMAP.md)
