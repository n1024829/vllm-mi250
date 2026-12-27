# Mistral 5 Flash

**Serving is disabled.** Isolated layers 0 and 5 matched on one MI210. The [ordered retry](../research/2026-12-27-flash-stream.md#ordered-retry-result) exceeded the draft hidden-state error limit and both target modes stopped at the first position.

CPU replay covered all 512 draft experts and 262,144 vocabulary rows on synthetic states. Three short target histories reproduced offline. On the two longer histories, depths two and three each accepted four of eight eligible proposals. No third slot was eligible. Representative acceptance and throughput remain unknown.

The [aligned arithmetic experiment](../research/2026-12-27-flash-aligned.md) keeps the original routing, hidden-state and logit limits.

The [CPU follow-up](../research/2026-12-27-flash-cpu.md) reproduced the layer-56 swap on CPU and isolated the effect of normalized expert weights. A resident TP8 replica would use an estimated 48.60 GiB per GCD for weights. Device parity and measured MI250 memory use remain open.

[Real target history procedure](../research/2026-12-22-flash-history.md) · [Study](../research/2026-12-19-mistral-5.md) · [Roadmap](../../ROADMAP.md)
