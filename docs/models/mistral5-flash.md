# Mistral 5 Flash

CPU replay covered all 512 draft experts and 262,144 vocabulary rows using synthetic target states. A separate CPU run checked four real target positions and all three greedy decisions against the locked vocabulary. A fresh offline replay reproduced the full manifest and BF16 hidden rows exactly. On one MI210, isolated layers 0 and 5 matched the CPU outputs. The full draft exceeded the hidden-state error limit. The [streaming study](../research/2026-12-27-flash-stream.md) tracks the ordered retry and bounded target generation. Representative acceptance and throughput remain unknown. Serving is disabled.

[Real target history procedure](../research/2026-12-22-flash-history.md) · [Study](../research/2026-12-19-mistral-5.md) · [Roadmap](../../ROADMAP.md)
