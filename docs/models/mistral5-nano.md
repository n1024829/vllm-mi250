# Mistral 5 Nano

The [20 December MI210 run](../research/2026-12-20-nano-4k-mi210.md) passed eager TP1 target checks on two fresh engines and HTTP checks at the 4,096-token limit. Both engines repeated 320 decisions against the extended CPU reference. The synthetic 4K boundary has no independent long-context oracle.

The [4K qualification plan](../research/2026-12-20-nano-4k.md) covers two text requests and a separate depth-one MTP comparison. The [profile](../../configs/nano-4k.yaml) remains experimental and opt-in. MTP, native draft rollback and deployment rollback remain unverified. Keep production on Mini. The earlier short graph diagnostic measured 15.32–15.37 tokens/s and provides no 4K performance guarantee.

[Study](../research/2026-12-19-nano-ordered-mi210.md) · [Roadmap](../../ROADMAP.md)
