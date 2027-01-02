# Mini 1M full-reply request check, 2 January 2027

The [original request protocol](2026-12-31-mini-1m-contract.md) uses a
32-token reply. The optional `--full-reply` mode tests the remaining
224 reply positions with the same prompt hashes. Use it consistently
for plan, run and review. Omit the option for the original protocol.

```sh
bash scripts/mini-1m.sh plan --tp 2 --sampler greedy --port 24000 --full-reply
bash scripts/mini-1m.sh plan --tp 4 --sampler probabilistic --port 24000 --full-reply
python -m pytest --tier cpu tests/cpu/test_mini_1m.py
```

The first request reserves 1,047,776 input tokens, 512 suffix tokens,
256 forced output tokens and 32 positions in flight. This exhausts
1,048,576 positions. The cold producer must have zero prefix hits and
time to first token at most 720 seconds. The warm reader changes the
first suffix token to 0 and asks for another 256 outputs. The original
over-limit request must receive the context-length rejection. Only
then send a new branch changing that suffix token to 1. Its warm hit
count must again be 1,047,776 on TP2 or 1,047,744 on TP4. Check the
echoed prompt, usage, stream termination and exact length at each step.

CPU checks passed for both samplers on each shape with synthetic
completion records. Review rejects a missing recovery request, short
completion, wrong stop, accepted overflow, lost hit or reused reader
digest. The separate scope prevents a short run from satisfying the
full-reply check. No token arrays are stored.

Keep worker admission disabled. The request protocol cannot establish
that the extra positions are physically resident, that the right draft
ran or that a branch produced a correct answer. Device qualification
depends on #328 and #333 and access to the required hardware. Still
require per-rank allocation and dispatch, matched target-only runs,
cache isolation and cancellation, concurrent TP4, natural stops,
quality, the reduced chat suite and both launch orders. Retain the
existing serving profiles and rollback.
