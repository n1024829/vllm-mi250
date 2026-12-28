# Cold Nano prefill after the ordered QKV improvement

## Cost by projection on 28 December 2026

Six projection roles accounted for 6.570 s of 22.181 s GPU busy time at
4,088 tokens. Shared expert W1 and W2 and sparse attention Q and O made
up 4.988 s of that total. The two dense feed-forward roles accounted
for the remaining 1.582 s. This narrows the next experiment to four
matrix shapes. Grouping the routed experts is a separate
[#107 study](https://github.com/n1024829/vllm-mi250/issues/107).

The [uninstrumented baseline](https://github.com/n1024829/vllm-mi250/blob/1c636a3/docs/research/2026-12-28-nano-qkv-prefill.md)
comes from the two B arms of MI210 job `12683` at `bfc04cc`.
Time to first token was 22.101–22.114 s for 4,088 + 8 and
21.476–21.480 s for the natural 3,968 + 128 case, comparing medians
across orders. Job `12699` separately profiled the same workloads using
the [#91 method](https://github.com/n1024829/vllm-mi250/pull/91).
It completed 0:0 in 11m35s on one MI210 at private
`97b24649a018da7cc70f6522ef3f8bb8228c1594`.
Runtime image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256 `429ccbe18738f1fb35de5ada24dda4e3c3619428fd7bc87ab81c2772e145f7e5`.

The TP1 `wide16_expert128_qkv` worker processed one request at a time,
without prompt reuse or speculation. Five controls passed. Generated IDs,
scores, top two and stops matched the baseline. Both profiles dispatched
768 QKV launches. The profiler correlated every kernel and removed its
hooks afterwards. Entries below are summed GPU durations in seconds,
rounded independently. The six roles are part of the ordered panel total.

| Operation | 4,088 | 3,968 |
| --- | ---: | ---: |
| All kernels | 22.181 | 21.529 |
| Ordered panels | 6.903 | 6.697 |
| Six roles under study | 6.570 | 6.375 |
| Streamed routed expert projections | 6.831 | 6.655 |
| Tiled BF16, including QKV | 2.996 | 2.898 |

The first seven chunks have 512 tokens each. The last has 504 or 384.
Each row below selects the ordered panel kernel within the indicated
role across all eight chunks. The last-chunk cost in seconds appears
in parentheses. Counts are per chunk. Shape is output width × input width.

| Shape | Roles | Calls | 4,088 | 3,968 |
| --- | --- | ---: | ---: | ---: |
| 4,096 × 3,072 | Shared W1 and sparse Q | 36 | 2.288 (0.282) | 2.220 (0.215) |
| 3,072 × 4,096 | Shared W2 and sparse O | 36 | 2.700 (0.333) | 2.628 (0.266) |
| 12,288 × 3,072 | Dense W1 | 4 | 0.771 (0.095) | 0.745 (0.072) |
| 3,072 × 12,288 | Dense W2 | 4 | 0.811 (0.100) | 0.781 (0.076) |

If every corresponding panel is eligible, a 20% reduction including
packing on the first shape alone would predict only 2.07% off first-token
time. That shape alone would need about 29% lower cost to clear 3% on
both prompts. A 20% reduction across all four predicts about 5.94%.
These estimates use the slower baseline median per prompt, assume the
entire saving is exposed and leave the rest of the model unchanged.

## Registered comparison

[The experiment](https://github.com/n1024829/vllm-mi250/issues/169#issuecomment-8156312110)
keeps the publisher representation and the FP32 addition order. Pack
the eligible signed projection once per call into temporary BF16, in
groups of four consecutive input coefficients. Compare 8 × 16, 16 × 16
and 16 × 32 wave tiles, including packing. Retain the original path for
all other weights and row counts. No cached weight copy or decode change.

- Require exact FP32 and stored BF16 words, dispatch, unchanged operands,
  no spills or contracted arithmetic, and rollback. Use nine trials per
  arm and order at 384, 504 and 512 rows. Require at least 20% lower
  median cost, separated ranges and at most 96 MiB extra peak allocation.
  Test the passing tile with the lowest worst-case ratio on the first
  shape against each remaining shape. Only passing shapes may advance.
- Require state, routing, signed-weight, output and rollback checks before
  model measurements. For both prompts and orders require at least 3%
  lower median first-token time with separated ranges over three trials,
  at most 5% median decode loss, no increase in median total time and
  at most 96 MiB additional peak allocation. Keep 8K gated on this result.

### First device attempt

Step `12703.6` at [412d1f3](https://github.com/n1024829/vllm-mi250/commit/412d1f30df043bd3eb5a78c09efb1d717d105976)
failed before timing. The CPU interpreter and three GPU tests passed.
Wheel SHA-256 `5b58c4ec2ec84badb4a3e90c25e0ad4472deb5b0432cf801d81544a98723de4c`,
same runtime. The scanner rejected every opcode starting with `v_mad`.
[Offline compilation](https://github.com/n1024829/vllm-mi250/issues/169#issuecomment-8157734053)
found two integer `v_mad_u32_u24` instructions in the packer and none
in the projection. The revised check permits only this exact opcode in
the packer and still rejects it in the projection. No latency or
eligibility follows from the failed run.
