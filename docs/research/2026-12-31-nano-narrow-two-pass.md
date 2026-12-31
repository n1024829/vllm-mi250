# Verify the Nano narrow short graph in two independent passes

**Both passes cleared 20 tokens/s.** Narrow medians were 31.84–32.08 tokens/s against 22.63–22.70 for mode 1, with no change in peak allocation. The >50 tokens/s goal remains open. This comparison covers the six changes together. See the [incremental comparison](2026-12-31-nano-installed-narrow.md) for the effect of just the final 24 panels.

31 December 2026 UTC · AMD MI210 · TP1 · target only · no prefix reuse

- Checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Source `671939991f526b2d3fad1ddc81b0ab9c1b6f7e7f`
- Wheel SHA-256 `236790f473727deefa7ed676bf4e8b3b80ad3245f8f6282824cb1e8f086c07da`

Follow [#413](https://github.com/n1024829/vllm-mi250/issues/413) and [#104](https://github.com/n1024829/vllm-mi250/issues/104) with the installed configuration in the linked comparison. Set `VLLM_CDNA2_NANO_SHORT_GRAPH` to `1`, `narrow`, `narrow`, then `1` in four fresh workers per allocation. Keep the cached FP32 head, scalar indexing, 512-row chunks and 4,096 context. Use one live request. Run one scored warm-up then three uninstrumented generations per prompt, 64 output tokens and 63 decode intervals each.

Both allocations passed eight device tests before timing. The five controls before and after each worker, prompt tokens, generated IDs, scored warm-ups, top two, length stops, graph identity and replay counts passed. Narrow dispatched 104 panels, 32 GDP prefetches, 28 router and expert blocks and 56 streamed projections. Both cancellation directions and immediate refills matched the 88 state slices from 13215. The last fresh worker restored mode 1. The two builds and refill records matched.

Each row gives median (minimum–maximum). Compare workers within each order separately. Every narrow minimum exceeded the matched control maximum. Each narrow median elapsed time and TTFT was lower, clearing the 5% TTFT regression limit. All peak differences were zero against a 1 MiB allowance.

| Job | Order | Input | Mode | Decode tokens/s | TTFT ms | Elapsed s | Peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 13217 | 1 | english | 1 | 22.628 (22.627–22.634) | 249.306 (249.227–249.364) | 3.033 (3.033–3.034) | 56.316 (56.316–56.316) |
| 13217 | 1 | english | narrow | 31.868 (31.866–31.876) | 172.987 (172.962–173.236) | 2.150 (2.149–2.150) | 56.316 (56.316–56.316) |
| 13217 | 1 | code | 1 | 22.634 (22.631–22.635) | 289.141 (288.959–289.201) | 3.073 (3.072–3.073) | 56.316 (56.316–56.316) |
| 13217 | 1 | code | narrow | 31.878 (31.876–31.882) | 199.862 (199.834–200.019) | 2.176 (2.176–2.176) | 56.316 (56.316–56.316) |
| 13217 | 2 | english | narrow | 31.843 (31.836–31.850) | 172.882 (172.752–173.032) | 2.152 (2.151–2.152) | 56.316 (56.316–56.316) |
| 13217 | 2 | english | 1 | 22.665 (22.659–22.672) | 248.942 (248.884–249.221) | 3.029 (3.028–3.029) | 56.316 (56.316–56.316) |
| 13217 | 2 | code | narrow | 31.862 (31.854–31.863) | 199.856 (199.762–199.885) | 2.177 (2.177–2.178) | 56.316 (56.316–56.316) |
| 13217 | 2 | code | 1 | 22.671 (22.669–22.674) | 288.811 (288.657–288.937) | 3.068 (3.067–3.068) | 56.316 (56.316–56.316) |
| 13229 | 1 | english | 1 | 22.693 (22.689–22.693) | 248.344 (248.323–248.480) | 3.025 (3.025–3.025) | 56.316 (56.316–56.316) |
| 13229 | 1 | english | narrow | 32.072 (32.069–32.075) | 171.121 (171.002–171.482) | 2.136 (2.135–2.136) | 56.316 (56.316–56.316) |
| 13229 | 1 | code | 1 | 22.698 (22.698–22.699) | 288.291 (288.039–288.506) | 3.064 (3.064–3.064) | 56.316 (56.316–56.316) |
| 13229 | 1 | code | narrow | 32.078 (32.071–32.084) | 197.957 (197.822–198.008) | 2.162 (2.162–2.162) | 56.316 (56.316–56.316) |
| 13229 | 2 | english | narrow | 31.948 (31.947–31.952) | 172.012 (171.989–172.392) | 2.144 (2.144–2.144) | 56.316 (56.316–56.316) |
| 13229 | 2 | english | 1 | 22.657 (22.657–22.663) | 249.037 (248.986–249.254) | 3.030 (3.029–3.030) | 56.316 (56.316–56.316) |
| 13229 | 2 | code | narrow | 31.968 (31.966–31.971) | 199.109 (199.062–199.205) | 2.170 (2.170–2.170) | 56.316 (56.316–56.316) |
| 13229 | 2 | code | 1 | 22.664 (22.662–22.672) | 288.725 (288.679–289.254) | 3.068 (3.068–3.069) | 56.316 (56.316–56.316) |

Keep the separate [#315](https://github.com/n1024829/vllm-mi250/issues/315) failure on record. These results cover short single-request decode only. No serving, speculation, long-context or default change. Restart with mode 1 for rollback.
