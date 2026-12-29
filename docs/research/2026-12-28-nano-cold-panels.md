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

### Single-device retry

Job `12726` used the same `412d1f3` source and runtime, with wheel
SHA-256 `fa4b7e02b1a0be60c45bbac93a3de85cb7259166aeb2a1d4236248388ded9701`.
It completed 0:0 in 3m16s with no visible overlapping allocation on
the same node. The interpreter and three GPU tests passed again.

Generate synthetic inputs with Torch seed 169. Use 512 BF16 rows of
normal draws and slice to the tested height. Generate one byte per
weight with magnitude code 0–126 and an independent sign bit. Draw
exponent codes 121–130 in groups of 32. Keep operands identical across
tiles. Against the ordinary signed projection, both the scalar control
and the candidate reproduced every FP32 and stored BF16 word. Recheck
inputs and the ordered result afterwards.

All three tiles passed on 4,096 × 3,072. Their worst median cost ratios
over six comparisons were 0.4201 for 8 × 16, 0.2842 for 16 × 16 and
0.2941 for 16 × 32. Select 16 × 16 by the registered rule. For this tile,
HIP reported limits of 16 packing blocks and 32 projection blocks per CU.
These are resource limits. We did not measure resident waves. Packing
used 40 registers and 4,096 bytes of LDS. The projection used 58–59
registers and 512–1,024 bytes of LDS. Neither spilled. Although the
source groups four coefficients, the projection ISA had eight static
`buffer_load_ushort` sites. The timing includes packing, rearranging
the input rows and the projection.

The table reports median device milliseconds and min–max after three
warmups per arm. Each order alternates A and B for nine pairs. A is
the scalar ordered panel. B is the selected tile. The output is BF16.
All four shapes met the component gate in both orders.

| Shape | Rows | A first | B second | B first | A second |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 × 3,072 | 384 | 6.093 (6.090–6.095) | 1.732 (1.726–1.748) | 1.731 (1.728–1.733) | 6.094 (6.090–6.100) |
| 4,096 × 3,072 | 504 | 7.953 (7.953–7.961) | 2.220 (2.214–2.229) | 2.218 (2.216–2.225) | 7.954 (7.952–7.956) |
| 4,096 × 3,072 | 512 | 8.077 (8.074–8.086) | 2.222 (2.218–2.350) | 2.220 (2.215–2.229) | 8.077 (8.075–8.078) |
| 3,072 × 4,096 | 384 | 7.638 (7.353–7.730) | 1.843 (1.838–1.846) | 1.841 (1.833–1.848) | 7.618 (7.257–7.737) |
| 3,072 × 4,096 | 504 | 9.594 (9.355–9.696) | 2.269 (2.258–2.275) | 2.263 (2.259–2.286) | 9.655 (9.458–9.738) |
| 3,072 × 4,096 | 512 | 9.610 (9.313–9.849) | 2.260 (2.256–2.278) | 2.267 (2.257–2.278) | 9.717 (9.467–9.848) |
| 12,288 × 3,072 | 384 | 18.138 (18.121–18.142) | 4.805 (4.801–4.810) | 4.804 (4.794–4.818) | 18.144 (18.132–18.154) |
| 12,288 × 3,072 | 504 | 23.762 (23.756–23.770) | 6.276 (6.265–6.286) | 6.269 (6.260–6.289) | 23.764 (23.756–23.771) |
| 12,288 × 3,072 | 512 | 24.147 (24.143–24.159) | 6.272 (6.263–6.280) | 6.272 (6.267–6.293) | 24.149 (24.110–24.158) |
| 3,072 × 12,288 | 384 | 18.812 (18.775–21.125) | 5.407 (5.396–5.428) | 5.424 (5.376–5.472) | 18.808 (18.793–18.887) |
| 3,072 × 12,288 | 504 | 24.717 (24.702–24.747) | 6.644 (6.636–6.666) | 6.639 (6.622–6.656) | 24.750 (24.712–24.789) |
| 3,072 × 12,288 | 512 | 25.157 (25.102–25.201) | 6.633 (6.621–6.656) | 6.626 (6.602–6.637) | 25.143 (25.104–25.171) |

The largest extra peaks were 27, 29, 75 and 84 MiB in table order by
shape. Weighting each size and order by its share of the `12699`
profile gives a conditional 22.07–22.14% first-token saving if every
role qualifies and the savings transfer in full. This is a reason to run
the paired model test. Component checks do not establish a model gain.

## Full-model comparison at 4K

The untimed pilot in MI210 job `12742` passed both prompts and both
ordered rollbacks. The worker combined the
[QKV path](https://github.com/n1024829/vllm-mi250/commit/1c636a3)
with the [panel experiment](https://github.com/n1024829/vllm-mi250/commit/412d1f3).
Private integration `d9a5e673e785b4cba9db7daf2c480c90de2925e4`
has the same `src` as the QKV path. Runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256
`36a39fec4357f70348f00cd8a458531cc5f5188fe177213acc51be3ade439444`.

Use TP1 with `wide16_expert128_qkv` and 4K graph replay in every arm.
Disable prefix reuse and MTP. Use 512-token chunks and one request at
a time. The only difference between arms is the signed panel call in
the B worker. For a reproduction, import the helper in the isolated
worker. Bind `original` before temporarily replacing
`ordered_panel.project` with `fast` for the request. Restore the original
in a `finally` block.

```python
from scripts import nano_cold_panels as panels
from vllm_cdna2.models.mistral5_nano import ordered_panel

original = ordered_panel.project
tile = (16, 16)
accepted = panels.SHAPES


def eligible(x, w, mode, repeat, prefill_tile):
    return (
        mode == "trunc_signed"
        and repeat == 1
        and not prefill_tile
        and 384 <= len(x) <= 512
        and tuple(w.shape) in accepted
    )


def fast(x, w, s, ids, out, mode, repeat=1, *, prefill_tile=False):
    if eligible(x, w, mode, repeat, prefill_tile):
        panels.launch(x, w, s, out, tile)
        return
    return original(x, w, s, ids, out, mode, repeat, prefill_tile=prefill_tile)
```

All 80 weights were signed. Check their packed bytes, scales, addresses
and shapes before and after the request. At each eligible call, compare
the original and candidate projections as both FP32 and stored BF16,
including the BF16 conversion of the candidate FP32 result. For each
prompt there were 640 calls across eight chunks. Packing used 40
registers and projection used 58–59. Neither kernel spilled.

| Input | Final chunk | Outputs checked per precision | Generated tokens | Stop |
| ---: | ---: | ---: | ---: | --- |
| 4,088 | 504 | 1,306,066,944 | 8 | Length |
| 3,968 | 384 | 1,267,728,384 | 128 | Length |

All compared words matched. For each prompt the pilot also matched
352 residual snapshots, 256 convolution tails, 256 recurrent memories
and 256 recurrent outputs. It verified 224 route selections, gains and
selection margins against the ordered run, independently reconstructing
the stable top ten and gains on CPU. All 64 sparse selections and
attention outputs matched. The five short controls passed. Generated
IDs, scores, top two and stops matched the locked fixtures on each
prompt, including the rollback. Both requests used fixed output caps
with EOS ignored. Neither case measures natural stopping.

The timing comparison uses fresh A/B/B/A workers. Clear the graph
before each workload and exclude its first request. For each of the
three subsequent requests, reset the cache, check the selected tokens,
require 320 prefill dispatches and count 7 or 127 decode replays.
Prompt rate divides input length by time to the first token. Decode
rate excludes that token. Peak allocation and reserved memory use
the per-request PyTorch counters.

### 4K decision

**Retain the 16 × 16 signed panels for the 8K experiment.** Job
`12742` completed 0:0 in 34m05s on 28 December 2026 UTC. Slurm showed
no overlapping allocation on this MI210. The last A worker reproduced
the ordered path. All four comparisons cleared the registered gates
without a decode, elapsed time or peak allocation regression.

The 4,088-token prompt saved 4.968 s with the control launched first
and 4.954 s with the candidate first. At 3,968 tokens the savings were
4.822 s and 4.825 s. Across both cases and orders this is a 22.38–22.43%
reduction in time to first token and a 28.83–28.92% increase in prompt
rate. The reduction slightly exceeded the 22.07–22.14% projection from
the separate component and profiling runs. Those estimates assumed that
the rest of the model cost stayed fixed.

Each entry gives the median of three trials and the minimum and maximum
when they differ at the precision shown. Launch order runs down the table
for each prompt. A uses the original signed panels, B the 16 × 16 tile.
Both arms keep ordered QKV and the streamed expert projections.

| Prompt + cap | Arm | TTFT s | Prompt tok/s | Decode tok/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,088 + 8 | A1 | 22.150 (22.130–22.153) | 184.56 (184.54–184.72) | 11.187 (11.185–11.188) | 22.775 (22.756–22.779) | 55,217.09 | 55,486 |
| 4,088 + 8 | B1 | 17.181 (17.176–17.181) | 237.93 (237.93–238.01) | 11.194 (11.191–11.197) | 17.807 (17.801–17.807) | 55,217.09 | 55,486 |
| 4,088 + 8 | B2 | 17.187 (17.171–17.188) | 237.85 (237.85–238.08) | 11.207 (11.204–11.212) | 17.812 (17.795–17.812) | 55,217.09 | 55,486 |
| 4,088 + 8 | A2 | 22.142 (22.135–22.149) | 184.63 (184.57–184.68) | 11.190 (11.186–11.195) | 22.767 (22.761–22.774) | 55,217.09 | 55,486 |
| 3,968 + 128 | A1 | 21.508 (21.506–21.511) | 184.49 (184.46–184.51) | 11.137 (11.136–11.137) | 32.913 (32.910–32.915) | 55,217.09 | 55,486 |
| 3,968 + 128 | B1 | 16.686 (16.685–16.687) | 237.80 (237.79–237.81) | 11.161 | 28.066 (28.064–28.066) | 55,217.09 | 55,486 |
| 3,968 + 128 | B2 | 16.690 (16.690–16.692) | 237.74 (237.72–237.75) | 11.174 (11.167–11.174) | 28.056 (28.055–28.065) | 55,217.09 | 55,486 |
| 3,968 + 128 | A2 | 21.515 (21.509–21.516) | 184.43 (184.42–184.48) | 11.155 | 32.900 (32.895–32.901) | 55,217.09 | 55,486 |

The two memory counters were constant at 57,899,312,640 bytes allocated
and 58,181,287,936 bytes reserved at peak. The temporary packed weights
fit below the request peak. This observation does not remove the scratch
cost measured in the component test. Steady decode changed by +0.06% to
+0.22%. These long, fixed-length prompts do not measure the short
single-request target in #104.

The [8K protocol](https://github.com/n1024829/vllm-mi250/issues/169#issuecomment-8167480156)
compares the full prefill package against the original eager survey
worker. Keep the 4K panel result separate from the 8K package comparison.

## Verifying the prefill package at 8K

The 29 December 2026 UTC runs used the 12742 runtime image and
private integration `6fb387387ecfb6d9c6333c4f85c901b8e028de6f`.
This extends the 4K experimental worker with the
[#150 fixtures](https://github.com/n1024829/vllm-mi250/blob/cfadabd/scripts/nano_retrieval.py).
The underlying [long-context control](https://github.com/n1024829/vllm-mi250/pull/92)
runs one eager TP1 request on one MI210. Set the limit to 8,192 and
the chunk budget to 512. Use scalar indexing with graph replay, prefix
reuse, C4 and MTP off.

For the isolated B worker, enable `wide16_expert128_qkv` only with
this exact configuration. In the private worker the prefill predicate
accepts this configuration as a separate case, and the QKV profile check
accepts only that same exception outside 4K. Keep the 4K prefill flag
off. Apply the same signed panel override as in the 4K experiment.
Remove both overrides for A. These are experimental workers. Serving
limits and the production profile checks stay unchanged.

### Surveys and interrupted retrieval check

Job 12745, wheel SHA-256
`02d45fadd207739e0356ec10eda823e4fb38c53344ba9012aab55f63e57344d5`,
failed with exit 1 after 16m52s. Both arms had already verified the
8,184-token input and eight fixed decisions from job 12411. They
matched tokens, scores, top two and stop reason. Both survey records
had the same result digest
`eb45dac1e8d269fdf2a3082a6f2ae166a542e7217e3035ed6ab5e27e8d52f554`.

Across 15 full chunks and a 504-token tail, the traces agreed on 704
residuals, 448 sets of expert IDs, gains and routing margins, 512 sets
of recurrent outputs, memory and convolution history, and 128 sparse
selections and attention outputs. They covered 80 signed projections
per chunk, with 1,280 panel inputs and outputs. All signed projections
matched at FP32 and stored BF16. The B audit verified
1,536 QKV and 896 streamed expert projections. The baseline had
zero of either dispatch. All 16 combinations of four signed shapes,
two chunk lengths and two output types had zero reported spills.

A Boolean test value in the private grading loop overwrote the panel
lookup before the first retrieval request. No retrieval or timing
result came from 12745. The fresh 4K rollback passed. The retry changed
the loop binding, verified the original panel map and checked both
survey receipts by hash before continuing.

### Independent retrieval checks

Job 12753 used the same revision and image, wheel SHA-256
`71663bd606bc5f386ea9132b6e8378731d26b8d7fb5ff6ac2866f505a210f67c`.
The worker repeated all four 8,064-token v2 histories from 12703.0 on B with a
128-token cap and natural EOS. Each run dispatched the QKV, streamed
expert and signed projections across 15 full chunks and a 384-token
tail. All tokens, scores, top two and stop reasons matched the stored
reference. An independent CPU grader reproduced both grades.

| Placement | Generated tokens including EOS | Visible grade | Raw grade | Max sampled absolute error |
| --- | ---: | --- | --- | ---: |
| Early | 72 | Pass | Fail | 0.001953125 |
| Middle | 100 | Pass | Fail | 0.00390625 |
| Late | 92 | Pass | Fail | 0.00390625 |
| Swapped | 85 | Pass | Fail | 0.0078125 |

The visible grade requires the exact answer after one reasoning span.
The raw grade requires the whole response before EOS to match the
answer. All earlier v1 and v2 failures stand. The final column compares the first decode step
across eight attention layers per history against the CPU reference. Selected index
sets agreed exactly and outputs passed the original absolute 0.002
and relative 0.01 tolerances. The retrieval peak was 57,730,468,864
bytes with 726 committed blocks and 5,398,069,248 mapped cache bytes.
The first fresh stock 4K rollback passed before timing.

### 8K decision

**Retain the opt-in package for the next single-request experiment.**
Job 12753 completed 0:0 in 55m47s. Neither 12745 nor 12753 had another
visible allocation on its node. Use four fresh workers in A/B/B/A order
with the 8,184 + 8 survey. Clear state between requests. Each trial
must reproduce the original decisions, scores, top two and stop. Require
640 prefill calls in B (512 recurrent and 128 attention) and zero
in A. Exclude one warmup, then measure
three requests without event hooks per arm. Report each median with its
range when it varies at the displayed precision.

| Arm | TTFT s | Prompt tok/s | Decode tok/s | Elapsed s | Peak MiB | Mapped MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 146.529 (145.956–147.937) | 55.85 (55.32–56.07) | 6.578 (6.572–6.578) | 147.593 (147.020–149.002) | 55189.07 | 5034.00 |
| B1 | 35.441 (35.436–35.443) | 230.92 (230.91–230.95) | 6.537 (6.519–6.554) | 36.514 (36.504–36.515) | 55056.07 | 5148.00 |
| B2 | 35.522 (35.510–35.526) | 230.40 (230.36–230.47) | 6.566 (6.565–6.567) | 36.588 (36.577–36.592) | 55056.07 | 5148.00 |
| A2 | 146.379 (146.311–146.569) | 55.91 (55.84–55.94) | 6.468 (6.467–6.483) | 147.461 (147.390–147.651) | 55189.07 | 5034.00 |

Median TTFT fell 75.81% and 75.73% in the two orders. The ranges
separate and both reductions exceed the registered 3% threshold.
Prompt rate rose to 4.13× and 4.12× the original rate. Total time fell
both ways. Decode changed by −0.62% and +1.51%, within the 5% loss
limit. The seven post-first-token intervals measure this eager survey
only. They cannot establish short graph decode performance for #104.

Peak allocated memory fell 133 MiB against a 96 MiB maximum permitted
increase. The cache mapping grew by 114 MiB, from 710 to 726 committed
blocks. The two counters measure different allocations. Do not treat
the difference in peak allocation as additional usable cache space.
The final fresh stock 4K rollback passed.

These are new requests in warmed workers. The excluded first requests
took 150.974, 62.534, 62.301 and 147.752 seconds to first token in
launch order. Budget for that extra time and for model loading when
planning a new allocation.

### Planning one step to 16K

Two separate B requests measured forward calls with device events.
They reproduced the same survey. Durations below are seconds. The
first and last chunks have distinct roles. Compare full chunks 2–5
and 12–15 to estimate increasing work with longer history.

| Run | First | Median 2–5 | Median 12–15 | Tail (504) | Sum of 16 | Backtest error | Flat 16K | Linear 16K | Scenario range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 1.956 | 2.145 | 2.264 | 2.252 | 35.121 | 3.63% | 71.67 | 73.13 | 69.62–75.56 |
| B2 | 1.960 | 2.149 | 2.269 | 2.256 | 35.197 | 4.08% | 71.83 | 73.30 | 69.59–75.93 |

For the flat estimate add 16 times the late median to measured TTFT.
For the linear estimate fit the median pairwise slope and median
intercept on chunks 2–15. The slopes were 8.55 and 8.59 ms per
additional full chunk. Insert 16 full chunks before the tail and
increase the tail cost by 16 slopes scaled by 504/512. The backtest
uses chunks 2–8 to predict the sum of chunks 9–15 before refitting.

For a low scenario take the smaller of the linear extension and 16
copies of the fastest late chunk. For a high scenario use at least
the linear extension, projecting from the slowest late chunk with
the steeper of the fitted slope and the early-to-late median slope.
Allow the full tail shift on the high side. Add slack on both sides
for the relative backtest error on the linear extension and the
largest gap between summed events and wall TTFT (under 0.33 s).
Use the observed wall extremes as the starting points.

The resulting 69.59–75.93 s interval is a scheduling scenario for
16,376 + 8. A warmup and three repeats at its upper edge would need
about 5.1 minutes for prefill plus first-use overhead. Allow separately
for loading, decode, retrieval, auditing and rollback. Validate actual
dispatch and costs at that length before going further. No 16K result
or confidence interval follows from this extrapolation.
