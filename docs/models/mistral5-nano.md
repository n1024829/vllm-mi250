# Mistral 5 Nano

The [20 December MI210 run](../research/2026-12-20-nano-4k-mi210.md) passed eager TP1 target checks on two fresh engines and HTTP checks at the 4,096-token limit. Both engines repeated 320 decisions against the extended CPU reference. The synthetic 4K boundary has no independent long-context oracle.

The [4K qualification plan](../research/2026-12-20-nano-4k.md) covers two text requests and a separate depth-one MTP comparison. The [profile](../../configs/nano-4k.yaml) remains experimental and opt-in. The [official MTP check](#official-mtp-for-short-prompts) covers short greedy requests and rejection recovery. Deployment rollback remains unverified. Keep production on Mini. For short prompts, see the [opt-in short graph](#opt-in-short-graph).

[4K results](#what-passed-at-4k) · [Performance](#performance-on-one-mi210) · [Optimisation work](#optimisation-work) · [Roadmap](../../ROADMAP.md)

## What passed at 4K

The [tested profile](../../configs/nano-4k.yaml) runs BF16 on one MI210 with up to two concurrent text requests, 512 scheduled tokens per step and prefix caching off. The **4,096-token limit includes the prompt and generated tokens**. The qualification workers set `VLLM_CDNA2_ENABLE=1`, `VLLM_CDNA2_NANO=1`, `VLLM_CDNA2_NANO_4K=1` and `ATEN_CPU_CAPABILITY=avx2`.

- **CPU comparison.** Each engine passed the original 40 decisions, then generated 64 tokens for each of five prompts covering English, French, code, maths and JSON. All four passes over the same 320 decisions produced identical token IDs, scores and stop reasons. The largest absolute log probability difference from the extended CPU reference was 0.00028411 nats against a 0.10 limit.
- **Serving and isolation.** Completion and chat requests passed, as did overlapping requests and recovery. The HTTP server rejected a 4,097-token input.
- **Context limit.** All three tests below produced the same eight tokens from a synthetic 4,088-token prompt. This checks consistency across serving paths. Answer quality on realistic long prompts still needs independent validation.

| 4,096-token test | Elapsed time |
|---|---:|
| First engine, single request | 137.34 s |
| HTTP, single request | 137.45 s |
| Restarted engine, with a concurrent English request | 169.58 s |

### Long-context checks

The [64K consistency test](https://github.com/n1024829/vllm-mi250/blob/9669bd5b48b3e5c92fde7ea68ed26c6b806a13d5/docs/research/2026-12-27-nano-consistency.md) compared two prefill chunk sizes on one synthetic request at each length. The test forced eight output tokens. Both chunk sizes produced identical greedy token IDs and chosen-token log probabilities through 65,536 positions.

[Independent 16K retrieval](../research/2026-12-29-nano-retrieval-pairs.md) required six exact answers with natural stops. Four of six visible answers passed. Both prompts with the key near the start exhausted the 512-token output budget. None of the six raw responses passed the stricter check, which also excludes a preceding reasoning block. **16K retrieval remains unqualified.** Keep the serving limit at 4,096 tokens.

## Performance on one MI210

The [4K prefill benchmark](../research/2026-12-31-nano-prefill-benchmark.md) measures prompt tokens per second through delivery of the first token. It uses 3,968 and 4,088 input tokens and reports each workload separately.

These are ranges of median decode rates for one active request. Decode excludes the wait for the first token. Each row has its own controls and launch orders.

| Implementation | Workload | Decode (tokens/s) |
|---|---|---:|
| [Installed opt-in short graph](https://github.com/n1024829/vllm-mi250/blob/04df300f92425667cd0697201ca6357301c642a2/docs/research/2026-12-29-nano-target-baseline.md) | English (6 input tokens) or code (7), 64 outputs without scoring | **22.67–22.71** |
| [**Experimental** combined short graph (custom worker)](https://github.com/n1024829/vllm-mi250/blob/2d43e9a1661ed0e4a8bcefe1636165ac2f766607/docs/research/2026-12-30-nano-router-fold.md#short-target-only-graph) | English (6 input tokens) or code (7), 64 outputs without scoring | **27.93–27.94** |
| [Installed opt-in short graph](../research/2026-12-29-nano-installed-short.md) | English (6 input tokens) or code (7), 64 outputs with scoring | **22.45–22.48** |
| [Experimental parallel MXFP8 panels](../research/2026-12-29-nano-parallel-panels.md) | English (6 input tokens) or code (7), 64 outputs without scoring | **24.17–24.28** |
| [Experimental fused decode with packed attention](../research/2026-12-30-nano-4k-fusion.md) | 3,968 input tokens and 128 outputs | **14.38–14.41** |

**Installed short graph, unscored.** Both passes cleared 20 tokens/s. Across the two prompts and both launch orders, the eight median rates ranged from 22.667 to 22.707 tokens/s. The matched fused control reached 19.632–19.692 tokens/s. Both used the cached FP32 vocabulary head. Only the candidate enabled `VLLM_CDNA2_NANO_SHORT_GRAPH=1`.

Enabling the short graph raised decode throughput by **15.26–15.64%** and reduced median time to first token by **63.42–64.08%**. Each trial measured 63 intervals between the first and last output tokens. These timings exclude speculative decoding and experimental parallel projections. The scored row comes from a separate study.

**Experimental combined short graph.** In MI210 job 12943, a custom worker combined parallel MXFP8 panels, fused residual writes and reads, ordered MXFP4 streaming and a fused router. Its four unscored medians were 27.925–27.937 tokens/s without speculative decoding. Folding the router projection into expert selection improved decode by 4.24–4.59% over the same worker with the original router (26.705–26.790 tokens/s). The [installed settings below](#opt-in-short-graph) reproduce the baseline configuration only.

**Other experiments.** Compare each rate with the matched control in its report. The 4K experiment saved 1.28–1.33 seconds per request on the 128-output workload, with less than 0.14% change in time to first token.

### Eager baseline on 20 December

The single request with 4,088 input tokens and 8 outputs took **134.89 s to first token**. Peak PyTorch allocation reached 54.16 GiB. The separate short-prompt trials below measured eager decode after the first token. Each cell gives the median and range in tokens/s over three 64-token trials.

| Prompt | First engine | Restarted engine |
|---|---:|---:|
| English | 2.812 (2.803–2.822) | 2.514 (2.379–2.705) |
| Code | 2.744 (2.731–2.766) | 2.403 (2.359–2.696) |

The [earlier graph study](../research/2026-12-19-nano-ordered-mi210.md) used one request and at most 128 positions. The corrected 4K target ran in eager mode throughout the December 20 tests.

## Official MTP for short prompts

**Opt-in, offline, greedy depth one only.** Use the [locked](../../src/vllm_cdna2/data/models.lock.json) `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` for both networks. The [native draft](../../src/vllm_cdna2/models/mistral5_nano/model.py) combines the target embedding and hidden state through the checkpoint’s MTP projection and single draft layer. It shares the target embedding and output projection, preserving publisher weights, scales and rounding. The target seeds generation and verifies each proposal. A match permits a bonus token. A rejection commits only the target correction. Resume from the committed prefix and exclude terminal windows and pipeline lookahead from acceptance.

The supported comparison is one live request on one MI210, TP1, with the two raw [#104 fixtures](../../scripts/nano_short_baseline.py). Two scheduler slots and a 4,096-token engine limit do **not** establish concurrent or 4K MTP coverage. Keep sampling, longer inputs, streaming, tools, prefix reuse, offload, TP2 and depths two and three outside this baseline. Keep speculation off for the #104 target-only rate and [#377 prefill](../research/2026-12-31-nano-prefill-benchmark.md).

| Raw prompt | Input / output tokens | Accepted / reached | Corrections | Max chosen-score error (nat) |
|---|---:|---:|---:|---:|
| English | 6 / 64 | 24 / 38 | 14 | 0.00024725 |
| Code | 7 / 64 | 25 / 36 | 11 | 0.00021849 |

Both [installed checks](../research/2026-12-29-nano-target-baseline.md) in jobs 12885 and 12892 matched the five eight-token controls and both 64-token histories. Errors above round up against a 0.10 nat limit. EOS was enabled and both prompts stopped at the length cap. The [separate unmodified B arm](../research/2026-12-29-nano-mtp-verification.md) in 12852 checked a one-token natural stop. This does not cover EOS after a speculative round. Keep the rejected #157 fusion disabled. [Short serial traces](../research/2026-12-24-nano-decode.md) matched committed state through seven rejections. [Verification traces](../research/2026-12-29-nano-mtp-verification.md#reproduction-and-correctness) checked proposals, routes, sparse history, convolution and recurrent snapshots. Deployment failover still needs a separate drill.

[Job 13039](../research/2026-12-30-nano-native-short.md#delivery-time-and-memory) repeated both histories, scores, acceptance counts and stops in M1 and M2. Across H1 → M1 and M2 → H2, median unscored decode was **13.296–14.039 tokens/s** for MTP versus **27.958–28.024** for the experimental fused target. Peak allocation was 56,285.86 versus 57,668.06 MiB. H2 reproduced the target state. The linked report gives each median, range, TTFT and build identity. H used different fusions and a cached FP32 head, so the comparison measures the complete configurations. Use the [worker settings and rollback procedure](../guides/deployment.md#nano-native-mtp-check) to reproduce M separately.

## Opt-in short graph

Start with the [4K profile](../../configs/nano-4k.yaml) on one MI210. Keep TP1, two request slots, a 4,096-token context and 512 batched tokens. Leave speculation, prefix caching, KV transfer and four-slot mode disabled. Set these variables in a clean worker environment before importing PyTorch. The ordered target checks that PyTorch reports AVX2.

~~~sh
export ATEN_CPU_CAPABILITY=avx2
export VLLM_CDNA2_ENABLE=1
export VLLM_CDNA2_NANO=1
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_PREFILL_KERNEL=off
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_INDEX=scalar
export VLLM_CDNA2_NANO_CONV_SILU=1
export VLLM_CDNA2_NANO_GATED_RMS=1
export VLLM_CDNA2_NANO_FUSED_ROUTER=1
export VLLM_CDNA2_NANO_VOCAB_HEAD=cached_fp32
export VLLM_CDNA2_NANO_SHORT_GRAPH=1
~~~

`PREFILL_4K=1` enables ordered prefill. `PREFILL_KERNEL=off` keeps the alternative tiled prefill kernels below disabled. The fused profile also selects `off` automatically if the kernel variable is unset.

The plugin groups six projections and uses ordered softmax on the width-128 decode graph. After capture, it can replay a single complete prompt of 2–16 tokens with cleared state. First use and ineligible prompts follow the ordinary prefill path. The [pilot](../research/2026-12-29-nano-installed-short.md#installed-pilot) checked two live requests, cancellation and refill. The short graph timings above cover one live request.

To roll back short replay, run `unset VLLM_CDNA2_NANO_SHORT_GRAPH` and restart the worker. Keep the other settings for the fused control. To return to the original 4K profile, restart with just the [baseline settings](#what-passed-at-4k).

## Ordered 4K prefill kernel selection

With the ordered target, graph replay and chunked prefill enabled
(`VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1` and
`VLLM_CDNA2_NANO_PREFILL_4K=1`), the scalar index and standard expert
layout select `wide16_expert128` automatically when fusion, router experiments
and the cached vocabulary head are off. This combines 16-token
tiles for BF16 projections of at least 128 outputs with streamed packed
expert projections. Both retain ordered accumulation. Chunks of 16 rows
or fewer and decode keep their original implementations.

Set `VLLM_CDNA2_NANO_PREFILL_KERNEL=off` before starting a fresh process
to restore the previous kernels. Alternative expert layouts, arithmetic,
fusion, index and Mooncake offload experiments keep their existing controls.
Explicit kernel names also require isolation. The selector applies to the
entire eligible 4K worker, including a two-slot worker. The measurements
below cover one active request. Simultaneous two-request prefill remains
unqualified. Use `off` to retain the previous kernels for that workload.
This change leaves the model registration, eager profile and speculation settings alone.
The [integrated default and rollback comparison](../research/2026-12-28-nano-prefill-integrated.md)
reduced median time to first token at 4,088 tokens from about 48 seconds
to 26 seconds on MI210. Decode throughput was effectively unchanged.
The [earlier explicit comparison](../research/2026-12-28-nano-prefill-comparison.md)
includes small decode regressions.

### Opt-in ordered QKV prefill

On the standard 4K graph above, set
`VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv` before startup
to load 32 columns together for the recurrent query, key and value
projections. Chunks above 16 rows keep the original FP32 accumulation
order and BF16 output rounding. Short chunks and decode keep their
existing kernels. Only one active request has been qualified. Leave
the variable unset for other configurations.

The [paired MI210 measurements](../research/2026-12-28-nano-qkv-prefill.md)
cover both 4,088 prompt tokens with eight generated tokens and 3,968
with 128. Median time to first token fell by about 14% in each order
with no increase in peak allocation. To restore the standard 16-token prefill, unset the variable
and start a new worker. Explicit `off` also disables the 16-token path.

### Experimental four-slot recurrence

The installed option still needs [MI210 qualification](https://github.com/n1024829/vllm-mi250/issues/297).
Use the ordered TP1 target with four slots, 4,096 positions, a 512-token
scheduler budget and chunked prefill enabled in vLLM. Keep scalar indexing,
the standard expert layout, no speculation and no prefix caching.

Set `VLLM_CDNA2_NANO_4K=1`, `VLLM_CDNA2_NANO_GRAPH_4K=1`,
`VLLM_CDNA2_NANO_C4_EAGER=1` and `VLLM_CDNA2_NANO_C4_GRAPH=1`.
Keep `VLLM_CDNA2_NANO_PREFILL_4K=0` so sparse prefill stays disabled.
Start a fresh worker with
`VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_recurrent`.
This adds ordered recurrent chunks to the wide projections and streamed
experts. Eligibility depends on each request's window of 17–512 rows.
Graph capture and decode keep their original recurrence.

Restart with `VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128` to disable
only recurrent chunks. Unset the variable and restart to restore the
four-slot default.

## Optimisation work

The [paired MI210 comparison](../research/2026-12-21-mi210-qualification-results.md) measured 11.105 tokens/s warm decode and 48.070 seconds to first token for the combined path at 4,088 + 8. The [follow-up](../research/2026-12-21-mi210-followup-results.md) isolated graph replay at 11.008 tokens/s versus 2.830 eager. Graph replay alone did not reduce time to first token. These are integrated results with two launches per mode and seven decode intervals per warm request.

| Workstream | Next GPU check |
|---|---|
| [M2.4 · Decode graphs](../research/2026-12-20-nano-decode-graphs.md) | Verify bucket transitions, both slot orders, eviction and sustained memory use. |
| [M2.5 · Prefill](../research/2026-12-20-nano-prefill-4k.md) | Check the 256/257 boundary, masks, intermediate cache and routes against ordered execution. |
| [M2.6 · Performance runner](../research/2026-12-20-nano-performance-runner.md) | Check standalone fault handling and retain the integrated rollback evidence. |

The [qualification report](../research/2026-12-20-nano-4k-mi210.md#target-result) records the combined experiment as incomplete because there was insufficient time for both multi-token prediction (MTP) launch orders. Before production use, validate natural stopping and long answers, agree latency and load limits, run a sustained workload and rehearse deployment rollback.

## Mooncake offload (opt-in, single-node and cross-node MI210 qualified)

Off default. [The shared Mooncake contract](../guides/mooncake-offload-contract.md)
adds an explicit opt-in `CDNA2MooncakeStoreConnector` admission around stock
vLLM 0.35 `MooncakeStoreConnector` with reproducible Nano KV/MTP block hashes,
layout-bound namespaces, metrics and fail-closed checks. It preserves the
existing prefix-cache rejection and reference path when disabled. The pinned
Mooncake ROCm wheel/image comes from #117.

The [single-node MI210 qualification](../research/2026-12-28-nano-mooncake-single-node-mi210.md)
passed on one MI210 node: a producer stored a 1,408-token Nano KV prefix to a
host-DRAM Store owner (35,844,096 PUT bytes, five keys), a fresh worker loaded
it from the Store (35,844,096 GET bytes, 1,408 cached tokens, zero local
prefix-cache hits) without local prefill, and outputs matched exactly within the
Nano reference limits. Shutdown, memory bounds and the Mooncake-disabled
rollback path passed.

The [cross-node MI210 qualification](../research/2026-12-28-nano-mooncake-cross-node-mi210.md)
passed on two MI210 nodes over InfiniBand RDMA (`mlx5_0`, protocol `rdma`): each
node contributed its configured host-DRAM share to one 535.86 GiB Mooncake
Store pool, fresh workers on each node loaded a 1,408-token prefix written by
the other node with 35,844,096 PUT/GET bytes, 1,408 cached tokens, zero local
prefix-cache hits and no local prefill, both directions matched exactly (0.0
nat) with all 5×8 and 5×64 reference checks passing, and shutdown, memory
bounds and flag-off rollback passed.

The [lifecycle/failure qualification](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md)
exercised the opt-in `verify_checksum` guard (default off; five 64-byte
SHA-256 sidecars per five-key, 35,844,096-byte prefix) on one and two MI210
nodes: capacity/eviction and full-segment exhaustion, concurrent writers and
cross-readers, stale-prefix isolation, corrupted payload rejection under
`fail`/`recompute`, owner/master loss, restart repopulation/reload, two-node
RDMA peer-loss behavior and flag-off rollback all passed as recorded there.
Mini single/two-node baseline qualification is recorded under #122; Mini
lifecycle/failure coverage remains deferred. Performance qualification
(#105/ADR 0002) remains open; no performance claim is made here. The
[Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
consolidates hashes, profiles, limits, non-results and explicit non-claims.

The [cross-node P/D MI210 qualification](../research/2026-12-30-nano-mooncake-pd-mi210.md)
passed direct Nano prefill/decode on two exclusive MI210 nodes through the pinned
vLLM 0.35 upstream disaggregation proxy and `MooncakeConnector`, with the project
opt-in admission active. On the target-only (depth 0) run over InfiniBand RDMA
(`mlx5_0`, protocol `rdma`), a fresh 1,408-token request transferred
**35,844,096 bytes** directly from P to D in one transfer; fresh decode reported
1,407 externally transferred prompt tokens and only the single Mamba-required
local token, zero local prefix-cache hits, and exact output/log-probability
parity against the unchanged non-disaggregated reference (5×8 and 5×64 checks
passed). Basic producer-unavailable fail/recompute behavior, clean shutdown and
flag-off reference rollback passed; host/GPU memory stayed bounded and temporary
images/sandboxes were removed. Nano MTP depth 1/2 device P/D, combined P/D plus
Store offload, Mini, Flash, MI250, GPU-direct and TCP remain outside this
qualification, and no performance claim is made.

The [combined P/D plus Store MI210 qualification](../research/2026-12-30-nano-combined-pd-store-mi210.md)
passed on two exclusive MI210 nodes using the project-admitted pinned
`MultiConnector` with ordered children `[MooncakeConnector, CDNA2MooncakeStoreConnector]`
and a shared host-DRAM Mooncake Store pool. On the target-only (depth 0) run
over InfiniBand RDMA (`mlx5_0`, protocol `rdma`), the prefill worker transferred
**35,844,096 bytes** directly to decode in one transfer and wrote **35,844,096
bytes** across five Store contract keys; the decode worker used the direct
child (`p2p=1408`, zero Store GET bytes) and matched the non-disaggregated
reference exactly. After stopping prefill and the proxy, a fresh decode worker
loaded the full 1,408-token block from the Store (five keys / 35,844,096 GET
bytes, `cached_tokens=1408`, `external_unspecified=1408`, `p2p=0`, one local
Mamba-required token, zero local prefix hits) with exact parity. P/D-only,
offload-only and Mooncake-off reference rollbacks, sealed 5×8/5×64 checks,
bounded memory, clean shutdown and artifact cleanup all passed. Nano MTP depth
1/2 device P/D, Mini combined mode, failure/capacity matrices, GPU-direct, TCP
and performance claims remain outside this qualification.
