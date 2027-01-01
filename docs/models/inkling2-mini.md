# Inkling 2 Mini

On one 64 GiB MI210, two independent histories each reused 262,144 cached tokens. The warm turns reached 49.95 tokens/s combined. The separate 4K fused study reached 83.60–83.85 single-user decode tokens/s with a first-token penalty. Fusion stays experimental. MI250 scaling is unmeasured.

[Study](../research/2026-12-19-mi210-results.md) · [Roadmap](../../ROADMAP.md)

## Mooncake offload contract and MI210 qualification

Off default. [The shared Mooncake contract](../guides/mooncake-offload-contract.md)
adds explicit opt-in `CDNA2MooncakeStoreConnector` admission for Mini's hybrid
conv/attention cache and DSpark draft state using the shared #118 interface,
and extends the #175 direct `MooncakeConnector` P/D and combined
`MultiConnector` (`MooncakeConnector` first, project Store wrapper second)
contract and guarded admission to the same official Mini profiles in #176.
It preserves the existing Mini `kv_transfer_config` rejection and reference
path when `VLLM_CDNA2_MOONCAKE` is disabled, and reads the official DSpark
configuration and publisher precision without changing either. The admitted
Mini profiles are the official 4K profile (target-only or DSpark) and packed
256K DSpark profiles; unsupported geometry, draft state, DSpark
context-KV/lookahead interface, layout, precision or speculation/length
combinations fail closed. The layout uses vLLM 0.35's default LBNHC packing
(preserved by the Mini-only P/D layout preference override), 13 groups with
DSpark (12 target-only), 8-token request hashes, layout-bound namespaces and
separate draft state signatures/keys. Direct P/D and combined P/D+Store use
the same role, child-order, engine-id, timeout, lease, lookup-breaker and
first-child-load/both-children-save semantics as Nano; P and D must use the
same Mini profile and, for DSpark profiles, the same official DSpark
configuration because the pinned connector requires matching draft context KV
on both endpoints. CPU contract tests cover hashes, namespaces, metrics,
rollback, direct/combined admission and failure paths using only CPU
stand-ins. #176 records no device P/D or combined-offload claim for Mini;
device qualification is recorded in #179 below, and 256K probabilistic DSpark
profiles remain contract-admitted without device qualification.

Real device qualification on MI210 is recorded in the
[Mini Mooncake qualification report](../research/2026-12-28-mini-mooncake-mi210.md).
One MI210 node offloaded a 256-token hybrid conv/attention/DSpark prefix to a
Mooncake Store host-DRAM owner over RDMA (`mlx5_0`) with the official 4K
DSpark greedy profile, preserving publisher BF16/NVFP4 precision: 68 contract
keys (66,060,288 bytes) were stored and the fresh restarted consumer loaded
62 keys (59,768,832 bytes), reporting 256 cached tokens, 256 external
prefix-cache hits and zero local prefix-cache hits. Two MI210 nodes shared
one **575,374,622,720-byte (535.86 GiB)** host-DRAM pool over InfiniBand RDMA
(395,975,852,032 bytes from node A and 179,398,770,688 bytes from node B) with
the same budget policy as the Nano qualification; in both directions a fresh
consumer on the opposite node loaded the producer's 62-key prefix
(59,768,832 bytes) with 256 cached tokens, 256 external prefix-cache hits and
zero local hits. Teacher reference checks (16 and 64 decisions), exact output
parity and flag-off rollback passed. Model-specific limits: the official 4K
profile requires local prefix caching disabled, so local prefix-cache hits
are zero by configuration and the offload is observed through external hits,
`cached_tokens` and Store bytes; the 256K probabilistic DSpark profiles are
contract-admitted but not device-qualified here. The pinned Mooncake ROCm
wheel/image comes from #117; Nano single-node (#120), Nano two-node (#121) and
Mini single/two-node (#122) MI210 offload are qualified. Nano
pool lifecycle/failure coverage is recorded in the
[Nano lifecycle qualification](../research/2026-12-28-nano-mooncake-lifecycle-mi210.md);
Mini-specific lifecycle/failure coverage remains deferred, and performance
claims remain outstanding. Mini remains experimental and Mooncake offload is
opt-in and off by default. The
[Milestone 7 evidence audit](../research/2026-12-28-mooncake-milestone-7-audit.md)
records tested profiles, transport, limits, non-results and explicit non-claims.

The [combined P/D plus Store MI210 qualification](../research/2026-12-31-mini-combined-pd-store-mi210.md)
passed on two exclusive MI210 nodes using the project-admitted pinned
`MultiConnector` with ordered children `[MooncakeConnector, CDNA2MooncakeStoreConnector]`
and a shared host-DRAM Mooncake Store pool, with the official Mini 4K greedy
DSpark profile, hybrid conv/attention and draft-state contract (13 groups, 99
layers) and unchanged publisher precision. On the TP1 run over InfiniBand RDMA
(`mlx5_0`, protocol `rdma`), the prefill worker transferred **72,744,960 bytes**
directly to decode in one transfer (99 descriptors covering every contracted
state layer) and wrote **59,768,832 bytes** across **62 Store contract keys**;
the decode worker used the direct child (`p2p=257`, zero Store GET bytes) and
matched the non-disaggregated reference exactly. After stopping prefill and the
proxy, a fresh decode worker loaded the aligned 256-token prefix from the Store
(62 keys / 59,768,832 GET bytes, `cached_tokens=256`, `external_unspecified=256`,
`p2p=0`, `local_compute=1`, zero local prefix hits) with exact parity. All
workers passed the strict Mini 16- and 64-decision teacher-forced reference
checks (largest gap below 0.02 nat). P/D-only, offload-only and Mooncake-off
reference rollbacks, observed host-DRAM pool budget, bounded memory, clean
shutdown and artifact cleanup all passed. Mini 256K/probabilistic profiles,
TP2/heterogeneous-TP Mini, failure/capacity matrices, GPU-direct, TCP and
performance claims remain outside this qualification. See the [two-node
Mooncake P/D and KV offload runbook](../guides/mooncake-pd-runbook.md) for the
deployment profile and operator procedures.
