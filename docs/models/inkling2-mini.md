# Inkling 2 Mini

On one 64 GiB MI210, two independent histories each reused 262,144 cached tokens. The warm turns reached 49.95 tokens/s combined. The separate 4K fused study reached 83.60–83.85 single-user decode tokens/s with a first-token penalty. Fusion stays experimental. MI250 scaling is unmeasured.

[Study](../research/2026-12-19-mi210-results.md) · [Roadmap](../../ROADMAP.md)

## Mooncake offload contract (CPU only)

Off default. [The shared Mooncake contract](../guides/mooncake-offload-contract.md)
adds explicit opt-in `CDNA2MooncakeStoreConnector` admission for Mini's hybrid
conv/attention cache and DSpark draft state using the shared #118 interface.
It preserves the existing Mini `kv_transfer_config` rejection and reference
path when `VLLM_CDNA2_MOONCAKE` is disabled, and reads the official DSpark
configuration and publisher precision without changing either. The admitted
Mini profiles are the official 4K profile (target-only or DSpark) and packed
256K DSpark profiles; unsupported geometry, draft state, layout, precision or
speculation/length combinations fail closed. The layout uses vLLM 0.35's
default LBNHC packing, 13 groups with DSpark (12 target-only), 8-token request
hashes, layout-bound namespaces and separate draft state signatures/keys.
CPU contract tests cover hashes, namespaces, metrics, rollback and failure
paths using only CPU stand-ins. They do not exercise real Mooncake transfers or
GPU kernels. The pinned Mooncake ROCm wheel/image comes from #117; Nano
single-node MI210 offload (#120) and the two-node InfiniBand host-DRAM pool
(#121) are qualified, while Mini device qualification (#122) remains
outstanding. No Mini transfer or performance claim is made here.
