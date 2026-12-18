# Mini BF16 keys and INT8 values on CPU

**Separate pools recover 1.942 GiB at 256K and 3.880 GiB at 512K** in the single-request admission model. The [prototype](scripts/mini_v8_cpu.py) runs independently of the plugin and the next BF16 MI210 diagnostic.

## Page layout

Each full-attention visit uses a 32-token page with eight heads and 128 elements per head. The first 64 KiB hold BF16 keys, the next 32 KiB hold signed INT8 values and the last 1 KiB holds 256 FP32 scales. Each token and head has its own scale. Separate arrays keep vector starts aligned relative to the page. The encoder divides the absolute maximum by 127, floors the scale at 1e-6 and rounds ties away from zero.

The pinned vLLM page unifier pads 97 KiB to 128 KiB when all visits share a pool. Switching to 64-token full pages forces the other 88 visits up to 194 KiB. The prototype applies the same unifier separately to two sets of simplified descriptors.

| Pool | Groups of eight visits | Tokens per page | KiB per visit | KiB per block |
|---|---:|---:|---:|---:|
| Full attention | 1 | 32 | 97 | 776 |
| BF16 sliding and convolution | 5 sliding and 6 convolution | 32 sliding or 8 convolution | 128 | 1,024 |

IDs are local to each pool. Both reserve ID zero. Admission checks both capacities before allocating. Only touched blocks get byte buffers. The long runs exercise allocation metadata without materialising multi-GiB tensors.

## Single-request projection in GiB

Add a 512-token suffix and 256 output positions to each history. Admission includes window blocks and null blocks. Full history alone drops from 8 to 6.0625 GiB at 256K. These ordinary Mini figures exclude DSpark draft storage, retained inactive requests, weights, graphs, scratch and allocator overhead.

| History | Tokens in flight | BF16 | Previous 64-token values-only | Split values-only | INT8 keys and values |
|---|---:|---:|---:|---:|---:|
| 256K | 2,048 | 10.010 | 9.091 | 8.067 | 6.186 |
| 256K | 4,096 | 11.822 | 11.838 | 9.880 | 8.055 |
| 256K | 8,192 | 15.447 | 17.332 | 13.505 | 11.793 |
| 512K | 2,048 | 18.010 | 15.153 | 14.130 | 10.311 |
| 512K | 4,096 | 19.822 | 17.900 | 15.942 | 12.180 |
| 512K | 8,192 | 23.447 | 23.395 | 19.567 | 15.918 |

The last row for each length uses a 4,096-token budget with two concurrent batches at PP1. The others use one batch. All 18 control byte counts matched the [previous projections](runs/kv-cpu-pilot/policy_layout.json) at equal in-flight counts.

## CPU checks and limits

- The [byte tests](tests/tiers/cpu/test_mini_v8_cpu.py) cover all 2,048 vectors in an eight-visit block in both head-first and token-first order. They verify key bits, signed values, scales, neighbour isolation, rollback across page boundaries and recycled rows. The valid-row mask is a CPU test aid excluded from payload sizes.
- The 256K rolling prefill with 4,096 tokens in flight made 238,264 window allocations. Peak occupancy was 3,883 blocks against 3,889 reserved.
- The pinned hybrid lookup with synthetic hashes returned 262,144 tokens for a changed branch and 262,624 for a repeat. Losing a final sliding or convolution block reduced the hit to 245,760. Losing the first full page after 65,536 capped the hit there. Reset returned zero. Lookup and allocation were tested independently.
- **Fixed pools can strand space.** Four branches sharing the same 256K history, each adding 32 inputs and 256 outputs, needed 8,228 full blocks versus 8,216 for one reader with the longer suffix. The extra 12 blocks cost 9.094 MiB. Even with 12 spare window blocks the single-reader partition refused that demand without leaking IDs. This tests full-block sharing only. A serving planner would also need to reserve partial pages, lookahead, draft and per-reader window capacity.

Future integration would need to size both pools against concurrent request traces and route pool-local IDs through vLLM block tables and eviction. GPU memory use, throughput and model accuracy remain unmeasured for this layout.

## Reproduce

Run from the checkout with pinned vLLM 0.35.0 sources under `staging/vllm-0.35.0`. Choose a fresh output filename. The tests alone need only pytest and the checkout.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/tiers/cpu/test_mini_v8_cpu.py
.\.venv\Scripts\python.exe -B -m scripts.mini_v8_cpu runs/mini-v8-cpu/replay.json
```

The [local report](runs/mini-v8-cpu/layout.json) includes exact bytes, hit lengths, pool counts and the script digest.
