# Mini 1M shared context on CPU · 31 December 2026

[Issue #332](https://github.com/n1024829/vllm-mi250/issues/332) covers request planning and evidence review. The [request runner](../../scripts/mini_1m.py) ports the shared workload from the [parked study](https://github.com/n1024829/vllm-mi250/blob/72c1168/scripts/mini_mi250_long.py). It keeps the 1M geometry outside the serving registry. The existing worker and Phase 1 evidence formats remain unchanged.

## Position and memory limits

The publisher limit of 1,048,576 positions includes 1,047,776 input tokens, 512 suffix tokens, 256 reply tokens and 32 in flight. A full 1,048,576-token input followed by even one reply token would require separate position-extension qualification.

| TP | Slots | BF16 attention block | Warm cached tokens | Full-attention KV per rank | All attention histories plus conv per rank |
|---|---:|---:|---:|---:|---:|
| 2 | 1 | 32 | 1,047,776 | 16 GiB | 102 GiB + 3 MiB |
| 4 | 2 | 64 | 1,047,744 | 16 GiB | 102 GiB + 6 MiB |

The [capacity calculation](../../src/vllm_cdna2/models/inkling2_mini/mini_long.py) counts eight full attention caches, 40 local, three draft and 48 convolution caches. The last column charges all attention layers for full history. It exceeds the 58.87 GiB planning budget at 92% of 68,702,699,520 visible bytes. Actual fit depends on sliding-window reuse, weights, graph buffers, allocator overhead and cache retention. These are arithmetic estimates only.

## Reproduce the CPU plan

From the checkout with the package installed, run

~~~sh
bash scripts/mini-1m.sh plan --tp 2 --sampler greedy --port 24000
bash scripts/mini-1m.sh plan --tp 4 --sampler probabilistic --port 24000
python -m pytest --tier cpu tests/cpu/test_mini_1m.py
~~~

Both samplers use the checkpoint's DSpark proposal and standard rejection settings. The command and environment in the plan describe the expected server. They do not start a worker or attest to a running server.

The cold request has 1,048,288 prompt tokens and must return 32 tokens with zero cache hits and first-token latency at most 720 seconds. The warm reader changes the first suffix token at 1,047,776 and appends a 32-token suffix in total. TP4 rounds the cache hit down to the last complete 64-token block. The final request must receive a context-length rejection for 1,048,576 input tokens plus one requested token.

For a separately managed loopback server, the wrapper accepts `run` with the same options and `--attempt` pointing to a fresh directory. It records counts, recipe hashes, timings and stop reasons without prompt or output arrays. Use `review` with the same arguments to recompute the plan, request checks, summary and manifest offline. Failed or cancelled runs remain incomplete. Keep the attempt separate from Phase 1 evidence.

A successful review covers the request protocol alone. [TP4 worker support](https://github.com/n1024829/vllm-mi250/issues/333) and [device qualification](https://github.com/n1024829/vllm-mi250/issues/334) remain separate. Keep current serving profiles and use the existing 4K control for rollback.
