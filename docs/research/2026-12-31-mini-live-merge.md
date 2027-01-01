# Mini full attention with a live merge bound · 31 December 2026

**Keep the live bound for further opt-in testing.** With a 256K reservation and two 4K requests, the gated merge fell from 152.11 to 12.82 µs. Total attention time including scratch preparation fell from 492.85 to 350.67 µs. The same requests with compact tables took about 60 µs in either arm. The remaining reservation cost warrants a separate scratch study.

These are diagnostic graph timings on one MI210 with synthetic TP2 rank shapes. Job 13219 exercised no checkpoint, second rank, collectives, DSpark or serving. Q16 stays the default. The [earlier model comparison](2026-12-31-mini-q8-quality.md) did not exercise this new merge.

## What changed

The [probe](../../scripts/mini_merge.py) compares the ordinary Q8v path from the [rank study](2026-12-31-mini-q8-rank.md) with the same reader and full scratch clearing. The only change is the merge loop bound. For each packed query row the candidate looks up its request on device and merges up to the current sequence length rounded up to 64-key tiles. The physical LSE stride still spans the entire reservation. Future keys within the current request retain their causal mask. Padding and empty requests use the stock merge's zero output.

The [predeclared screen](https://github.com/n1024829/vllm-mi250/issues/414#issuecomment-8260885926) passed. All 72 short-history pairs favored the live bound. Median paired savings were 28.8% on short-in-long, 36.8% on short1 and 30.3% on short2. Each required at least nine wins in 12 per pass and a median ratio at most 0.95 in every order. The worst long-history order median was 1.0023 against a ceiling of 1.05. Neither compact control showed a consistent total gain.

## Correctness and cost

Both passes matched installed Q16 bitwise on all 11 [fixtures](../../scripts/mini_reader_rank.py), including poison, aliasing, replacement, owner isolation, shrink to one query at length 65, cancellation, refill and fresh Q16 rollback. Each graph was checked before timing. The 22 output digests also matched the earlier job 13097 controls. The Q8v code object changed from the earlier build with source line shifts in parity.py. The executable ELF .text section matched across both jobs.

The audit checked 44 timing records, 12 alternating pairs per record, five warmed replays per sample and distinct compiled merge dispatches. Both processes used the same reader and merge binaries for each fixture. Peak PyTorch allocation was 1,896,876,032 bytes (1.77 GiB) for the probe. Both processes warned that the profiling intercept queue used a system-memory ring without preserving descriptor priority or CU mask. No kernel fallback was observed.

## Diagnostic timings

Full and Live show medians over all 24 samples per arm in microseconds. AB runs Full first and BA runs Live first. Each order column gives the two medians of paired Live/Full times for that pass. The range covers all 24 ratios. Wins count strictly lower Live times per pass. The second process reversed fixture order.

### Total component

| Case | Full µs | Live µs | Forward AB / BA | Reverse AB / BA | Ratio range | Wins F / R |
|---|---:|---:|---:|---:|---:|---:|
| compact-one | 36.37 | 36.38 | 0.9678 / 1.0053 | 1.0013 / 1.0035 | 0.9532–1.0370 | 6 / 3 |
| compact-two | 60.29 | 60.34 | 1.0021 / 0.9934 | 1.0064 / 1.0067 | 0.9749–1.0274 | 8 / 3 |
| short-in-long | 492.85 | 350.67 | 0.7089 / 0.7133 | 0.7127 / 0.7127 | 0.7069–0.7222 | 12 / 12 |
| short1 | 276.43 | 174.37 | 0.6284 / 0.6303 | 0.6332 / 0.6316 | 0.6194–0.6409 | 12 / 12 |
| short2 | 471.71 | 329.01 | 0.6941 / 0.6991 | 0.6973 / 0.6950 | 0.6901–0.7033 | 12 / 12 |
| solo | 1198.91 | 1189.70 | 0.9988 / 1.0001 | 0.9998 / 1.0023 | 0.9788–1.0046 | 8 / 5 |
| burst | 2289.81 | 2288.98 | 0.9998 / 0.9990 | 1.0004 / 0.9997 | 0.9933–1.0035 | 7 / 6 |
| padded | 2071.47 | 2070.21 | 1.0004 / 0.9999 | 0.9989 / 0.9996 | 0.9945–1.0065 | 6 / 7 |
| late | 2289.78 | 2291.65 | 0.9986 / 1.0007 | 1.0018 / 1.0009 | 0.9964–1.0060 | 7 / 3 |
| shared | 2285.65 | 2285.81 | 1.0021 / 1.0019 | 1.0001 / 0.9993 | 0.9972–1.0058 | 3 / 6 |
| shared-single | 1640.58 | 1640.16 | 0.9994 / 0.9996 | 1.0009 / 0.9992 | 0.9980–1.0020 | 8 / 6 |

### Isolated gated merge

| Case | Full µs | Live µs | Forward AB / BA | Reverse AB / BA | Ratio range | Wins F / R |
|---|---:|---:|---:|---:|---:|---:|
| compact-one | 9.90 | 9.89 | 0.9967 / 1.0000 | 0.9904 / 1.0097 | 0.7520–1.0541 | 6 / 6 |
| compact-two | 12.26 | 12.45 | 1.0225 / 1.0225 | 1.0128 / 1.0194 | 0.9675–1.1707 | 2 / 0 |
| short-in-long | 152.11 | 12.82 | 0.0839 / 0.0816 | 0.0852 / 0.0865 | 0.0813–0.0967 | 12 / 12 |
| short1 | 117.73 | 10.27 | 0.0878 / 0.0873 | 0.0870 / 0.0864 | 0.0856–0.0897 | 12 / 12 |
| short2 | 141.09 | 10.85 | 0.0778 / 0.0773 | 0.0760 / 0.0757 | 0.0750–0.0797 | 12 / 12 |
| solo | 197.31 | 197.23 | 1.0059 / 1.0029 | 1.0060 / 1.0007 | 0.9892–1.0172 | 2 / 4 |
| burst | 312.30 | 312.13 | 1.0047 / 0.9991 | 0.9987 / 0.9991 | 0.9600–1.0212 | 4 / 6 |
| padded | 227.20 | 224.61 | 0.9954 / 0.9837 | 0.9855 / 0.9962 | 0.9461–1.0434 | 9 / 7 |
| late | 311.12 | 313.54 | 1.0144 / 1.0030 | 1.0000 / 1.0014 | 0.9846–1.0172 | 4 / 6 |
| shared | 313.90 | 314.77 | 0.9993 / 0.9968 | 1.0025 / 1.0049 | 0.9795–1.0208 | 7 / 3 |
| shared-single | 149.01 | 149.20 | 1.0032 / 0.9998 | 0.9987 / 1.0019 | 0.9932–1.0104 | 4 / 4 |

## Reproduction and rollback

- Slurm 13219 completed in 85 s, exit 0. [Tested revision 8b5fcfc](https://github.com/n1024829/vllm-mi250/commit/8b5fcfc5bb8e77274264113da02eea37e2423845) on ce1feba. One MI210, 104 CUs, gfx90a, 68,702,699,520 visible bytes.
- HIP 7.16.26385, torch 2.13.0+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, vLLM 0.35.0+rocm101. BF16 operands, FP32 accumulation, 12 query and four KV heads. One request uses 52 splits and two use 26. The merge uses one wave with FP fusion disabled.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`
- SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `c790a18cf981b3797225bd8d53f59543906ca0d3c146cf1905b8b7f38f923756`
- Installed site SHA-256 `d116e2c845476175684e5333e94635cd71b913673dea07914e010bb6ac736ae2`
- Forward and reverse JSONL SHA-256 `5f9a426317737e4242628590938f247a2c5c67c007e4cb117869f04f6ebdca38` and `0952d4bc5e36243a95c30926f5e82fdbdb35c7f5896fd7c1afdefef65a6f6d08`.

Use the [rank study environment](2026-12-31-mini-q8-rank.md) with the wheel built from the tested revision, a fresh private output directory and separate caches. Run inside a single MI210 allocation.

~~~bash
set -eu
unset AMDGCN_USE_BUFFER_OPS
for pass in forward reverse; do
    args=()
    if [[ "$pass" == reverse ]]; then args+=(--reverse); fi
    TRITON_CACHE_DIR="$OUT/triton-$pass" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor-$pass" \
      python -u -m scripts.mini_merge "$OUT/code-$pass" "${args[@]}" > "$OUT/$pass.jsonl"
done
~~~

Require a final complete record in both files, exactly one verified record per fixture and identical output and dispatch digests across passes. Roll back by discarding the probe graphs and using ordinary Q16. No installed kernel or serving configuration changed.
