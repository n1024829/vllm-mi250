# M2.40 · Reuse packed KV expansion buffers · 23 December 2026

[Ordered attention](../../src/vllm_cdna2/models/mistral5_nano/ordered_attention.py) currently expands 512 FP8 codes per key through an FP32 lookup table with int64 indices, repeats four scales to 512 elements and multiplies into new storage. The [isolated prototype](../../scripts/nano_kv_scratch.py) copies codes to reusable int32 indices, gathers into reusable FP32 values and scales four groups of 128 in place. It reads the same FP32 scale bytes with a strided view. No serving code, precision or weights change.

A workspace belongs to a single serialized caller on one stream. Consume its borrowed output before the next expansion. Do not reuse across concurrent readers or capture streams. Upstream [graph buffers](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/cudagraph_utils.py) handle stock capture shapes. Nano uses its own ordered path and eager host. Its graph owner would need to pin any future workspace across capture and drain the stream before replacement.

At 8 × 2,048 keys, explicit scratch holds 32 MiB of indices and 32 MiB of values. The baseline lookup alone has 64 MiB of indices and 32 MiB of values live together. Repeated scales and a separate product accompany the lookup result during scaling. Exclude the common packed rows, lookup table, allocator overhead and any internal index conversion. Check the **measured** peak before inferring savings. Persistent scratch can increase steady residency for short requests.

## CPU experiment

Run `python -m pytest --tier draft_cpu tests/draft_cpu/test_nano_kv_scratch.py` then `OMP_NUM_THREADS=1 python -m scripts.nano_kv_scratch`. The synthetic screen requires bitwise FP32 agreement before timing and again after reuse. The [tests](../../tests/draft_cpu/test_nano_kv_scratch.py) also compare to the independent FP8 row unpacker, vary live extents on fixed addresses and check isolated owners.

Ryzen AI Max+ 388, Windows CPU PyTorch 2.16.0, one thread, seed 40, seven synchronized-by-return calls per arm after one warmup. Values in milliseconds, median [minimum, maximum]. A and B mean control and scratch. These host measurements are sensitive to background activity.

| Rows × width | A in AB | B in AB | B in BA | A in BA |
|---|---:|---:|---:|---:|
| 1 × 128 | 0.173 [0.169, 0.204] | 0.125 [0.110, 0.141] | 0.073 [0.072, 0.121] | 0.097 [0.096, 0.104] |
| 1 × 2048 | 2.254 [1.485, 3.203] | 1.285 [0.959, 1.689] | 1.097 [0.934, 1.771] | 2.448 [1.378, 2.949] |
| 4 × 128 | 0.418 [0.321, 0.471] | 0.303 [0.244, 0.344] | 0.332 [0.242, 0.680] | 0.483 [0.350, 0.628] |
| 4 × 2048 | 9.554 [7.932, 11.905] | 5.916 [4.688, 6.883] | 6.199 [5.020, 8.610] | 9.347 [6.877, 13.159] |
| 8 × 128 | 0.654 [0.640, 0.749] | 0.800 [0.794, 0.826] | 0.854 [0.828, 0.870] | 1.220 [1.214, 1.242] |
| 8 × 2048 | 17.268 [16.192, 22.734] | 8.619 [7.887, 10.282] | 10.295 [8.379, 12.004] | 18.006 [16.031, 18.844] |

The largest shape improves in both CPU orders. The 8 × 128 ordering reverses. There is no GPU result, graph compatibility claim or end-to-end speedup.

The table predates a stricter validation pass. The revised screen freezes a host reference before either order, checks the actual warmup and every synchronized output bitwise, and compares the packed rows and lookup table after each arm. The copies and comparisons occur outside the sample interval but can affect cache state between calls. Keep any new results separate from the historical timings.

## Independent device screen

Budget 10 minutes on one allocated MI250 die, no checkpoint or graph. Allow at least 1 GiB of free device memory for the synthetic tensors plus runtime overhead. Use a clean checkout of the recorded commit, pinned offline image and matching installed wheel. Record their digests. Keep driver scripts from that checkout on the read-only bind and preserve Slurm device visibility and job ID. Inside the allocated step run `python -m scripts.nano_kv_scratch --slurm-gfx90a`. The script checks a single visible gfx90a device and reports both orders and peak allocated bytes above the fixture baseline, including scratch allocation.

Require two clean fresh-process runs with all six shapes, both launch orders, bitwise agreement before and after timing, no allocation errors, lower peak on the largest shape and no median regression in either order before considering integration at a given shape. Reject unsupported int32 dispatch or increased peak. Report medians and ranges separately by order and shape. Stop on any failure and discard the process. No flags or buffers persist in the model. Eventual runtime integration requires fresh full-model parity, dispatch, replay, residency, rollback and timing on a separate build.
