# Mini graph memory on MI210

The reported jump from roughly 0.4 GB at four users to 2 GB at eight is an unverified observation. The first question is how many **additional bytes per device** vLLM retains when it captures for eight slots, and how much KV capacity that costs. This check measures startup on one MI210, TP1. It cannot establish live concurrency, decode speed or per-rank costs on a sharded MI250 model.

## Launcher

The [next session](prompts/mi210-next.md) keeps the sealed 256K cache test first. Its worker, inputs and pass criteria are unchanged. The [derived launcher](runs/mi210-graph/candidate/) mounts the [probe](scripts/mi210/graph_memory.py) read-only in the same offline container. After the long server exits successfully it runs fresh 4K servers serially, checks health and configuration and closes each without sending generation requests. The launcher's own 165-minute deadline and the 75-minute shutdown reserve still apply. Allow nine minutes per start plus 90 seconds of cleanup margin before admitting it. A failure ends the sweep. Never extend the booking for missing cases.

Use these offline checks from the workspace root. Compare the printed plan to the [frozen queue](runs/mi210-graph/queue.json). The [checker](scripts/mi210/graph_next.py) verifies the original releases, the new launcher index, the probe source and every deployed member.

~~~powershell
$p='.\.venv\Scripts\python.exe'
$l='runs/mi210-graph/candidate'
$env:PYTHONPATH="$PWD"
& $p -B -m scripts.mi210.graph_next
& $p -B runs/mi210-graph/capture_check.py
& $p -B "$l/precheck.py"
& $p -B "$l/monitor.py" test
& $p -B "$l/collect.py" test
wsl.exe -d Ubuntu -- python3 -B runs/mi210-graph/rehearse.py candidate
~~~

The [capture rehearsal](runs/mi210-graph/capture_check.py) ran the pinned vLLM manager loop with simulated counters for 54 FULL graphs across the eight cases. The [Linux rehearsal](runs/mi210-graph/rehearse.py) rebuilt the wheels from the payload, exercised startup and collection with mock servers and refused a late start. These checks provide no device memory measurements. The [CPU tests](tests/tiers/cpu/test_graph_memory.py) cover missing, duplicated and mislabelled shapes, controller integrity and a partial result after an out-of-memory error.

Only after fresh authorisation covering these probes, one boot, the time allowance and guest fallback, follow the [private sequence](runs/mini-cache-prep-1218/HANDOFF.md#future-boot-only) with the **new** `$l` above. Replace the old reservation argument with `--approved-330-minutes-one-boot-guest-timer-and-graph-probes`. The remaining operation names and order stay unchanged. Preserve the original files. The graph-aware payload SHA-256 is `0b3549d42053f43a94d2b6e3941fcd4a91845c68c64c417e95a925eebe908d71`.

## Comparisons in launch order

Keep the same Mini checkpoint, BF16 KV, 4,096 model window, 512-token scheduling budget and prefix caching off. DSpark uses seven greedy proposals, so a graph for eight requests processes 64 rows. The diagnostic wheels extend packed expert selection through 64 rows for these startup probes. This does not qualify those kernels for live use. Ordinary starts use the frozen control site without a draft, with one row per request.

| Case | Slots | Captured request counts | What the comparison tests |
| --- | ---: | --- | --- |
| four | 4 | 1–4 | Baseline for the reported increase |
| eight | 8 | 1–8 | Total change with both slots and graphs expanded |
| capped | 8 | 1–4 | Extra slots at fixed graph sizes |
| widest | 8 | 8 | Cost of the largest shape alone |
| sparse | 8 | 1, 2, 4, 8 | Savings from fewer intermediate shapes |
| eager | 8 | None | Capacity with graph capture disabled |
| ordinary4 | 4 | 1–4 | Ordinary decoding baseline |
| ordinary8 | 8 | 1–8 | Scaling with the draft and verification path removed |

## CPU analysis

After checksum verification, run `python -B -m scripts.mi210.graph_memory PATH_TO_COMPACT_JSON` locally. Keep the compact file with the queue, payload digest and session ledger. The CLI validates the shape lists and reports signed differences only for available pairs. Inspect `graph_memory.stop` on incomplete runs. A successful long result can accompany a failed or skipped memory check. A log OOM marker is a lead for private review.

* Start with **eight minus four**. Split it into **capped minus four** and **eight minus capped**. Check the actual KV token change alongside the byte difference. The runtime uses a profiling estimate when budgeting KV on this pinned configuration. A large overestimate can reduce capacity even when final captures are small.
* Compare **eight minus widest** and **eight minus sparse**. If the largest shape dominates, inspect workspace sizes at 32 versus 64 rows. If intermediate shapes dominate, use the measured grids and an observed batch histogram to count padding or eager fallbacks on CPU. Keep latency and replay validation for a later GPU comparison.
* Compare ordinary four-to-eight scaling with DSpark. This changes weights, verification width and expert dispatch as well as the draft graphs. Use the separate target and draft records to narrow the cause. Avoid extrapolating a single pair to 16 slots or multiplying TP1 figures into a TP8 forecast.

### Reading the compact record

All counters ending in `_bytes` use bytes. Divide by 1,073,741,824 for GiB. Each case stores the requested budget, model memory, transient headroom, KV budget and tokens, plus the sampled device peak across startup. The one-second sampler can miss brief spikes.

* `profile_bytes` measures a temporary profiling pass when present. `estimate_bytes` is the amount budgeted by vLLM. `capture_bytes` is the final free-memory drop reported by the pinned [runner](staging/vllm-0.35.0/vllm/v1/worker/gpu/model_runner.py). Never add these three values. The long server contributes only rounded log readings in order, with no assumption about which pass ran.
* Each manager records its role and a pool index local to that process. Equal indices identify the same configured pool. The [capture hook](staging/vllm-0.35.0/vllm/v1/worker/gpu/cudagraph_utils.py) records each FULL shape in capture order as `[requests, rows, signed free-memory drop in bytes]`. Snapshot triples give free device bytes, PyTorch allocated bytes and PyTorch reserved bytes before and after each manager and after warmup.
* The residual is final capture bytes minus the individual FULL deltas. It includes setup, warmup, allocator reuse and cache release, and can be negative. The deltas depend on capture order. Use the measured alternative starts to evaluate savings. A single start per case is exploratory.
