# Mini DSpark diagnostic handoff

This plan is dormant. It grants no access or execution authority. Keep the next authorised supervised session, its receipts, and any cache experiments separate from the active campaign. The desktop report is in [DSPARK-DESKTOP.md](../DSPARK-DESKTOP.md).

## Admission and order

1. Start with **ordinary Mini**. The latest local diagnostics still have two original length stops. Rerun the original screening-5/none and tool/none unchanged on the selected build with the other three controls (screening-5/low, screening-6/low, tool/named). Use the current ordinary thresholds and pass the complete suite before admitting any speculation. Extra headroom and answer-first variants are diagnostics only.
2. Use one MI210, Mini TP1, the pinned image, the same verified parity build for both arms, BF16 target and KV, dedicated 54-tensor MTP, 4,096 context, 512-token chunks, greedy, seed 7, seven proposals, standard rejection, prefix cache off. Preserve runtime_cpu, registration, GPU, attention witness, architecture, three traces and checks, chunked isolation, both complete model suites, and the five original reasoning checks. Require the original numbers of tests, no errors or skips and the original quality criteria. Use the current supervised diagnostic runner. The desktop base predates the uncommitted 23-job runner and its bounded attention changes. Review and rebuild from one integrated source before device use.
3. Run **the unchanged comparison** in the order smoke → eager → decode-graph. See [the job definitions](../scripts/parity-handoff.py) and [comparison](../cdna2/spec_bench.py). Smoke earns no rate. Keep both 1,024/128 prompts, three warmups per start, five measurements per start, two fresh starts per method in opposite orders, positive acceptance and full recovery checks. Require all IDs including warmups, raw dispatch, counters, memory, FULL target widths 1 and 8, and live draft replay. Retain the eager hash and compare graph IDs against eager. The successful ordinary jobs and their raw evidence must belong to this same session and build.
4. **Stop on missing execution evidence.** On the desktop the actual scheduler method and shared proposer with stub storage exercised a context-only path for both non-final prefill and a known terminal step. See [the witness](../scripts/dspark_skip.py). A successful K=0 call has no generation callback. The original classifier rejects a null execution field. If reproduced on smoke, preserve the refusal. Review the worker arguments for just the first 512-token chunk, final prefill chunk and first verification of a single prompt. A separate diagnostic can record explicit requested K, phase, width and context storage. Do not infer K=0 from a null callback, recategorise eager work as graph, discount missing counters, or advance past a failed original gate. No change to the original comparison was made.
5. Only after the fixed gates pass, use [the separate driver](../scripts/dspark_device.py) for native workloads. The device subcommand expects the original private results directory with status.json, reasoning receipt and original per-engine data. Preserve the same absolute paths used by those receipts for verification. The driver checks the five original controls through the existing verifier with the two diagnostic arms and marker scores, binds their receipt to the recorded job hash, rechecks the raw smoke streams, counters and calls, then re-verifies the complete fixed pairs. The supervised runner remains responsible for validating the ordinary raw test collections and logs. Independent accuracy calibration is still required before any promotion.

## Follow-up jobs inside the supervised image

Bind the additional scripts, both workload files, freshly built site and wheel, private prepared input digest, immutable command, budget and evidence checks into the reviewed job inventory first. The original 17-job packer does not automatically include the new scripts. Do not change an existing queue. Use separate read-only copies of the private inputs and gates, private outputs, per-engine caches, and the verified image with only the intended device. Put the checkout root, tests and the plugin site on PYTHONPATH. Do not export raw receipts or prompts. Each invocation below is one future job, given as Python arguments. Without `--execute` the driver prints a plan and returns before inspecting a device, touching the output or opening a socket.

```sh
python -m scripts.dspark_device
python -m scripts.dspark_device --probe
# Future admitted jobs only, using the same flags and files on both sides.
common="--inputs /private/inputs.json --controls /private/original --repeats 3"
python -m scripts.dspark_device --execute $common --concurrency 1 --mode eager --output /private/c1/eager
python -m scripts.dspark_device --execute $common --concurrency 1 --mode decode-graph --output /private/c1/decode-graph
python -m scripts.dspark_cost measured /private/c1/decode-graph /private/c1/cost.json
```

Keep graph and eager siblings. A changed eager plan or evidence file blocks graph. Repeat at 2, then 4 and 16 with fresh roots. Screen with three repeats and confirm separately with five, including fresh eager runs. Each visit sends native **token IDs** through completions, with no extra special tokens, no tool execution, natural EOS and the manifest cap. Held-out inputs are excluded from warmup and CPU acceptance. Inspect lengths and frame states, including unfinished outputs at the cap. The tool check requires a declared single name and its exact compact empty-arguments wrapper. Automatic tool choice can decline the call. A well-formed stop says nothing about answer quality. No independent application score is inferred. Extremely short streams without a measurable decode interval cannot earn rates.

| Simultaneous requests | Eager | Graph target widths ordinary / speculative | Required evidence |
|---|---|---|---|
| 1 | Planned | 1 / 8 | Serial verification in each phase |
| 2 | Planned | 2 / 16 at full overlap, 1 / 8 on tails | Client and scheduler overlap, batched live proposals and FULL counts |
| 4 | Planned | 4 / 32 unsupported | No graph claim under current capture list |
| 16 | Planned | 16 / 128 unsupported | Repeats four of twelve inputs, requires sixteen distinct live request IDs |

Use the serial results to inspect individual workloads. The concurrent unit is a mixed cohort. Rotate through the sorted manifest in contiguous groups with wraparound. Compare per-request IDs, stops, usage, timing boundaries, phase-aligned Prometheus deltas, scheduler request IDs and prompt hashes, sampled HBM, and the common streaming interval. Reject evictions, preemptions, restarts, missing evidence or any drift. The replay verifier requires at least one observed FULL count at the requested simultaneous width and sufficient measured FULL rows across widths. It verifies actual DSpark calls independently via worker callbacks. Counts are aggregated stock log evidence, not individually correlated hardware traces. A mixed call falling back to eager during a requested graph run fails conservatively. Capture sizes 4 and 16 would require an isolated new build and a separate rehearsal across all tail sizes.

The worker records requested proposal counts only when the new marker asks for them. Explicitly observed K=0 supplies **no** live proposal proof. Permit a non-eligible pure prefill, or a final eight-wide verification consistent with a cap exit. Never admit missing K, a callback inconsistent with K, ambiguous mixed K=0, or a phase without live calls. The existing positive-acceptance check still applies to the fixed gate. The new workload admits flat zero acceptance only with actual steps, verified and proposed tokens, seven intact zero position deltas, both phase counts and positive timings. Require identical greedy outputs for repeats, including warmups. After the initial anchor of each request, emitted tokens must fit within the sum of verified steps and accepted proposals.

## Isolated cache probe

After serial correctness, reserve a separate job for the first cache experiment. No timed claim.

```sh
python -m scripts.dspark_device --execute $common --probe --output /private/cache4k
```

Use three fresh eager engines in order, ordinary off, DSpark off, DSpark on. The probe changes a private copy of the validated 4K command only inside the last process. It checks live settings, 64-token hit alignment and a 1,024-token periodic interval. Compare 32 fixed output IDs (ignore EOS only in this probe) for each 1,089-token input against the corresponding cold control. Require hits of 0, 1,024, 1,024, 1,088 and 0 for cold, changed suffix, seven extra shared tokens before divergence, repeat and post-reset respectively. Both off arms must report zero. Keep raw usage, exact inputs, verified counters and worker evidence. Stop on a mismatch, wrong hit, missing row or unsupported allocation. Matching target IDs can conceal stale draft KV. Before scaling, instrument a separate untimed device run to compare per-layer context K/V, last-valid-row features, draft IDs and rejection positions against cache off. Include reversed slot order, a paged eviction, a partial checkpoint hit, mixed prompt/decode and changing rejections.

Only then assess long-context capacity with all draft groups on the chosen site. Keep 256K separate. Reproduce cold and several distinct 512-token turns at history 262,144 and interval 16,384, plus branches before and between checkpoints. Require correct hits, natural lookup answers and independent fixed-target scores, then per-arm warmups, reversed timing order, transport-inclusive first token, 255 decode intervals for a fixed 256-token stream, complete usage and HBM. Measure admission first. A planner refusal, crash, missed checkpoint, slow recomputation or changed score is its own finding. Never substitute a short-context timing estimate for this test.
