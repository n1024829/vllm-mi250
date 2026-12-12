# MI210 readiness and first run

**The Linux plugin is built for the first MI210 experiment. Deployment still needs target-host verification.** The local checks cover the wheel, pinned vLLM source and CPU campaign. The Docker image, complete Mini checkpoint and ROCm serving path still need verification on the rental. Production serving remains unqualified.

## What the preparation produced

| Task | Verified evidence | Gate still open |
|---|---|---|
| A1 | [Model lock](cdna2/data/models.lock.json), [headers](cdna2/data/headers.lock.json), five pinned sample groups and 240 complete projection rows across ten matrices. Registry and all three Inkling precision sidecars verified | Stage the authorised Mini snapshot and hash every required file |
| A2 | Two matching builds per toolchain, 20 allowed generated AMD files, one entry point. Stock v0.35.0 commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914` matches the archive and 3,745-file Python source fingerprint. Static check covered 62 imported names and the serving options | Import and parse in the locked Linux image. The legacy control is optional |
| A3 | WSL loaded the inactive entry point. CPU tests reject non-gfx90a activation, incorrect recipes, invalid cache owners and missing ranks | Resolve both architectures and the selected quantiser under ROCm. Confirm 24 layers and 48 separate KV and convolution visits on Mini |
| A4 | Exact packing, scales, activation rounding, routing, shard ownership, loop sequence, shared expert and independent logit scoring fixtures | Authorise and verify independent full-model evidence, calibrated numerical envelopes and free-running continuations |
| A5 | HTTP token accounting, failure replay and fresh-engine orchestration tested with fixtures. Separate in-process and slot diagnostics prepared | Test live co-batching, cache hits, graph replay, eager metadata and production shapes |
| A6 | Synthetic projections and routing, official prefix probes, grouped and single-row candidates and per-format reporting | Compile and profile on gfx90a. Kernel changes and Petit comparisons depend on measured bottlenecks and supported shapes |
| A7 | Deadline checks, locks, killed supervisor, failed transfer, retries, offline reconstruction and checksums exercised | Check the target mount, physical device allocation, runtime and provider stop |
| A8 | Windows and Ubuntu WSL CPU suites and both simulated device counts. Check the [hosted run](https://github.com/n1024829/vllm-mi250/actions/workflows/compatibility.yml) for the exact commit | Rehearse the handoff on the authorised Linux host |

WSL exposes an RX 9070 (`gfx1201`) through `/dev/dxg`. It has ROCm tools, with no Docker, Podman, `/dev/kfd`, `/dev/dri`, vLLM, PyTorch or Triton in the inspected environment. This excludes live CDNA 2 testing. No architecture gate was relaxed. MI250 requires separate topology, communication, memory, isolation and performance measurements.

## Available CPU commands

Use Python 3.10+ and a fresh output path. The controller and offline reports use the standard library. The CPU pytest tier passed 105 cases on each of Windows and Ubuntu WSL. The scripts passed Bash syntax checks on Ubuntu. Earlier rehearsals rebuilt all ten report files byte-for-byte and verified 97 and 103 checksummed members for one and two simulated devices. Hardware prerequisites, coverage from the frozen image and the standalone profiling commands are in the [test guide](TESTING.md#run-the-pytest-tiers).

~~~sh
python -m pip install ".[test]"
python -m pytest --tier cpu
python -m cdna2 doctor
python -m cdna2 prepare
python -m cdna2 prepare --verify-samples staging/official-prefixes --cap-bytes 5242880
python scripts/rehearse.py runs/local-rehearsal
for script in scripts/*.sh; do bash -n "$script"; done
~~~

The rehearsal plans and runs both simulated queues, resumes, analyses, exports, verifies the sidecar and all ZIP members and rebuilds each report from the redacted archive. Expect two deliberate failures, an OOM, a crash, a timeout, one successful retry, a missing model and unsupported capabilities. The faster contaminated and drifting profiles must lose. All simulated rates are fictitious.

The official pack reserved 4,240,848 bytes including headers, of which 2,106,888 bytes are tensor prefixes. Its canonical manifest digest and each content hash are checked. A 4 MiB cap is insufficient. With explicit transfer room only, use `python -m cdna2 prepare --cap-bytes 5242880 --output staging/official-prefixes`. A rejected or missing pack blocks only its real-prefix trials. The packed projection rows come from expert zero.

## Small and Ergo before rental

Run these offline checks from the repository root. A staged pack is needed only for the separate `prepare --verify-samples` command above. The CPU matrix emits JSON Lines with one digest per case. It covers the five model/format profiles with 1, 2, 4 and 16 tokens.

~~~sh
python -m cdna2.expert_fixture
python -m cdna2.expert_plan ranges
python -m cdna2.expert_plan residency --gpus 1 --host-gib 512 --bandwidth-gbs 24 --hit-rate 0
python -m cdna2.expert_plan residency --gpus 2 --host-gib 512 --bandwidth-gbs 24 --hit-rate 0
~~~

| Official source | Complete up or gate/up rows | Complete down rows | Router coverage |
|---|---:|---:|---|
| Small layer 0 NVFP4 | 28 | 56 | 7 of 384 expert rows |
| Small layer 40 MXFP8 | 14 | 28 | 7 of 384 expert rows |
| Small-MXFP8 layer 0 | 14 | 28 | 7 of 384 expert rows |
| Ergo layer 1 MXFP4 | 16 | 32 | 128 input coordinates across all 256 experts |
| Ergo-mxfp8 layer 1 | 8 | 16 | 128 input coordinates across all 256 experts |

The [probe lock](cdna2/data/probes.lock.json) records regression fingerprints for all complete projection rows, all five bias vectors and the available router rows. Ergo additionally uses four rows from each shared projection, two routed RMS scale vectors and one shared RMS scale vector per release. Small has fewer than eight complete router rows. Only a zero-input bias check can select among all 384 experts with this sample. Ergo uses a sparse input with the unsampled coordinates set to zero. See [the test details](TESTING.md#grouped-expert-diagnostics).

### Additional samples

`ranges` prints an offline plan. The optional expanded sample uses **81 exact byte ranges totalling 28,183,064 bytes**. It includes complete routers, matched rows and scales for experts 191/192 or 127/128 on opposite sides of a two-way shard boundary, and applicable shared and normalisation data. Each request is at most 1 MiB. The existing pack remains separate. No campaign downloads the expanded pack.

Only with an approved transfer allowance, use `python -m cdna2.expert_plan fetch staging/expanded --cap-bytes 28183064`. Reserve the entire allowance before launch. Save the printed receipt hash independently, then run `python -m cdna2.expert_plan verify staging/expanded --receipt-sha256 HASH`. The receipt detects changes after acquisition. It does not independently authenticate the initial download. A failed attempt leaves a reservation in the new directory. Account for that reservation before authorising another attempt. The acquisition path has been exercised with mocked byte ranges only.

### Offload feasibility

The following model assumes 64 GiB HBM per device with 8 GiB reserved on each, perfectly balanced shards, fixed weights resident, no expert cache hits, and 24 GB/s aggregate host-to-device throughput. It estimates one decode token at batch size one. File sizes are a proxy for packed memory. Offloaded bytes are a lower bound on host storage, before CPU buffers, additional runtime copies or allocator overhead.

| Release | Packed GiB | Minimum offloaded GiB, 1 GPU | Minimum offloaded GiB, 2 GPUs | Expert GB per token | Transfer alone, ms |
|---|---:|---:|---:|---:|---:|
| Small mixed | 366.5 | 310.5 | 254.5 | 7.84 | 326.5 |
| Small-MXFP8 | 580.0 | 524.0 | 468.0 | 12.61 | 525.5 |
| Ergo MXFP4 | 583.1 | 527.1 | 471.1 | 17.98 | 749.4 |
| Ergo-mxfp8 | 1,087.1 | 1,031.1 | 975.1 | 34.90 | 1,454.0 |

Replace the assumptions with measured host bandwidth and cache reuse before considering an offload experiment. The capacity fraction estimates storage room only. It does not predict cache hits. None of the four releases fits fully in one or two MI210s. Keep the first session component-only for these models.

## Stage the Linux runtime before a paid run

Use the [runtime lock](cdna2/data/runtime.lock.json). The stock ROCm 10.1 image is `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`. Budget about 9.47 GB compressed plus extraction and cache space. The required Mini files total **19,555,785,477 bytes**, including one 19,526,019,168-byte safetensors file. Exclude MTP. Allow roughly 70–100 GB free for image expansion, model, caches, working files and results, then measure on the actual host. Add space for trace output in full mode. The optional legacy build needs roughly another 100 GB. Avoid double-counting pre-staged data as rental transfer. Measure transfer rate and storage before committing to time.

### Local build and upgrade checks

From a clean copy with Git and uv or pip, use these commands with cached source diffs and build dependencies. Omit `--offline` only when fetching the pinned diffs and build tools is permitted. Supply an extracted v0.35.0 tree containing `vllm/`. Use the upstream archive or an LF checkout.

~~~sh
python -m cdna2.stage --offline --output staging/rebuild-one
python -m cdna2.stage --offline --output staging/rebuild-two
python -m cdna2.compat staging/vllm-0.35.0 --site staging/rebuild-one/site --registry --metadata
~~~

Compare `wheel_sha256` and `site_hash` in both build manifests. Keep the wheel, site and manifest from the same build together. The compatibility check verifies their integrity. Omit the network switches for offline checks. Only `--drift` allows an unpinned source tree for a non-certifying API review.

| Local build | Wheel SHA-256 |
|---|---|
| Ubuntu WSL, setuptools 78.1.1, `staging/inkling-0019-linux/` | `cfa3e3037ef349343648626acabab271dc80ae0979d94adbeb5acfd7406cb9d9` |
| Windows, setuptools 84.2.1, `staging/inkling-0019-windows/` | `cde2c50f240155b9ed2beefa1283ad5b6bbf69b16ad916fe0305102f34df630d` |

Copy the complete Linux build directory for the rental. Set `plugin_directory` to its absolute `site` path on that host. The manifest binds the site and wheel to the current runtime lock.

For the prepared 0019 handoff, run the following from the extracted project on the rental, with the stock image and Mini snapshot already staged. Both commands must exit successfully before starting Mini. Supply the allocated ROCr index and the actual snapshot path.

~~~sh
ROCR_VISIBLE_DEVICES=0 bash scripts/smoke-stock.sh staging/inkling-0019-linux/site --gfx90a
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

The plugin reconstructs the base AMD files (0002), gfx90a code (0003), Mini loop (0004), target capture-ID validation (0010), FP32 division rounding (0016), batch-independent attention (0018) and dynamic convolution taps (0019). The separate `.16` pin preserves the original comparison image. [Runtime lock](cdna2/data/runtime.lock.json)

The subsequent upstream commit `0ebc52d` adds patch 0020 for an unquantized BF16 output head. The official Mini config at the locked revision inherits the FP32 head from stock vLLM 0.35.0. Patch 0020 leaves that code path unchanged. The architecture tier checks the instantiated Mini head dtype and compares the stock FP32 projection at the upstream batch sizes. Its bitwise result and cost on gfx90a remain open. [Upstream 0020](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/commit/0ebc52dba5f829e8f029db4073dfef3c239f9355) · [Stock Inkling config](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/inkling2/configs.py#L220)

**Speculative decoding.** Upstream reports that DFlash2 served on `.11`. Before the embedding fix its acceptance was 0%. With the fix a single seven-token draft matched the greedy continuation. Sustained acceptance and matched decode speed on gfx90a are still unreported. The pinned stock 0.35.0 DFlash loader shares the target embedding table without the learned embedding norm used by that fix. Keep speculation off for the first rental. A later DFlash2 comparison needs the verified draft path, accepted and proposed token counts, verification steps, greedy parity, and matched spec-on/off decode and prefill timings. [Upstream serving status](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/docs/plan/TASKS.md) · [Probe and qualification gates](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/vllm_0.34.0_inkling/tests/qualification/2026-12-03-r20-dflash2-probe.md)

### Linux staging gate

Use a compatible Docker host with an existing approved image or a separately authorised pull. The following first command **pulls the image** and builds a new wheel. Skip it if the image and matching plugin are already staged. The second command never pulls, starts an engine or contacts a model registry. It imports stock vLLM and parses eager, cached and graph profiles. On a gfx90a host add `--gfx90a` after the site path for real registration and class resolution.

~~~sh
bash scripts/stage-stock.sh --output staging/linux-plugin
bash scripts/smoke-stock.sh staging/linux-plugin/site
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

Stage the directory for revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` externally. Keep the checkout and plugin code identical. A plain checkout install lacks the generated backend. Copy the selected build directory and controller to the authorised host. Use an existing SSH key or agent, Docker authentication where required and the configured credential store for any HF_TOKEN. Never put secrets in a config, command, diff or log. If the host cannot provide Docker with ROCm devices, this supervisor cannot run there. Use a different authorised staging host.

### Optional patched control

Only after an explicit comparison request, follow the frozen staging and build scripts with a separate disk and transfer budget. Set the inspected immutable `inkling_image_id`, the pinned checkout `inkling_source` and `scope=full`. Preserve original T2/T3 and disposable R/G/K outputs separately. No claim is made for the legacy image here.

## Launch on the authorised rental

1. Verify the authorised machine, independent UTC cutoff, provider billing and auto-stop, SSH access, Docker image, `/dev/kfd`, `/dev/dri`, host RAM, disk, 8 GiB container shared memory setting and existing persistent export mount. Run `hostname`, `date -u`, `rocminfo`, `amd-smi topology --json`, `df -h` and the no-pull smoke above with `--gfx90a`. Require one selected MI210. Stop on an identity or staging mismatch.
2. Copy [the template](configs/rental.example.json) to `rental.private.json`. Use `scope=first`, one authorised ROCr index, exact host, UTC `stop_utc`, verified boolean `provider_auto_stop`, absolute `mini_checkpoint`, `plugin_directory` pointing to the chosen **site**, and existing `export_directory`. Set positive approved `storage_cap_bytes` for local evidence and `transfer_cap_bytes` for samples and cumulative ZIP transfers. A sample directory requires at least 4,240,848 sample bytes, preferably 5 MiB. Leave the optional oracle, legacy, TP2 and trace fields off unless separately ready.
3. Allow at least the entire next trial timeout plus 30 seconds for cleanup before the working deadline. The reserve is the larger of 15 minutes, 10% of time at planning and the configured value. The ten normal first-screen jobs budget 2,460 seconds plus up to 300 seconds for cleanup, then at least 900 seconds for export. Allow additional time for planning, hashing and copies. Five optional prefix jobs add up to 600 seconds including cleanup. These are planning limits, not performance predictions. The deadline does not renew on resume.

~~~sh
python3 -m cdna2 plan --config rental.private.json --run-dir runs/mi210-first-session
python3 -m cdna2 start --run-dir runs/mi210-first-session
python3 -m cdna2 status --run-dir runs/mi210-first-session
~~~

4. Inspect `manifest.json`, `queue.jsonl`, `watchdog-ready.json`, `supervisor.json`, `heartbeat.json` and `events.jsonl`. The planner hashes the Mini snapshot. A missing or changed snapshot or plugin blocks dependent work. A failure of BF16/device smoke blocks device jobs. A failed plugin leaves stock components runnable. Require real registration, signed ±64 projections, exact rounded activation fixtures and correct formats on every rank. Worker records check the constructed projection tensors and model/cache configuration. Kernel execution and physical cache ownership still need live confirmation.
5. Inspect seven independent synthetic screens in order — Mini NVFP4 and MXFP8, Small MXFP8 and NVFP4, Small-MXFP8, Ergo MXFP4 and Ergo MXFP8. Preserve per-operation errors, source, latency and HBM. Require the eager Mini trial to complete two fresh starts, three 65-token matrices each, application checks, an untimed smoke, three warmups and five timed 1,024-in/128-out requests per start. A first difference at or above 0.10 nats stops timing. Inspect `engine-N/first-failure.json`, worker records, launch flags and server log. Reproduce with `python3 -m cdna2.isolation PATH/first-failure.json` against a fresh, identical loopback server. A partner failure enables separate eager slot and in-process probes subject to budget. Real prefix jobs follow. Never interpret a missing result as a pass.
6. After disconnect check status first. Reissue `start` only for a stopped supervisor under the same deadline. Use a new plan for changed inputs. A single reduced-memory OOM retry has a different ID and cannot pair. Quarantine unhealthy hardware. Do not reset devices or extend the rental. If time is insufficient, preserve the remaining queue and export early.

~~~sh
python3 -m cdna2 analyse --run-dir runs/mi210-first-session
python3 -m cdna2 verify-export /absolute/export/mi210-first-session/latest.zip
~~~

7. Check `finished.json`, its archive digest, the mounted copy and the sidecar. On transfer failure expect `export-failed.json` and no finished marker. Restore the mount and resume within budget. After expiry use an authorised offline copy via `python3 -m cdna2 export --run-dir runs/mi210-first-session --output /approved/path/rescue.zip`. Confirm provider shutdown and billing independently. Stopping a process does not end billing.

### Independent Mini scores

Use [the independent reference template](configs/oracle.example.json) with a verified publisher-compatible implementation outside the candidate. The supplied fixed token sequences contain **no scores**. Review its source hash, tokenizer, loop count and activation quantisation before setting `independent=true`. The validator checks declared provenance and consistency. It cannot establish independence from a string or a hash alone. A plain BF16 reconstruction is insufficient.

Write one JSONL row per target position in case order. For an independent greedy check, include `greedy_token_ids` in each case of the origin file. Use the same prompt, temperature zero and EOS convention. The candidate fails on the first mismatching continuation token or length. Each logit row carries `id`, one-based `position`, the exact preceding token IDs in `prefix` and 200,058 finite unpadded `logits` in vocabulary order. Build and validate offline.

~~~sh
python3 -m cdna2.oracle oracle.private.json --logits raw.private.jsonl --output runs/reference.json
python3 -m cdna2.oracle runs/reference.json
~~~

Set `reference_scores` to the absolute reviewed file and `reference_sha256` to the printed SHA-256. Keep the reference inputs private. Neither synthetic scores nor the candidate's own outputs qualify.

## Promotion conditions

Use a new `scope=full` plan after eager success. It adds graph and cache-on experiments, mixed and boundary lengths, optional tracing, the wider kernel sweep and optional TP2 after a two-rank RCCL check. [TESTING.md](TESTING.md) defines the scoring and pairing criteria. Five grouped expert trials in full scope each budget 300 seconds plus cleanup. These add at most 27 minutes 30 seconds to the normal work queue. The present runs remain provisional until actual scheduling, independent accuracy, replay by shape, measured memory and interleaved held-out confirmation are verified. The profile trial records separate warm prefill and decode captures, verifies the scheduled token counts and ranks exact kernel symbols by summed GPU duration. It reports throughput from separate untraced requests. Older rocprof CSV captures retain their process-lifetime attribution.
