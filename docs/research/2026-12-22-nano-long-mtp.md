# M2.2 · Longer Nano depth-one rollback checks · 22 December 2026

The [earlier CPU replay](2026-12-20-nano-mtp-replay.md) measured five independent 64-decision continuations. The forced histories below stress storage and recovery. Their acceptance patterns are synthetic and give no speed or acceptance estimate.

## Desktop controls

- **Target.** [Replay](../../tests/draft_cpu/test_nano_mtp_replay.py) matched 318 committed rows and 108 recoveries against a separate serial request. Synthetic projections feed the 44 native CPU blocks. The two requests stay live through five trace chunks of 62, 64, 64, 64 and 64 rows. A singleton closes each chunk. Discarded convolution, FP32 memory and sparse cache entries are poisoned. Corrections overwrite logical rows 64/65, 128/129, 192/193 and 256/257 on remapped pages (zero based). Compare all committed residuals, routes, convolution, memory, sparse KV, index keys and scales. The short test also interleaves another request and reuses cancelled slots.
- **Draft.** [Native paged CPU draft](../../src/vllm_cdna2/models/mistral5_nano/mtp_history.py) matched contiguous replay at all 320 positions, including 19 verified overwrites of wrong-token entries. Check hidden outputs, route IDs and the whole committed BF16 KV prefix. Inputs concatenate the five locked continuations with seeded synthetic hidden rows. The draft weights are real. No full target weights or scheduler run here.
- **Snapshot selection.** [Standalone C++ and HIP](../../scripts/nano-rollback.cpp) uses one-hot keys, synthetic four-tap inputs and three delta updates per step over 24 × 64 × 128 FP32 coordinates. A serial CPU loop consumes each clean input once. The paired implementation selects one of two snapshots and a three-row convolution suffix, poisons discarded data and fingerprints each coordinate over all 4,096 committed rows. There are 1,417 forced hits, 1,261 resumed misses and a singleton. The negative control reads the discarded slot at zero-based row 2,048. This isolates indexing and arithmetic. It does not execute the production kernel or measure throughput.

Use the pinned CPU runtime with the wheel installed, pytest, AVX2 and two Torch threads. Run from the checkout with GPU devices hidden. The optional draft comparison needs the same verified offline Nano draft directory and parent Tekken file as the earlier replay. The device qualification below is independent of that directory.

~~~sh
export VLLM_TARGET_DEVICE=cpu VLLM_CDNA2_ENABLE=0 ATEN_CPU_CAPABILITY=avx2
python tests/draft_cpu/test_nano_mtp_replay.py
python -m vllm_cdna2.models.mistral5_nano.mtp_history "$DRAFT_ROOT" tests/fixtures/nano-4k
g++ -std=c++17 -O3 -ffp-contract=off scripts/nano-rollback.cpp -o "$OUT/cpu"
"$OUT/cpu"
# In a separate approved ROCm environment use gfx1201 for RX 9070 or gfx90a for MI250
hipcc -std=c++17 -O3 -ffp-contract=off --offload-arch="$ARCH" scripts/nano-rollback.cpp -o "$OUT/hip"
"$OUT/hip"
~~~

## Results on the published code

Tested [f389a9f](https://github.com/n1024829/vllm-mi250/commit/f389a9f8dd3f0fa661f28775aabd4ce069d4cd4d) with a Ryzen 7 5800X3D and Radeon RX 9070 (gfx1201, WSL, HIP 7.14.60850). The GPU executable was compiled and run from a clean GitHub clone. The table counts mismatching coordinate fingerprints relative to the clean serial CPU history. The deliberate error is a required sensitivity check.

| Paired replay | Correct slot | Deliberately stale slot |
| --- | ---: | ---: |
| CPU | 0 / 196,608 | 196,608 / 196,608 |
| RX 9070 | 0 / 196,608 | 196,608 / 196,608 |

Ruff, format, wheel contents, bare imports and repository hygiene passed. Installed-wheel pytest passed 761 cpu, 464 draft_cpu and 269 runtime_cpu tests. The local wheel SHA256 was `7ea20f2793522ca0d690908960ca72712c579a2253a3b1b337617d41efe79190`. A second build from GitHub using the [pinned Docker recipe](../../deploy/docker/Dockerfile) produced `f5b9858fea7ebba4af118dc9f55202337d5ebbe27f570cb34132cc9239722b1e`. Use the digest of the specific wheel you install.

## Native MI250 handoff

**Pending.** Use a fresh checkout of this PR and a dedicated host with one assigned gfx90a die visible as device 0. The existing Docker launcher maps KFD and DRI and sets ROCR_VISIBLE_DEVICES=0. Do not use it where this would override a shared allocation. Allow 90 minutes including shutdown after staging. The extra state copies and hashes could exceed this budget. Retain incomplete results and stop on any mismatch.

Follow [Prepare Nano 4K offline](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) with SUPPORT set to this same checkout. Build and install its wheel in the pinned runtime, stage the seven locked files for revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` through authorised model access, generate the config and seal the kit. Record commit, image, wheel and manifest SHA256. All reference inputs, archived digests and launchers are in this branch. Use an existing external evidence directory, a fresh approved run ID and a Unix stop time within the allocation and launcher limit.

~~~sh
bash "$KIT/nano-4k.sh" check "$MODEL" "$KIT" "$MANIFEST_SHA256"
# After approval for the diagnostic
bash "$KIT/nano-4k.sh" approved-probe "$MODEL" "$KIT" "$MANIFEST_SHA256" "$EVIDENCE" "$RUN_ID" "$STOP_EPOCH" mtp-1
~~~

The probe launches a fresh eager TP1 target control then depth one. Preserve the independent eight-decision baseline. Trace all five 64-decision histories and compare live state against the sealed target traces. Require real acceptance and at least one rejection after eight committed decisions with a verified continuation. A clipped final pair cannot establish rejection. Inspect status.json, mtp-1/windows.json and both result.json files. Require diagnostic_passed, two repeatable clean passes per arm, exact IDs and finishes, scores within 0.10 nat, and a clean target-only 4K boundary, cancellation and memory checks. Keep raw traces outside Git.

For paired qualification use a separately approved fresh ID and deadline with `approved-run` in place of `approved-probe`, omitting the trailing arm. Require complete status and both launch orders, target then MTP and MTP then target. Report median and range by order after parity. A diagnostic alone leaves qualification open. For rollback disable speculation, restart with empty caches and repeat the eager target control. No serving default changes.
