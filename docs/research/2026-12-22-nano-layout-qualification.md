# M2.25 · Paired Nano layout qualification · 22 December 2026

**Paired qualification passed on one MI250 die · 23 December 2026.** The [fixed-layout screen](2026-12-21-nano-petit-layout.md) found 2.42× at 512 rows and 0.84× at one row. [Adaptive job 11871](2026-12-22-nano-adaptive.md) enabled tiles in both arms. This run isolates the layout effect with identical graph and prefill flags. It changes no serving defaults.

## Frozen inputs

Use the published M2.25 draft commit as the driver. Record its full SHA independently as `DRIVER_COMMIT` before staging. Review both PR heads against this table. Stop and prepare new kits if device code, integration or settings change.

| Kit | Source commit | Wheel SHA256 | Manifest SHA256 |
| --- | --- | --- | --- |
| layout · [M2.22](https://github.com/n1024829/vllm-mi250/pull/4) | `83e5db97d0331c3ec211d9659305c30dbe423d77` | `df849e545c992b34fc74b17ee1fa5422b98443cc7fe82aba332bc1c0872e73d4` | `0cbc23a9606c76edc8a62c01f7df26b16bcf1b8ecd9c51b6cf96fee1de90b04f` |
| single · [M2.24](https://github.com/n1024829/vllm-mi250/pull/6) | `a9fbd8203a8fe212420f03f57cf8de3de2c9bbc1` | `3b34e8e36561a06de2ef2a9d11fab9807012cd0c89fef6684bb46816ad3cb625` | `e842e0394e36b202c02abf715eece009feaa9cb546f310f64276d61c0b04a999` |

Both wheels are named `vllm_cdna2-0.2.0-py3-none-any.whl`. Keep the separate directories. The driver installs each offline into its own import path and verifies installed sources. The common block probe must match both commits byte for byte.

- **Post-merge integration mapping · 23 December 2026.** M2.22 merged as main `97461da` and M2.24 as `93c9ea1`. The `src` diff from each tested commit (`83e5db9` and `a9fbd82`) to the corresponding merged commit is empty. The later branch commits changed documentation only, and merged #5 added its scripts/tests under `scripts/` and `tests/`; the PR11 driver scripts and qualification tests are unchanged by the rebase onto merged main. The tested wheel, manifest and bundle hashes above therefore remain the qualification evidence.

- The prepared archive `nano-layout-b7e27e62.tar.gz` has SHA256 `3c1b71084dbf05069e803a7b4fb495eb44147ac51d20b116f32739e9e933fefe`. The separate `bundle.json` digest below binds the probe and both kits. Keep the archive, checkpoint, caches and raw results outside Git.
- Use the [locked image](../../src/vllm_cdna2/data/runtime.lock.json) `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`. Set `SIF` to the prepared Apptainer image and `SIF_SHA256` to its trusted file digest from deployment. The registry digest identifies the base image and cannot verify SIF bytes.
- Stage the seven [Nano files](../../tests/fixtures/nano-4k/nano-plan.json) for `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `734979ee6f2e51b194a223139ce58b00f7a6dde2` using authorised access. Generate or check the eighth file, `config.json`, before mounting the directory read-only. Keep publisher precision and the original tokenizer.

## Stage and preflight on CPU

Use a clean checkout of the driver at its recorded commit. Export absolute paths for `MODEL`, `SIF` and a private writable `SCRATCH` directory. Export `DRIVER_COMMIT` and `SIF_SHA256`. Run the fixture helper with the driver package installed. In a new staging directory outside the checkout, verify and unpack the archive. Set `ARCHIVE` and `STAGE` to the corresponding absolute paths.

~~~bash
set -euo pipefail
python scripts/nano_inputs.py --model "$MODEL"
echo "3c1b71084dbf05069e803a7b4fb495eb44147ac51d20b116f32739e9e933fefe  $ARCHIVE" | sha256sum -c -
test ! -e "$STAGE/bundle"
tar -xzf "$ARCHIVE" -C "$STAGE"
export BUNDLE="$STAGE/bundle"
export BUNDLE_SHA256=b7e27e62796e0cd8de0a304adac7b3e8e349c51f14453650cd5708fd8d0950f9
bash scripts/nano-layout-slurm.sh check
~~~

To rebuild, fetch both pinned Git objects, seed the offline uv build cache and use `python scripts/prepare_nano_layout.py "$MODEL" "$BUNDLE"` with a new output directory. Check the printed digest, both manifests, wheel identities and all four archived token digest groups independently. Record any replacement hashes in the draft and repeat preflight. The [CPU check](../../scripts/nano_layout.py) hides devices and verifies the full checkpoint twice, tokenizer mounts, reference, completion and chat rendering. Require successful exit for both kits.

## One bounded GPU job

Project GPU jobs on the AMD Slurm cluster need no per-run approval. Use one Slurm compute step on **one MI250 gfx90a die, 104 CUs**, TP1, target only, 4,096 context, 512-token chunks. Leave MTP off. Budget **110–165 GPU minutes** based on 36m15s for job 11871 and the extra model loads. Reserve 210 minutes including staging margin. Stop at four hours at the latest. Use local scratch with room for both temporary installs, compilation caches and evidence. Verify the site SIF, binds, available memory and scheduler visibility before proceeding.

From the same clean checkout, pass the exported variables above into the allocated step. Set `RUN_ID` to a unique approved name. Slurm supplies `SLURM_JOB_ID` and `SLURM_JOB_END_TIME`. If the latter is absent, export `STOP_EPOCH` with the allocation end in Unix seconds. Invoke once inside that step.

~~~bash
bash scripts/nano-layout-slurm.sh run
~~~

The [wrapper](../../scripts/nano-layout-slurm.sh) never submits jobs. It preserves assigned visibility. The worker checks the pinned stack and exactly one visible die. The controller reserves five minutes for cleanup, bounds each process and stops on the first failed gate. Preserve partial output on a timeout or mismatch. Restart with a fresh approved run ID after diagnosis.

## Measurements and acceptance

1. Verify each wheel and checkpoint. On each build compare full expert blocks for 1, 17, 504 and 512 rows with two weight seeds and changed routes. Require finite, byte-identical intermediates and outputs, projection counts and restored controls. Then measure five interleaved trials per seed in each order and recheck parity.
2. Use one untiled eager `single` engine for the shared 4K boundary reference. For every comparison enable both `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K`. Run fresh engines in order **single-row → single-fixed → single-adaptive → layout-row → layout-fixed**, test HTTP on all five, then reverse the engine order. Compare within each wheel. Only `single` supports adaptive execution.
3. Row-major clears both tile flags and the single-row override. Fixed sets `VLLM_CDNA2_NANO_PETIT_W1=32` and `VLLM_CDNA2_NANO_PETIT_W2=32`. Adaptive adds `VLLM_CDNA2_NANO_SINGLE=32/8` while retaining 32/32 storage. Reverse order reloads weights and graphs after removing the override and again after removing tiles. Require restored dispatch and answers.
4. Before timing each engine, check the original 40 decisions and two clean 320-decision passes, exact IDs and stops, at most 0.10 nat score error, repeatable digests across layouts, suffix prefill, slot isolation, cancellation, recovery and chat. Require 4,088 + 8 parity against eager and archived boundary IDs, mixed-length overlap on reverse launches and HTTP completion, chat and over-limit checks.
5. The [worker](../../scripts/nano_layout_worker.py) temporarily bypasses replay on a separate untimed boundary request. Compare ordered route digests and actual projection grids across 28 expert layers for seven 512-row chunks, one 504-row chunk and seven decode rows. Remove the observer before timing. Require 320 prefill calls per measured request, six then seven graph replays, one then zero captures, and matching tile counts including body warmup and capture. First use refers to the 4K graph body. The audit may warm compiled kernels.

Review `$SCRATCH/$RUN_ID/status.json` and each arm's `hardware.json`, `blocks.json`, `dispatch.json`, `result.json` and `summary.json` as applicable. Require all 20 stages. Report both orders, medians and min–max for block time, first and warm TTFT, prompt and decode rates, elapsed time and peak allocated memory. Include short trials, capture cost, job ID, hardware, exact revisions, flags, hashes, failures and rollback in dated results linked from both PRs.

The qualification passed all 20 stages on the pinned SIF, giving lower prefill latency with fixed tiles and faster single-row decode with adaptive execution in both orders without losing the prefill gain. Leave defaults unchanged. Device dispatch, graph capture counts, site compatibility and memory headroom are recorded in the results below. Review and merge M2.22 first, then retarget M2.24 to main and repeat affected integration checks. Refresh the M2.23 source hashes only if the kernels change in a later revision.

## Device qualification results · 23 December 2026

Slurm job `11900` ran on one gfx90a GCD of `electra018` (AMD Instinct MI250X / MI250, 104 CUs, 68,702,699,520 bytes) in 1h43m46s and exited 0. The pinned runtime reported PyTorch `2.13.0+rocm10.1.0`, HIP `7.16.26385`, Triton `3.8.0` (`3.8.0+git669b31ac.rocm10.1.0`). The SIF was the previously verified `6ea02b47…` (`6ea02b473f6fb8ac904f5847b3c00f364675a6e0571f12eee3c1050daf4aeb2e`), driver `89444f60809f2d40615cdefad97ebb2a72904ce7`, bundle `b7e27e62796e0cd8de0a304adac7b3e8e349c51f14453650cd5708fd8d0950f9`, with the frozen commits, wheels and manifests in the table above. Raw evidence, including every stage result, dispatch receipt and `blocks.json`, remains outside Git under `runs/pr11/scratch/layout-11900/`.

All 20 stages completed with `status: complete`, `rollback: passed` and `http: passed`. Every combined arm passed the original two clean 320-decision passes with shared digest `064e92b8145ba66c8a0cd7803919182e30bb2a119a5dc2263dcb94ec3532d62e`, maximum score error 0.000284106 nats, shared ordered-route digest `8b2e2481e61a2901e61b1d7a413262bf14c712bf84fe7eb39e43fcaab0f57bb1`, exact 4,088 + 8 dispatch grids, HTTP completion, slot isolation, mixed-length overlap, chat and over-limit rejection at 4,097 tokens. Both wheels verified the pinned checkpoint and completed all 16 block parity/rollback checks. Combined arms peaked at 58,238,894,592 bytes; the shared eager boundary reference peaked at 58,154,992,128 bytes.

### Full-block parity and timing

Each cell is median (minimum–maximum) in milliseconds, combined across the two weight seeds for that launch order (all per-seed samples remain in `blocks.json`). Entries were measured with five trials per order after parity and rollback verification; every block parity and control-rollback comparison passed.

**M2.22 layout wheel (`83e5db9`)** — block-probe peak 7,231,807,488 bytes.

| Rows | Layout | Order forward ms | Order reverse ms |
|---:|---|---:|---:|
| 1 | row | 0.2593 (0.2515–0.2969) | 0.2531 (0.2503–0.2667) |
| 1 | fixed | 0.3082 (0.2867–0.3147) | 0.2934 (0.2775–0.3136) |
| 17 | row | 2.3242 (2.2856–2.3582) | 2.3169 (2.2955–2.3465) |
| 17 | fixed | 1.2020 (1.1980–1.2074) | 1.1984 (1.1961–1.2035) |
| 504 | row | 77.9105 (77.8267–78.0588) | 77.9529 (77.8342–78.0096) |
| 504 | fixed | 31.0521 (31.0019–31.0975) | 31.0485 (30.9936–31.1007) |
| 512 | row | 79.0426 (78.9173–79.2157) | 79.0677 (78.9566–79.1975) |
| 512 | fixed | 31.5430 (31.4659–31.5922) | 31.5298 (31.4833–31.5826) |

**M2.24 single wheel (`a9fbd82`)** — block-probe peak 7,408,238,592 bytes.

| Rows | Layout | Order forward ms | Order reverse ms |
|---:|---|---:|---:|
| 1 | row | 0.2552 (0.2497–0.2897) | 0.2534 (0.2495–0.2623) |
| 1 | fixed | 0.2858 (0.2782–0.3087) | 0.2893 (0.2760–0.3051) |
| 1 | adaptive | 0.2673 (0.2617–0.2825) | 0.2642 (0.2617–0.2767) |
| 17 | row | 2.3414 (2.3150–2.3583) | 2.3304 (2.3075–2.3592) |
| 17 | fixed | 1.1961 (1.1938–1.2046) | 1.1953 (1.1933–1.2019) |
| 17 | adaptive | 1.1969 (1.1949–1.2042) | 1.1974 (1.1945–1.2058) |
| 504 | row | 77.8793 (77.7697–78.0371) | 77.9077 (77.7344–78.0188) |
| 504 | fixed | 31.0718 (31.0126–31.1457) | 31.0871 (31.0142–31.1570) |
| 504 | adaptive | 31.0710 (31.0409–31.1028) | 31.0602 (31.0293–31.1234) |
| 512 | row | 79.0082 (78.9101–79.0418) | 79.0007 (78.9320–79.0552) |
| 512 | fixed | 31.5413 (31.5120–31.5654) | 31.5615 (31.5241–31.6117) |
| 512 | adaptive | 31.5351 (31.4947–31.5799) | 31.5052 (31.4804–31.5471) |

### Full-model boundary timing

Medians and min–max over the two independent engine launches (`combined-1` forward and `combined-2` reverse) in seconds or tokens/s. Every arm used both graph and prefill flags; fixed arms add W1=32, W2=32 and adaptive adds `VLLM_CDNA2_NANO_SINGLE=32/8`.

| Arm | Phase | TTFT s | Prompt tok/s | Elapsed s | Decode tok/s |
|---|---|---:|---:|---:|---:|
| layout-row | first | 47.734 (47.694–47.775) | 85.64 (85.57–85.71) | 48.521 (48.477–48.564) | 8.898 (8.863–8.934) |
| layout-row | warm | 47.532 (47.499–47.565) | 86.01 (85.95–86.06) | 48.162 (48.130–48.195) | 11.109 (11.107–11.111) |
| layout-fixed | first | 38.963 (38.903–39.022) | 104.92 (104.76–105.08) | 39.758 (39.698–39.819) | 8.799 (8.788–8.810) |
| layout-fixed | warm | 38.773 (38.700–38.845) | 105.44 (105.24–105.63) | 39.411 (39.338–39.483) | 10.971 (10.971–10.972) |
| single-row | first | 47.715 (47.680–47.749) | 85.68 (85.61–85.74) | 48.494 (48.463–48.526) | 8.977 (8.947–9.007) |
| single-row | warm | 47.546 (47.540–47.553) | 85.98 (85.97–85.99) | 48.173 (48.169–48.178) | 11.159 (11.128–11.190) |
| single-fixed | first | 38.959 (38.944–38.973) | 104.93 (104.89–104.97) | 39.748 (39.734–39.762) | 8.871 (8.866–8.877) |
| single-fixed | warm | 38.757 (38.721–38.793) | 105.48 (105.38–105.58) | 39.395 (39.360–39.430) | 10.969 (10.948–10.990) |
| single-adaptive | first | 38.940 (38.863–39.017) | 104.98 (104.77–105.19) | 39.727 (39.651–39.804) | 8.890 (8.876–8.904) |
| single-adaptive | warm | 38.742 (38.656–38.829) | 105.52 (105.28–105.75) | 39.370 (39.286–39.454) | 11.149 (11.109–11.189) |

Peak allocated device memory was 58,238,894,592 bytes for every combined arm (58,154,992,128 bytes for the shared eager reference); the full-block probe peak was 7,408,238,592 bytes on the single wheel and 7,231,807,488 bytes on the layout wheel.

### Short trials

Code and English short trials (suffix prompts included) across both launch orders and the two clean passes, range of medians:

| Arm | TTFT s | Elapsed s | Decode tok/s |
|---|---:|---:|---:|
| layout-row | 0.758–0.957 | 1.287–5.732 | 13.191–13.238 |
| layout-fixed | 0.640–0.964 | 1.178–5.811 | 12.990–13.033 |
| single-row | 0.754–0.911 | 1.284–5.680 | 13.210–13.356 |
| single-fixed | 0.640–0.878 | 1.176–5.737 | 12.963–13.060 |
| single-adaptive | 0.641–0.961 | 1.166–5.726 | 13.202–13.345 |

Engine loads took 58.4–106.5 s. Across the four graph captures per arm, capture cost was 0.196–0.208 s, 0.069–0.071 s, 0.231–0.240 s and 0.195–0.204 s. The graph and prefill flags were both `1` on every combined engine; row arms cleared both tile flags and the single-row override, fixed arms set `VLLM_CDNA2_NANO_PETIT_W1=32` and `W2=32`, and adaptive also set `VLLM_CDNA2_NANO_SINGLE=32/8`. The reverse pass reloaded fresh engines after removing the single-row option and again after clearing tiles; restored dispatch and answers confirmed rollback.

The layout comparison isolates the fixed tiles: on the M2.22 wheel, fixed 32/32 reduced warm TTFT from 47.532 s to 38.773 s, raised prompt rate from 86.01 to 105.44 tok/s and shortened elapsed time from 48.162 s to 39.411 s in both orders, while warm decode moved from 11.109 to 10.971 tok/s and one-row block time rose from about 0.255 ms to 0.305 ms. On the M2.24 wheel, adaptive single-row execution retained the prefill and elapsed gain (warm TTFT 38.742 s, elapsed 39.370 s) and recovered single-row execution: one-row block median 0.265 ms versus 0.290 ms fixed and 0.254 ms row-major, warm decode 11.149 tok/s versus 10.969 fixed and 11.159 row-major, and short decode 13.20–13.30 tok/s. All differences held in both launch orders; no layout had a route, decision or rollback failure.

The adaptive comparison passed full 4K qualification including generation, prefill, both orders and on-device rollback. It does not promote any default: both M2.22 flags and `VLLM_CDNA2_NANO_SINGLE` remain opt-in, and the unset-flag reload check is part of this run.
