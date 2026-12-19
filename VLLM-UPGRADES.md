# Changing vLLM versions

The [runtime lock](cdna2/data/runtime.lock.json) selects one vLLM release, source commit, Python tree hash, ROCm version and stock image digest per checkout. The plugin wheel carries that lock. Keep each build in its own directory so the controller, wheel and image agree. The Mini and Nano plugins share the runtime check.

## Check a release or development commit

Run **CDNA 2 compatibility** in [GitHub Actions](.github/workflows/compatibility.yml). Enter a tag such as `v0.35.0` or a full commit SHA in **candidate**. A blank input uses the latest release. The workflow checks the locked version first, then compares a different candidate. It leaves the lock alone.

To run locally, start at the project root with the [controller installed](README.md#install-the-controller). Use fresh paths for a new build. The example checks [the Mistral 5 rename](https://github.com/vllm-project/vllm/pull/75716). Skip the Git commands if the source tree is already staged.

```sh
python -m cdna2.stage --profile mini-parity --output staging/upgrade-baseline
src=staging/vllm-f29d4b85
git init "$src"
git -C "$src" config core.autocrlf false
git -C "$src" sparse-checkout set vllm
git -C "$src" fetch --depth 1 https://github.com/vllm-project/vllm.git \
  f29d4b85cbd206a23d36fe7f145f739351011f82
git -C "$src" checkout --detach FETCH_HEAD
python -m cdna2.compat "$src" --drift \
  --site staging/upgrade-baseline/site --nano nano/cdna2_nano
```

The candidate directory must contain `vllm/__init__.py`. The check reads upstream source without importing it. It inspects the staged plugin, API markers, CLI options, DSpark registration and the separate Nano package, including sparse and recurrent cache fields. The printed hash identifies the Python tree. A pass cannot establish binary compatibility, correct kernel selection or model accuracy.

On 19 December 2026, the locked 0.35.0 source and [commit f29d4b85](https://github.com/vllm-project/vllm/commit/f29d4b85cbd206a23d36fe7f145f739351011f82) both passed the 86 Mini build imports, 22 Nano imports and 17 cache field checks. That commit's [Inkling AMD selector](https://github.com/vllm-project/vllm/blob/f29d4b85cbd206a23d36fe7f145f739351011f82/vllm/models/inkling2/amd/__init__.py) excludes CDNA2. Its [Mistral 5 entry point](https://github.com/vllm-project/vllm/blob/f29d4b85cbd206a23d36fe7f145f739351011f82/vllm/models/mistral/mistral5/__init__.py) selects NVIDIA implementations. Keep both local plugins for gfx90a tests.

## Prepare a release lock

This example reproduces the current release. For another version, change the two variables to match the published release and its ROCm image. Run in a separate project checkout when testing an upgrade. Use a fresh source directory and the baseline plugin built above.

```sh
version=0.35.0
rocm=10.1
src="staging/release-$version"
git clone --depth 1 --branch "v$version" --filter=blob:none --sparse \
  --config core.autocrlf=false https://github.com/vllm-project/vllm.git "$src"
git -C "$src" sparse-checkout set vllm
python -m cdna2.upgrade "$src" --version "$version" --rocm "$rocm" \
  --site staging/upgrade-baseline/site --output "runs/upgrade-$version/runtime.lock.json"
```

The [upgrade command](cdna2/upgrade.py) checks HEAD against the local tag, compares every Python file with Git, runs the static checks and queries Docker Hub for the official `vX.Y.Z-rocm` digest. It refuses to overwrite an existing file. The ROCm version is supplied by the caller. Confirm it against the image. Legacy runtime fields stay unchanged.

## Try the release and roll back

1. Review the proposed JSON. In the **trial checkout only**, copy it to `cdna2/data/runtime.lock.json`. Offline probes default to `staging/vllm-X.Y.Z`. Use that directory name or pass an explicit source path. Keep the original checkout and its build available.
2. Rebuild the plugin and Nano probe from the trial checkout. Run the [CPU tests](TESTING.md) and check the trial site against the new pin without `--drift`. On the Linux staging host, use the [stock staging script](scripts/stage-stock.sh) with a fresh output directory. Check the exact vLLM wheel, ROCm and Triton versions. Review build-specific checks if packaging changes.
3. On an authorised device run, verify worker dispatch and isolation, Mini greedy and DSpark results, and [Nano target parity](prompts/mi210-recheck.md) separately. Retain the original token and score bounds. A model registration or a previous release's timings cannot qualify a new build.
4. Promote the reviewed lock together with any required adapter changes and record tested models and hardware. To roll back, use the previous checkout, its matching site and its pinned image. Historical benchmark fixtures retain their original version checks.

Keep version-specific integration in the plugin bindings and compatibility checks. Keep arithmetic and weight layouts independent of release numbers. Retire a local implementation only once upstream passes the same device checks on gfx90a.
