# Mooncake ROCm runtime in the vLLM images

**28 December 2026 · Issue [#117](https://github.com/n1024829/vllm-mi250/issues/117) · Milestone 7**

## Result

The pinned `mooncake-transfer-engine-rocm` 0.3.14 ROCm wheel is installed reproducibly by both the Docker and Apptainer recipes through [mooncake.lock.json](../../src/vllm_cdna2/data/mooncake.lock.json). The Apptainer image built from the recipe, and both image paths pass the CPU-side Mooncake smoke check for Store, Transfer Engine, `mooncake_master` and HIP linkage. The Dockerfile was built as a Docker-format image with rootless Podman 6.2.1 / Buildah 1.46 (Docker Engine was not installed on this host; see the base-tag note below), and the same Mooncake smoke and project smoke passed in that image.

The pinned vLLM 0.35.0 / ROCm 10.1 runtime and base image did not change. This change is packaging and linkage only: no connector semantics, cache layouts, serving defaults or GPU qualification are included.

## Baseline and tested combination

- Baseline `origin/main` was `137faf0` when this branch was created (`e805950` was the requested baseline; `137faf0` added the Mooncake milestones in #115). `origin/main` advanced to `8035a2c` when #118 / PR #126 merged in progress; this branch was rebased onto `8035a2c`. No vLLM runtime files changed.
- Runtime lock: `vllm` 0.35.0 at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`, `rocm` 10.1, base image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`.
- Observed inside the pinned image: vLLM `0.35.0+rocm101`, PyTorch `2.13.0+rocm10.1.0`, Python `3.14.10`, Ubuntu 22.04.5 with glibc `2.35`, PyTorch HIP `7.16.26385` (`torch.version.hip`), and loaded `libamdhip64.so.7` `hipRuntimeGetVersion` integer `71626402` (`7.16.26402`).
- Locked Mooncake wheel: `mooncake_transfer_engine_rocm-0.3.14-cp314-cp314-manylinux_2_35_x86_64.whl`, 38,801,058 bytes, SHA-256 `090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc`, from the pinned URL in the lock. `Requires-Python` is `>=3.10`; the base image supplies the locked dependencies `aiohttp` 3.14.5, `requests` 2.34.2 and `msgpack` 1.2.3.
- The pinned base image already carries `mooncake-transfer-engine-rocm` 0.3.14 whose inspected Store, Transfer Engine and `mooncake_master` files match the locked PyPI wheel hashes. The recipes still download, verify and force-reinstall the locked wheel so the pin is explicit and reproducible in the project image rather than implicit in the base layer.

## Early feasibility gate — passed

1. PyPI publishes `mooncake-transfer-engine-rocm` 0.3.14 wheels for CPython 3.10–3.14 on `manylinux_2_35_x86_64`. The cp314 wheel matches the pinned image's Python 3.14.10 and glibc 2.35 ABI; no wheel was fabricated or rebuilt from source.
2. Wheel metadata identifies Mooncake Authors, Apache-2.0, source `https://github.com/kvcache-ai/Mooncake`. The wheel's auditwheel SBOM lists the bundled shared libraries.
3. ELF inspection (`readelf -d`, `ldd`) shows the Store and Transfer Engine extensions need `libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libibverbs.so.1`, `libnuma.so.1` and wheel-bundled auditwheel libraries. Every dependency resolves in the pinned image; `libamdhip64.so.7` and `libhsa-runtime64.so.1` resolve under the image's `_rocm_sdk_devel/lib` directory. `mooncake_master` resolves all its shared libraries too.
4. Python import and construction checks pass in the pinned image: `mooncake.engine.SUPPORT_HIP` is `True`, `SUPPORT_CUDA` is `False`, `TransferEngine()` and `MooncakeDistributedStore()` construct, and the `mooncake_master` console script and package binary exist. `mooncake_master --help` returns gflags status 1 with the expected `Flags from` output.
5. Extracted wheel-critical file hashes match between builds: `mooncake/engine.so` `26fd9781718cabb12aa26af24cd300e82ff867e52d03952cd71ec2807bd6a9ee`, `mooncake/_store.cpython-314-x86_64-linux-gnu.so` `1c65b64810077e6bb28378836d0c6c0590522c2dad97e79a67dd161482c928a0`, and `mooncake/mooncake_master` `00f47f40050f31c8c748bf52d4cfcf834a4c5c2c1796903ab9e8c5249d1bdb10`.

## Reproducible packaging

- [mooncake.lock.json](../../src/vllm_cdna2/data/mooncake.lock.json) records the package, version, filename, URL, SHA-256, tags, licence, source, tested runtime combination and tested dependency versions. Hygiene validates it against [runtime.lock.json](../../src/vllm_cdna2/data/runtime.lock.json).
- [install_mooncake.py](../../scripts/install_mooncake.py) validates the lock and interpreter tag, downloads only the locked HTTPS URL, checks SHA-256, force-reinstalls with `pip --no-deps --no-index --no-cache-dir`, and confirms the installed distribution version.
- [mooncake_smoke.py](../../scripts/mooncake_smoke.py) verifies the installed version, Store and Transfer Engine imports and construction, `mooncake_master --help`, resolved HIP/HSA libraries for both extensions, `libibverbs` resolution for all three components, and calls `hipRuntimeGetVersion` through the linked HIP library.
- The [Dockerfile](../../deploy/docker/Dockerfile) and [Apptainer recipe](../../deploy/apptainer/apptainer.def) install the same pinned project wheel first and then the same locked Mooncake wheel, copy the same lock and smoke helper to `/opt/cdna2/`, and run the same smoke check during the build. The Docker context helper now includes the new scripts, and the Docker ignore file allows only the tracked recipe inputs.
- The [hygiene check](../../.github/hygiene.py) enforces recipe parity, lock fields, tested runtime consistency, installer paths and smoke execution. [NOTICE](../../NOTICE) and [THIRD_PARTY.md](../../THIRD_PARTY.md) record the Apache-2.0 Mooncake wheel and its bundled third-party libraries.

## Build and smoke evidence

### Apptainer

Built the recipe on the login host under four logical CPUs at nice +15, with disk-backed temporary storage outside the checkout and compressed output in private evidence:

~~~sh
APPTAINER_TMPDIR=<private-dir> apptainer build --fakeroot --force \
  --build-arg VERSION=0.2.0 \
  --mksquashfs-args "-processors 4 -mem 1024M -comp zstd -Xcompression-level 3" \
  <private-evidence>/vllm-cdna2-0.2.0-mooncake.sif deploy/apptainer/apptainer.def
~~~

- Apptainer SIF SHA-256: `6e90a4d312a90d9017ca6a1d97b665a8e58617ffaecba6dce40eef1e43323fdc`
- The final build log records a fresh install of `mooncake-transfer-engine-rocm` 0.3.14 from the downloaded, SHA-256-verified locked wheel (the recipe force-reinstalls it over the base image copy).
- In-image smoke command: `apptainer exec --cleanenv <private-evidence>/vllm-cdna2-0.2.0-mooncake.sif python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json`
- Smoke output summary: package 0.3.14 and Python 3.14.10; `store` and `transfer_engine` both `ok`; `mooncake_master --help` returned expected gflags status 1; `hip_runtime_version` 71626402; `libamdhip64.so.7` and `libhsa-runtime64.so.1` resolved for both extensions to the image's `_rocm_sdk_devel/lib` directory; installed `engine.so`, Store extension and `mooncake_master` SHA-256 values match the wheel.
- Installed project metadata, lock and smoke helper modes and checks: installed metadata reports `mooncake-transfer-engine-rocm` 0.3.14, `vllm` 0.35.0+rocm101 and `vllm-cdna2` 0.2.0; project smoke reports the locked vLLM runtime and default tuned profile with no fusion; `/opt/cdna2/mooncake.lock.json` and both smoke helpers are mode 644 and the installed lock SHA-256 is `a817622e4d859abb70d60a1c71ae443ee72e97da08655c9eba630a61ed8acb59`; configs are mode 644; `/opt/cdna2/install_mooncake.py` and `/opt/build` are absent.

### Docker

Docker Engine was not installed on the login host, so the tracked Dockerfile was built as a Docker-format image with the static rootless Podman 6.2.1 / Buildah 1.46 toolchain. The pinned base image was imported from the local OCI cache of the upstream digest (resolved amd64 manifest `sha256:f31ea27127652b73551196363a2f25b6622f4415b63a9f004e23da0063c1ee5c`, config `sha256:2b4e0a1a59e9153f8ab03a6a90581c2076534777dbf5bfe8c1973b4dc7cbc083`, labels `0.35.0`/`rocm101`). The context contained only the tracked recipe inputs selected by the build helper. Because a local rootless image cannot be tagged by registry manifest-list digest, the private verification Dockerfile replaced only the two `FROM` lines with `localhost/vllm-base:0.35.0-rocm101`; every other Dockerfile line was unchanged. Rootless overlay storage used `fuse-overlayfs` with `overlay.ignore_chown_errors=true` under a single-UID mapping because the account has no `/etc/subuid` ranges.

~~~sh
podman build --no-cache --format docker --pull=never --network host \
  --build-arg VERSION=0.2.0 -t vllm-cdna2:0.2.0-mooncake \
  -f <private-verification-Dockerfile> <tracked-context-dir>
~~~

- Build succeeded and the build log records installing the project wheel `0.2.0`, downloading and SHA-256-verifying the locked Mooncake wheel, force-reinstalling `mooncake-transfer-engine-rocm` 0.3.14, and passing the build-time Mooncake smoke check.
- Docker-format image: `localhost/vllm-cdna2:0.2.0-mooncake`, image ID `5244df0c16106c7bc6eece4c8b475fa204530a2e28e006fff85a3ae7ab88e048`, digest `sha256:bc0bf2ea9697139f97519b0b5191e3adc6833fae16d04f71cb15416821d34ae3`, manifest type `application/vnd.docker.distribution.manifest.v2+json`, linux/amd64, 28,996,540,815 bytes. Saved Docker archive SHA-256: `126c79e00bb108dedec95ae41e02c20d10a59452b7fee59f47f58b519f8c603b`.
- In-image `podman run --rm --network none` Mooncake smoke passed with the same JSON fields as Apptainer (`store`/`transfer_engine` `ok`, `mooncake_master --help` rc 1, HIP runtime 71626402, resolved HIP/HSA links, matching installed file hashes). Project smoke passed; installed metadata reports 0.3.14, 0.35.0+rocm101 and 0.2.0; lock hash `a817622e4d859abb70d60a1c71ae443ee72e97da08655c9eba630a61ed8acb59`; helper files mode 644 and `/opt/cdna2/install_mooncake.py`, `/opt/build` absent.


### CPU and repository checks

- `ruff check` and `ruff format --check` passed on the full checkout (534 files formatted).
- `python .github/hygiene.py` passed after staging the new tracked files; `python .github/whitespace.py` on changed text files and `git diff --check` passed.
- `python -m pytest -q --tier cpu` in a CPython 3.11.3 test environment after rebasing onto `8035a2c`: **1297 passed** (includes the new Mooncake lock/installer/smoke and container recipe tests plus the 26 Mooncake connector contract tests from #118).
- `python docs/research/2026-12-19-mi210-records/verify.py` passed.
- Focused container/hygiene/Mooncake tests (`test_mooncake_packaging.py`, `test_container_build.py`, `test_docker_wheel.py`, `test_container.py`): 45 passed.

## Connector contract

2026-12-28: the pinned vLLM runtime did not change in this PR (`vllm` 0.35.0+rocm101, base digest `6735b43...`), so a connector-contract re-run is not triggered by a runtime change. Issue #118 merged as `8035a2c` (PR #126) while this branch was in progress; this branch was rebased onto it, and the full CPU tier after rebase passed 1297 tests including 26 Mooncake connector contract tests (`tests/cpu/test_mooncake_connector.py` and `tests/cpu/test_mooncake_contract.py`, 26 passed standalone).

## Rollback

The previous image and tag remain the rollback: `vllm-cdna2:0.2.0` from the pre-change recipe (or its saved `.sif`). New verification output uses a separate `.sif` path and did not replace another writer's image. To roll back a deployed image, retag the saved previous image as `vllm-cdna2:0.2.0` or rebuild the baseline recipe from `137faf0`; the pinned upstream base digest is unchanged. Removing the Mooncake install and smoke steps returns the prior image content; no serving default depends on Mooncake in this PR.

## Limits and untested work

- No GPU, RDMA, InfiniBand, cross-node Store, capacity, eviction, or performance qualification was run; those remain in issues #120–#124.
- No connector semantics or cache-layout changes were made; those remain in #118 and #119.
- Only the locked combination above is claimed. Other Python, glibc, ROCm, wheel or vLLM combinations are untested.
- Docker Engine CLI/daemon was not installed on the login host; the Docker recipe was executed with rootless Podman 6.2.1 / Buildah 1.46 using the local base-tag substitution and single-UID mapping above, so a literal Docker Engine build/run and rootful ownership layout remain untested here. The Podman storage and Docker archive were temporary verification artifacts; logs, image digests and hashes are retained.
