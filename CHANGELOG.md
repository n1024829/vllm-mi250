# Changelog

## Unreleased

Consolidate the controller, Inkling backend and optional Nano integration in vllm-cdna2. The first unified wheel targets Python 3.11+. No release tag has been issued for this migration.

The `--cpu` container helper and `runtime_cpu` tier now set `VLLM_TARGET_DEVICE=cpu` and disable plugin registration. On 20 December 2026, [Docker, Apptainer and Charliecloud](docs/research/2026-12-20-container-validation.md) passed all 232 runtime tests and stock CLI help with these settings. GPU validation remains pending.

| Version | vLLM | ROCm | Base image |
|---|---|---|---|
| 0.2.0 (planned) | 0.35.0 at 4cc0dd4cb95e7cbe783e2532778520cfda95b914 | 10.1 | docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7 |
