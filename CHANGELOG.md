# Changelog

## Unreleased

Consolidate the controller, Inkling backend and optional Nano integration in vllm-cdna2. The first unified wheel targets Python 3.11+. No release tag has been issued for this migration.

On 20 December 2026, the [unified Docker image](docs/research/2026-12-20-container-validation.md) passed all 232 `runtime_cpu` tests and stock CLI help with `VLLM_TARGET_DEVICE=cpu`. GPU validation remains pending.

| Version | vLLM | ROCm | Base image |
|---|---|---|---|
| 0.2.0 (planned) | 0.35.0 at 4cc0dd4cb95e7cbe783e2532778520cfda95b914 | 10.1 | docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7 |
