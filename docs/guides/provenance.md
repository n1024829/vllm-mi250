# Provenance

The owner confirmed redistribution on 19 December 2026. See [terms and exceptions](../../THIRD_PARTY.md) and [modifications](../../NOTICE). The following evidence describes the source before consolidation.

## What the archives contain

| Material | Evidence and outstanding questions |
|---|---|
| Controller, scripts, documentation and original tests | The base has 145 tracked files. All 23 Apache-2.0 SPDX file headers at that base are under tests. No blanket grant was found for project contributions. The owner has since confirmed contributor permissions. |
| Test sources | Four files in `tests/inkling_helpers`, eight under `tests/tiers/architecture`, one CPU API contract test, two GPU tests, seven runtime CPU files and one Small test carry the identifier. Eleven of these name contributors to the vLLM project in SPDX copyright notices. Retain all original notices. Follow the [test provenance](testing.md#coverage-from-the-pinned-inkling-repository) and file history for adaptations. The identifier alone does not establish rights to other files. |
| Original patches | The [original source record](../../src/vllm_cdna2/data/upstream.lock.json) preserves the GitLab revision, seven patch hashes and raw file digests for historical review. Plugin builds use local Python files. The local GitLab snapshot of `mobotthebot/vllm-gfx90a-dockerfiles` does not supply a blanket grant for the entire series. Retain the source attribution and modification records. Local hashes only bind bytes. |
| [Plugin package](../../src/vllm_cdna2/models/inkling2/backend) | 22 AMD Python modules, each with Apache-2.0 and a copyright notice naming contributors to the vLLM project. A separate locally written quantiser replaces the extracted `quant_config.py`. The [notice](../../NOTICE) maps each module to its original series entries and lists local adaptations. Retain headers and review file-level notices before redistribution. The plugin links against a separately pinned stock runtime. |
| Checkpoints, tokenizer and sample data | Separate publisher terms apply. [Model metadata](../../src/vllm_cdna2/data/models.lock.json), [sample metadata](../../src/vllm_cdna2/data/headers.lock.json), prompts and recorded outputs need provenance review in their own right. The controller ships local JSON metadata and prompts. Neither archive includes weights, a complete tokenizer, raw reference logits, a runtime image or the source patches. |

At backend revision `1977034556e71d16fbaa3d9d849c908f9ac7f185` in `vllm_0.34.0_inkling/patches/series`, the literal counts include diff context. Zero means no identifier in that diff, with no inference about the licence on the affected file.

| Series | Scope | SPDX licence / copyright occurrences |
|---|---|---|
| 0002 | ROCm port | 21 / 23 |
| 0003 | CDNA 2 Small | 2 / 3 |
| 0004 | Mini loop | 3 / 3 |
| 0010 | DFlash auxiliary ID validation | 0 / 0 |
| 0016 | Round-to-nearest division | 0 / 0 |
| 0018 | Batch-independent attention | 0 / 0 |
| 0019 | Dynamic taps | 0 / 0 |
