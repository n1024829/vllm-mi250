# Local provenance and packaging audit

12 December 2026. Scope includes the tree at `948da96` and the local review changes. **Redistribution is unresolved.** No tracked root grant, project licence metadata, or prior LICENSE, COPYING or NOTICE in available Git history establishes the owner's choice. No new rights have been asserted. This is an inventory of available evidence.

## What the archives contain

| Material | Evidence and outstanding questions |
|---|---|
| Controller, scripts, documentation and original tests | The base has 145 tracked files. All 23 Apache-2.0 SPDX file headers at that base are under tests. No blanket grant was found for project contributions. Check authorship, imported portions and contributor permission with the owner. |
| Test sources | Four files in `tests/inkling_helpers`, eight under `tests/tiers/architecture`, one CPU API contract test, two GPU tests, seven runtime CPU files and one Small test carry the identifier. Eleven of these name contributors to the vLLM project in SPDX copyright notices. Retain all original notices. Follow the [test provenance](TESTING.md#coverage-from-the-pinned-inkling-repository) and file history for adaptations. The identifier alone does not establish rights to other files. |
| Original patches | The [original source record](cdna2/data/upstream.lock.json) preserves the GitLab revision, seven patch hashes and raw file digests for historical review. Plugin builds use local Python files. The local GitLab snapshot of `mobotthebot/vllm-gfx90a-dockerfiles` does not supply a blanket grant for the entire series. Confirm provenance of each contribution and accompanying NOTICE text at source. Local hashes only bind bytes. |
| [Plugin package](plugin/cdna2_inkling) | 22 AMD Python modules, each with Apache-2.0 and a copyright notice naming contributors to the vLLM project. A separate locally written quantiser replaces the extracted `quant_config.py`. The [notice](licenses/NOTICE.txt) maps each module to its original series entries and lists local adaptations. Retain headers and review file-level notices before redistribution. The plugin links against a separately pinned stock runtime. |
| Checkpoints, tokenizer and sample data | Separate publisher terms apply. [Model metadata](cdna2/data/models.lock.json), [sample metadata](cdna2/data/headers.lock.json), prompts and recorded outputs need provenance review in their own right. The controller ships local JSON metadata and prompts. Neither archive includes weights, a complete tokenizer, raw reference logits, a runtime image or the source patches. |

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

The [builder](cdna2/backend.py) verifies 22 local stock modules before [profile tuning](cdna2/stage.py). The `mini-parity` profile selects the [alternative attention module](plugin/profiles/mini_parity/ops/attention.py) after checking the measured profile. The two implementations retain their original headers. The [backend lock](cdna2/data/backend.lock.json) retains the original stock and measured digests. Each digest covers the UTF-8 JSON string of the module text with LF line endings, as computed by `cdna2.io.digest`. The [upstream lock](cdna2/data/upstream.lock.json) uses the same scheme for the raw modules and direct SHA-256 for the original patch files.

The source distribution includes the plugin package, alternative attention module, builder, locks and notices. The controller wheel omits the AMD modules. Each plugin wheel contains 22 AMD modules with one selected attention implementation. Plugin wheels include the [Apache 2.0 text](licenses/LICENSE-2.0.txt) from the vLLM 0.35.0 source archive and the [notice](licenses/NOTICE.txt). Staging compares both with the local files. See the [historical offline comparison](REVIEW.md#historical-offline-builds).

The earlier audit found 75 archive members in the controller wheel and 97 per plugin wheel. Those older wheels lacked LICENSE, COPYING, NOTICE and licence metadata. See `runs/review/wheels.json` and [build evidence](REVIEW.md#offline-verification). Regenerate the checkout inventory with `git grep -l SPDX-License-Identifier HEAD -- tests`, `git grep -l SPDX-FileCopyrightText HEAD -- tests`, `git log --all -- LICENSE COPYING NOTICE` and `git log --follow -- <file>`. Use `python -m zipfile -l <wheel>` and inspect `*.dist-info/METADATA` after extraction.

## Owner decision and proposed patch

The owner needs to identify the rights holders, confirm which original files and contributions they can license, state the intended licence and exclusions, and confirm modification and redistribution terms for the imported tests, patches and generated modules. Obtain the applicable upstream licence and notices for each source. The local import leaves external release pending that review.

If those checks confirm Apache-2.0 for the original code and compatible packaging of third-party material, the proposed change below is for review only. Add the complete unmodified official Apache 2.0 text as `LICENSE`, reviewed attributions and applicable upstream notices in `THIRD_PARTY.md` and any required `NOTICE`. Include any separate licence texts and file-level modifications. Example assuming all three listed files exist and the selected setuptools supports PEP 639.

~~~diff
 [build-system]
-requires = ["setuptools>=68"]
+requires = ["setuptools>=77.0.3"]
 [project]
+license = "Apache-2.0"
+license-files = ["LICENSE", "NOTICE", "THIRD_PARTY.md"]
~~~

~~~diff
         shutil.copy2(ROOT / "pyproject.toml", project)
+        for notice in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
+            shutil.copy2(ROOT / notice, project)
~~~

Preserve the existing backend notices when adjusting both lists to the confirmed notice set. Rebuild a controller sdist and wheel, then two fresh plugin wheels per profile. Reject missing or changed licence bytes, unreviewed file headers, incorrect `License-Expression` or `License-File` fields, unexpected data files and missing modification records. Review any source digest changes independently. No proposed packaging change has been applied.
