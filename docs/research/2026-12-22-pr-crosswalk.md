# P1.6 · PR references after repository recreation · 22 December 2026

See the [AMD Codex prompt and qualification order](2026-12-22-amd-qualification.md) for the 22 December pinned heads. Those pins are historical: several items have since merged, including #1, #4, #5, #6, #9, #11 and #15. Use the roadmap ID, linked source and full commit when reproducing a run. Git history and dated reports retain old PR numbers; current numbers can refer to unrelated work. [P1.5](https://github.com/n1024829/vllm-mi250/pull/15) records the current expert/Mini ownership split.

| Historical PR | Scope | Current source or work |
| --- | --- | --- |
| 8, 9, 10 | Decode graph, prefill and runner | [Integrated Nano controls](2026-12-20-nano-4k-combined.md), with follow-ups [16](https://github.com/n1024829/vllm-mi250/pull/16) and [7](https://github.com/n1024829/vllm-mi250/pull/7) |
| 12, 25 | Screen and combined 4K | [Screen](2026-12-20-nano-screen-mi210.md) and [paired results](2026-12-21-mi210-qualification-results.md) |
| 20 | Profile switching | [1](https://github.com/n1024829/vllm-mi250/pull/1) |
| 27, 28, 29 | Queue, refresh and recovery | Main commits `8b4de34`, `d74b5ac`, `f7ac489` |
| 30, 31 | Model comparisons and writers | [2](https://github.com/n1024829/vllm-mi250/pull/2), [3](https://github.com/n1024829/vllm-mi250/pull/3) |
| 32, 33, 35 | Kernel search, finalists and Petit study | Main commits `e1c5cad`, `0fd40c8`, `b4b807e` |
| 36, 38, 40 | Fixed layout, projections and adaptive layout | [4](https://github.com/n1024829/vllm-mi250/pull/4), [5](https://github.com/n1024829/vllm-mi250/pull/5), [6](https://github.com/n1024829/vllm-mi250/pull/6) |
| 37, 39, 42 | Docker, retired Mini reader and Mini drift | Main `0f12a61`, reader branch `3482013`, main `0c4c8f7` |
| 43, 45, 46 | Fixtures, isolation probe and roadmap | Main `66f7dc6`, [7](https://github.com/n1024829/vllm-mi250/pull/7), main `880f8dd` |

Old comment IDs preserved for archive lookup are 7943792835 (39), 7932423552 (36), 7944596930 (40), 7942669498 (30) and 7943916306 (38). The [roadmap](../../ROADMAP.md) is updated as work merges and may still contain older links; this crosswalk is the mapping for historical PR numbers. Those reports do not recover missing samples. Original test hashes in dated notes refer to the original runs, even when only a rewritten commit or local copy of the report remains available. Do not substitute a replacement SHA in a test record.

The [fixture guide](2026-12-22-qualification-inputs.md) retains its historical pinned source commits. Validate a new build against the corresponding current PR or merged commit before reuse. M2.3 preparation is covered by its merged implementation and [results](2026-12-20-nano-4k-mi210.md). Keep numerical follow-ups open. M2.9 through M2.12 describe components already assigned under the current split.

This change edits documentation only. Review the link targets and revert this patch to roll back. No GPU run is needed.
