# Mini GPU test preparation · 13 December 2026

**Ready for supervised diagnostics.** Use the [23-job budget plan](../../mi210-diagnostics.md#budget-diagnostics-alongside-other-tests) to investigate Mini responses while independent GPU work proceeds. The five controls and nine budget variants run on ordinary Mini in job four. The supervisor exports the results immediately. Review them on CPU while the GPU runs one job at a time. A failed control blocks all three DSpark stages. It does not block the expert probes, architecture, trace, chunking or model jobs. Each job retains its other prerequisites.

The [18-job short plan](../../mi210-diagnostics.md#short-dspark-plan) is still available. It stops all 15 subsequent jobs if the response gate fails. The existing full and component plans retain the older cutoff probe.

## Merged work

Both tasks branched from `69f57d9`. Their base matches the tree of the earlier local `3ef5be1`. The source branches and worktrees remain intact.

| Task | Local commit | GitHub commit |
|---|---|---|
| [A · Response limits](A-responses.md) | `83106a6e6dd9bed4b049eae57c65964a0d9619c7` | [41ea1bb](https://github.com/n1024829/vllm-mi250/commit/41ea1bbed18136de75d60351c7bae430cc47212f) |
| [C · DSpark evidence](C-dspark.md) | `1d1c9ba14a6a94d7a14b6c6ccf1515862d9e6913` | [3a7aa1d](https://github.com/n1024829/vllm-mi250/commit/3a7aa1d2c141c8910eafb1ebc61f77e8aea3c746) |

The integration includes the CPU tools and their tests in the offline archive. Serving defaults, model weights, runtime pins, original prompts, admission thresholds and the fixed DSpark verifier are unchanged. Tasks B, D, E, F and G were outside this merge.

## Offline checks

| Check | Result |
|---|---|
| Checkout | 476 CPU tests and three subtests passed. All 67 draft CPU tests passed. Shell syntax and both controller simulations passed |
| Package | Both sites and 477 payload files verified. All 449 bundled CPU tests and three subtests passed. The extraction verified again after testing |
| Assets and compatibility | Local Mini checkpoint and 54-tensor MTP verified. Both plugin sites passed the static vLLM 0.35.0 checks |
| Offline gfx90a compilation | 28 parity and 22 DSpark kernel configurations. The CPU interpreter checked ten attention cases with its BF16 adapter and eight mixed acceptance pairs for DSpark |
| Response replay | 125 historical rows available, nine thinking interventions unmeasured. Synthetic failed and passing controls kept the same verdict and measurements after export redaction |
| DSpark replay | All 612 classifications agreed between the controller and pinned-source simulations. A missing execution callback still caused the fixed verifier to refuse the simulated chunked run |
| Linux supervisor | The 17-, 18-, 23- and 11-job plans had execution disabled. A simulated response failure in the budget plan blocked only smoke, eager and graph. Watchdog, export integrity and refusal checks passed |

The local handoff is under `runs/mini-ac-ready-20261213/`. Verify both archive sidecars, then compare the regenerated plan with `budgets.json`. The selected plan binds both site groups and the exact job list. A fresh session still needs authorisation, a verified host, image and assets, independent shutdown protection and new private limits. No GPU was used for these checks.

## Device decisions

1. Check the first JSON and no-tool interventions at 192 and 64 thinking tokens, respectively. Keep the original 256 and 128 output limits. Look for unchanged prefixes, a closed frame, correct content, no forbidden calls and a natural stop. The historical controls still fail. No variant grants admission.
2. Prepare a fix in a separate checkout if needed. Retest it with a fresh verified package after the live queue ends. Keep independent calibration open.
3. Only after ordinary checks pass, run cache-off DSpark smoke, eager and graph in order. Preserve the first unexplained null callback. A separate observation of requested proposals and context storage may help attribute it. Never infer live replay from that observation.
4. Keep the scheduler repeat, paired prefill screen, fusion A and 256K fixed-target confirmation separate. They each require their own comparison. Keep 1M testing paused.
