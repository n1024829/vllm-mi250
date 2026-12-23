# AMD Codex prompt for Nano qualification | 22 December 2026

Work in n1024829/vllm-mi250 on the AMD Slurm cluster. Follow AGENTS.md, CONTRIBUTING.md and the [historical PR crosswalk](2026-12-22-pr-crosswalk.md). Qualify the open branches as they stood on 22 December independently; the IDs below are historical pins, not current heads. #1, #4, #5, #6, #9, #11 and #15 have since merged. Preserve other contributors' work, published precision, all locks and the standard two-slot profile. Keep Flash serving disabled. Do not merge, self-approve, promote defaults or modify unrelated branches.

## Check out the exact revisions

Use a clean worktree for each work item. The heads below are the 22 December revisions. If a PR head has moved, review the difference and repeat affected checks before using newer code; otherwise fetch the pinned commit for the historical reproduction. Keep the original evidence tied to the original revision and use the linked runbook at that revision.

~~~sh
set -eu
git fetch origin "refs/pull/$PR/head"
if test "$(git rev-parse FETCH_HEAD)" != "$EXPECTED_HEAD"; then
  git fetch origin "$EXPECTED_HEAD"
fi
test "$(git rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
git worktree add --detach "$NEW_WORKTREE" "$EXPECTED_HEAD"
~~~

| PR and procedure | 22 Dec pinned head | Estimated device minutes | Dependency and check |
|---|---|---|---|
| [#7 M2.5](https://github.com/n1024829/vllm-mi250/blob/47d0dfd3b1de1db0e9a22cc5bc227726cb7de1ea/docs/research/2026-12-22-nano-prefill-boundary.md) | `47d0dfd3b1de1db0e9a22cc5bc227726cb7de1ea` | 10 | Run first. Four cases and 16 exact comparisons, no checkpoint. |
| [#16 M2.29](https://github.com/n1024829/vllm-mi250/blob/4b2a0f765152c95727c2c08adf9e45a4c1b9c0a9/docs/research/2026-12-22-nano-c4-campaign.md) | `4b2a0f765152c95727c2c08adf9e45a4c1b9c0a9` | 120-180 | Five stages including both HTTP profiles. No timing. |
| [#19 M2.19](https://github.com/n1024829/vllm-mi250/blob/505912338ad2f0d671842491d107feeffc4b050b/docs/research/2026-12-22-nano-c4-reference.md) | `505912338ad2f0d671842491d107feeffc4b050b` | 100-160 extra | First repeat M2.29 on this wheel. Then compare serial and concurrent scheduling. |
| [#20 M2.26](https://github.com/n1024829/vllm-mi250/blob/1df8f9fd9e0e5b9fdfafdea64bd65f8851165386/docs/research/2026-12-22-nano-finalist-model.md) | `1df8f9fd9e0e5b9fdfafdea64bd65f8851165386` | 90-150 per plan | C1 is independent. Both C4 plans need M2.29 and M2.19 evidence. Reserve 180 for C1 and 210 per C4 plan. |
| [#3 M2.18](https://github.com/n1024829/vllm-mi250/blob/af6987aa8eb8d025724aa9c371a065b85149e5b8/docs/research/2026-12-21-nano-offline-search.md) | `af6987aa8eb8d025724aa9c371a065b85149e5b8` | 10 | Standalone eager writer on MI210 after capacity and graph parity. Retain the independent control. |
| [#21 M2.30](https://github.com/n1024829/vllm-mi250/blob/1301cf8545dbb65182c17e059e3e4198e0407d19/docs/research/2026-12-22-nano-graph-writer.md) | `1301cf8545dbb65182c17e059e3e4198e0407d19` | 60-90 per width | Repeat the graph and unfused campaigns on the integrated wheel. Require the MI210 arithmetic screen. Allow another 90-150 per extended policy. |
| [#2 M2.16](https://github.com/n1024829/vllm-mi250/blob/5fec89d3785b1e95a57fef539e8f2cf7ce8e97cf/docs/research/2026-12-22-nano-kernel-handoff.md) | `5fec89d3785b1e95a57fef539e8f2cf7ce8e97cf` | 90-120 each | Run conv, RMS, wave and softmax separately. Gate the stack on #7 and the first three campaigns. Keep softmax separate. |
| [#14 M2.2](https://github.com/n1024829/vllm-mi250/blob/300f5225b50b402c0179f07f8d91093819a6149a/docs/research/2026-12-22-nano-mtp-handoff.md) | `300f5225b50b402c0179f07f8d91093819a6149a` | 90 + 90 | Depth-one diagnostic, then paired qualification. Require acceptance and late rejection with correct continuation. |
| [#17 R1.10](https://github.com/n1024829/vllm-mi250/blob/e1a153c38957fe3e2846389dd3d338007ebe9d25/docs/research/2026-12-22-pr-night-controller.md) | `e1a153c38957fe3e2846389dd3d338007ebe9d25` | 0 | Controller checks only. Skip paid inference and unattended campaigns. |

## Prepare and schedule

1. Confirm the applicable Linux CI results. Run Ruff, format, build, archive, imports, hygiene, pinned API checks and the CPU, draft_cpu and pinned runtime_cpu tiers. Keep GPU visibility off for CPU checks. Verify the [fixture and kit procedure](2026-12-22-qualification-inputs.md#prepare-nano-4k-offline). Rebuild and install each exact wheel in isolation. Verify checkpoint, manifest, report and source hashes. Never transfer a desktop wheel into a device run.
2. Use sbatch and allocated compute nodes only. Preserve scheduler visibility, tokenizer mounts and the pinned offline image. Use one MI250 die per job unless the table specifies MI210. If MI210 is unavailable, record that dependency and continue independent work. Use new private output directories and separate workers, ports and caches.
3. Prioritise #7 and #16. Run #20 C1, the independent #2 campaigns and #14 in parallel when quotas, host memory and storage permit. Keep timed pairs sequential on the same idle die. Repeat #16 on #19 before measuring scheduling. Use those results to admit #20 C4. For #21, repeat the prerequisites on the integrated build and check #3 before writer comparisons. Do not combine writer, finalist and speculative experiments. Estimates exclude queue time, staging and rebuilds.
4. Stop each failing path on mismatch, missing dispatch, incomplete evidence, memory pressure or timeout. Confirm release, keep raw records private, and continue independent checks. Restore the documented control with fresh caches, test a known completion and verify rollback. Require exact IDs and stops, score bounds from the runbook and real execution. Require two clean passes where specified. Never infer full qualification from a short screen.
5. After parity, report both launch orders separately with median and spread, per-user tails, throughput, peak memory and replay counts where applicable. Record commit, image, wheel, hardware, settings, input digests, coverage, failures and rollback. Add sanitised dated findings to the relevant branch under docs/research and link them from its draft PR. If a fix is needed, commit and publish it before retesting. Keep failed or incomplete PRs in draft and report the exact remaining check.

#12 M3.1 is a separate CPU history fixture. It establishes no device acceptance rate or serving readiness. #18 P1.6 is documentation only. Neither requires a GPU run.
