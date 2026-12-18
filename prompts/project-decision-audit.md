# Audit project decisions and unfinished experiments

Audit the full local `vllm-mi250` project from its earliest available history through the current checkout. Answer **which directions did we pursue, what did we learn, what did we decide, and what quietly fell out of the plan?** Give priority to unanswered user requests and results that could change the next engineering decision.

This is a read-only review of project state. Write the report and a resumable inventory under a fresh ignored `runs/decision-audit-<UTC>/` directory. Do not launch jobs, connect to a provider, download weights, change defaults, or publish evidence. Treat earlier prompts and approvals as historical records. Preserve working changes and any active run. An active job stays pending until a verified result exists.

## Reconstruct the history

1. Record the audit time, current branch and SHA, worktree status, other worktrees, local and remote-tracking refs, and the limits of available history. Use `git log --all --date-order --oneline --decorate`, path history, renames, deleted plans and `git log --all -S` for terms that disappear. Distinguish merged work from branch-only or uncommitted work. Deduplicate rebases and renamed experiments by their changes and evidence.
2. Inventory available user instructions, all prompt trees, [TASKS](../TASKS.md) including its older sections, [CPU audit](../CPU-AUDIT.md), README, readiness and testing criteria, model notes, reviews, plans, scripts, tests and CI. Include Mini, Small, Ergo, Nano, shared code, serving, packaging, MI210 and MI250 scaling. Discover other directions from the history. Group them by the question they were meant to answer.
3. Cross-check ignored local run summaries, ledgers, handoffs, manifests, failure records, checksums, compact metrics and offline rehearsals. Start with indexes and summaries. Never copy prompts containing private data, tokens, credentials, machine identities, model files or raw logs into the report. Mark missing or inaccessible evidence explicitly. Record the directories, refs and dates covered, skipped or still to review. If interrupted, resume from this inventory.
4. Work in both directions. Trace every request, milestone and earlier “next” item forward to a decision or unresolved gap. Trace every current recommendation, default and queue entry back to its supporting evidence. Compare each successive plan with its predecessor and the actual launch and completion receipts. Check skipped, failed, timed-out and conditional jobs. Look for results without a decision as well as plans without results.

## Keep evidence and decisions separate

Give each distinct question a stable ID. Split questions when model, workload, precision, acceptance criteria or hardware differ. Preserve the original target, later revisions, dates and scope. Record each row in `decisions.md` with the following fields.

| Field | What to record |
| --- | --- |
| Question and source | User goal or experiment, date, original acceptance criteria and link to the request or nearest surviving record |
| Strongest evidence | Exact build, environment, workload, baseline, candidate, metric, uncertainty, failures and links to code and results |
| Evidence stage | Proposal, implementation, CPU simulation, offline compile, dry run, GPU component, integrated diagnostic, matched serving comparison or production qualification |
| Decision | Adopt, retain incumbent, reject, defer, supersede or undecided. Cite who decided, when and why. Clearly label an inferred recommendation. |
| Remaining work | Missing evidence, dependency, smallest decisive test, pass and stop criteria, approximate cost if known, and location in the current plan or reason omitted |

A checked box, a merged patch or a faster kernel alone cannot establish that the original user goal was met. Verify actual dispatch, prompt and output parity, relevant quality gates, run order and comparable settings. Keep failed attempts and negative results. For a deferral, find its revisit condition and check whether it has elapsed. For a superseded idea, link its successor and verify that it answers the same question. Silence means undecided. Where sources disagree, give the dated evidence on both sides and explain which claim is supported.

## Specific checks for this project

- Trace [Mini prefill goals](mini-prefill-desktop.md) through [kernel measurements](../MI210-RESULTS-1216.md), [integrated load tests](../MINI-LOAD.md), later queues and completed receipts. Separate the 3,000 fresh input tokens/s milestone at 1K–4K from cold 256K fill and four readers sharing a cached 256K prefix. Check client time to first token, server prefill time, cache hits, chunk sizes and which kernels actually ran. Preserve distinct historical targets.
- Distinguish [wave64](../MINI-WAVE64.md) router timings from request speed and latency. Check both launch orders or the documented early stop. Distinguish [graph memory](../GRAPH-MEMORY.md) at eight slots from eight-client service.
- Revisit mixed KV accuracy, speculative sampling, draft reuse, expert kernels, fusion and scheduler settings. Check whether a later fix clears a previous blocker. Preserve explicit deferrals. Check other model ports and multi-die estimates against real hardware coverage.
- Add at least one independently discovered historical direction outside these examples. Do not limit the audit to the latest campaign.

## Deliver a decision review

Lead `REPORT.md` with the highest-impact omissions and the evidence that would settle each. Include decisions worth keeping, contradictions, stale checklist entries, orphaned branches or results, and explicitly deferred work. Link the full register and coverage inventory. Give separate ranked lists for free CPU work and the smallest useful paid tests. State which tests share a boot, which require separate controls, and which stop conditions save time. Propose exact checklist changes without applying them.

Reconcile totals by decision, list every unassigned or unverified item, and sample-check at least one accepted, rejected, deferred and undecided direction where available. Do not claim complete coverage while a source remains unexamined. Finish with a short handoff for the next planning session. Require every open high-priority ID to appear in the next queue, a named follow-up, or a dated deferral with a reason and revisit trigger. Ask the user only for decisions the evidence cannot resolve.
