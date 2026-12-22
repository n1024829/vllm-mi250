# Working in this repository

Claim a roadmap ID and use one branch from main following [CONTRIBUTING.md](CONTRIBUTING.md). Keep work scoped. Preserve user work, source notices, checkpoint identifiers and lock hashes. Keep root files within the repository allowlist and put dated findings in docs/research. Keep raw evidence outside Git.

Read the relevant [architecture decision records](docs/decisions/README.md) before proposing or implementing architectural changes. For weight formats and conversion, follow [ADR 0001](docs/decisions/0001-preserve-publisher-precision.md). If new evidence warrants revisiting a decision, link the record and explain what changed.

Use lazy GPU imports and runtime flags. Reuse common kernels. Add CPU contracts and numerical tests. Run Ruff, the wheel build, pytest --tier cpu and pytest --tier draft_cpu. Run runtime_cpu in the pinned runtime when available. Record uncertainties, success criteria, estimated minutes and rollback before marking ready-gpu.

## GPU access

Project GPU jobs on the AMD Slurm cluster need no per-run approval; see [GPU access](CONTRIBUTING.md#gpu-access) for scope. Other GPU use still needs explicit approval for each run. Run GPU workloads only on allocated compute nodes and respect Slurm and site limits.

Check parity before timing. Report both launch orders, median and spread in the PR. Keep experimental paths opt-in. Require two clean passes and rollback for new models. Follow review and squash merge requirements. Agents may update the roadmap and open draft PRs.

## GPU qualification before merge

Commit and push work to its feature branch before GPU testing. Open a draft PR and record the commit to test. Keep the PR in draft and do not merge into main until the following conditions are met.

- If the change can affect GPU correctness, performance, memory use or serving behaviour, qualify the affected path on representative hardware. This includes opt-in kernels, model changes, runtime dependencies and serving profiles. Verify that the changed path ran and passed the agreed checks for the intended workload. CPU tests, compilation and short screens alone cannot qualify a full workload.
- Link the dated results in the PR. Identify the tested commit, wheel, hardware, settings, coverage and rollback. Check that the proposed merge still matches the tested behaviour. Repeat affected tests after relevant code, configuration or integration changes. A documentation-only follow-up does not invalidate a run.
- If GPU testing is irrelevant, briefly explain why in the PR. Documentation, tooling and CPU-only changes normally qualify for this exception when device behaviour is unchanged. Cite the original evidence for any device claims.

If applicability is unclear or evidence is missing, keep the PR in draft and describe the remaining check.

## Privacy and anti-doxxing rules

- **No PII:** Never include real names, personal email addresses, physical addresses, phone numbers or IP addresses in source code, tests, logs or documentation.
- **Sanitize local paths:** Strip local machine usernames and absolute directory paths (for example `/Users/yourname/...`) from error logs, build scripts and config files.
- **Use dummy data:** Always use RFC-compliant mock data (for example `@example.com`, `555-0100`, `192.0.2.1`) for fixtures, seed scripts and examples.
