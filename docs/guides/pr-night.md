# Overnight draft checks on Slurm

Use `pr-night` from the AMD controller host. It asks OpenCode to review assigned drafts with GPT-6.3 Astra through the OpenAI API. The controller owns scheduling and enforces the deadline. It runs one GPU job at a time, keeps branches in draft and never merges. Use it only with trusted branches in this repository.

## First use

Run `pr-night setup` in an interactive terminal. Enter the OpenAI API key and then a fine-grained GitHub token for this repository when prompted. Grant Contents and Pull requests read and write access for branch commits and PR comments. Use an expiring token, check the [GitHub permissions](https://docs.github.com/en/rest/authentication/permissions-required-for-fine-grained-personal-access-tokens) and limit the OpenAI project to the intended usage. Setup checks the GitHub identity and model catalogue. A successful check does not guarantee write permission, quota or inference.

The two credentials are separate plaintext files with mode 0600 under `~/.config/pr-night`. Rotate with `pr-night setup --replace openai` or `pr-night setup --replace github`. Never put keys in a goal, the checkout, a Slurm script or a command argument. The run passes only the OpenAI key to OpenCode. Job submission exports PATH and HOME. Apptainer runs offline with a private temporary workspace.

## Commands

~~~sh
pr-night list
pr-night preview --pr 7 --probe boundary --hours 8
pr-night start --pr 7 --hours 2 --max-jobs 2 --goal "Check missing MI250 boundary parity. Repair a reproduced failure and rerun. Stop when the probe passes."
pr-night status
pr-night stop
~~~

`list` and `preview` work before setup using the public repository owner's assignments. Preview checks out the current head and asks Slurm for a scheduling estimate. It makes no allocation, model request or GitHub write. Queue availability can change. Pick a current PR number and a probe that exists on its head.

For a whole queue, omit `--pr`. Add `--authored` to include your own unassigned drafts. A draft assigned only to another contributor stays outside your queue even if you authored it. Only same-repository, open drafts qualify. The worker reads the queue at launch and finishes after one pass or when a limit applies. A later assignment needs a new campaign. You can disconnect after the start message. A private tmux server on the same host runs the controller. Automatic recovery after a host restart is unsupported.

~~~sh
pr-night start --hours 8 --max-jobs 8 --attempts 3 \
  --goal "Check my assigned drafts. Skip completed checks. Run relevant weight-free parity probes, fix reproduced failures and report remaining blockers."
~~~

The default is six hours, eight submissions and three attempts per PR. Queue waits and CPU checks count toward elapsed time. Each PR gets up to twelve OpenCode decisions, with no inference while waiting on Slurm. An early success can finish well before the deadline. There is no dollar cap. Use `--no-repair` to disable automatic commits. The controller still records the planned check and full SHA in a PR comment before submitting.

## Checks and repairs

| Probe | Partition | Maximum job minutes | Scope |
| --- | --- | ---: | --- |
| boundary | MI250 | 15 | Nano 256/257-key peer isolation |
| graph | MI210 | 15 | Nano synthetic graph check |
| prefill | MI210 | 15 | Nano synthetic prefill check |
| device | MI210 | 15 | Device arithmetic and plugin smoke |
| gpu | MI210 | 45 | Single-device GPU pytest tier |

The controller skips documentation-only changes and reports missing checkpoint work. It has no serving, timing or multi-GPU recipe. A probe pass requires successful Slurm accounting and the worker's exact start and matching completion lines in order. Both are checked across the log, separately from the short filtered excerpt. It covers only that probe. Use the [qualification guide](../research/2026-12-22-qualification-inputs.md) for the remaining evidence. Keep production defaults unchanged.

OpenCode receives the goal, PR text, selected public code, comments, previous decisions and filtered output excerpts. Keep private information out of those inputs. Tool use is denied in the review session. The controller validates structured proposals. Only a failed job that reached the probe enables an edit to an existing changed Python implementation file. The controller runs Ruff, builds the wheel, runs all three CPU tiers and rechecks the assignment and head. GitHub accepts the commit only at the expected parent SHA. The controller fetches that published revision before retrying. Inspect any generated commit and evidence before approval. CPU tests alone cannot validate a model.

## Status and rollback

Reports and job outputs stay under `~/.local/share/pr-night` outside Git. `status` shows the latest report tail and active Slurm job. `stop` signals the worker to cancel its uniquely named job. The controller waits for the job to disappear from your queue before clearing the active record. If cancellation, submission identity or queue visibility is uncertain it keeps the record and blocks a new launch. Verify with `squeue --me` and `sacct`. See the [rehearsal and recovery checks](../research/2026-12-22-pr-night-controller.md). On abnormal termination, check the recorded job ID and name before cancelling it. A missing finish record or unresolved active job blocks a new launch. Preserve the old campaign directory and move its `last.json` pointer aside only after checking that the worker has exited and no job remains. Revert an unwanted repair with a new reviewed commit on the draft branch.

## Deployment

The controller host needs Linux Python 3.10 or newer, tmux, Git, Slurm clients and OpenCode 2.6.7. The job environment uses the project's pinned Python from the runtime image. Install [the controller](../../scripts/pr_night.py) and [the worker](../../scripts/pr_night_job.sh) together in a private directory and link the executable controller as `~/.local/bin/pr-night`. Put Apptainer on the controller and compute PATH. The shared private data directory needs these inputs.

- `image` contains the exact `stock_image` string in [the runtime lock](../../src/vllm_cdna2/data/runtime.lock.json).
- `runtime.sif` is the Apptainer conversion of that stock image. Create `runtime.sha256` with `sha256sum runtime.sif > runtime.sha256` in the same directory. The worker builds the PR wheel offline inside that runtime.
- `wheels/` contains the compatible offline test wheels for pytest, jsonschema, their dependencies and the pinned Ruff. Use only trusted wheels.
- An optional `fuse/bin/squashfuse` launcher lets Apptainer mount the SIF when the site has no global helper.

Rollback the tool by stopping the campaign, confirming allocation release and removing the launcher from PATH. Revoke unused tokens. Existing serving deployments and the normal project checkout are independent of the controller.
