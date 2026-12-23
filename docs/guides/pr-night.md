# Overnight draft checks on Slurm

Use `pr-night` from the AMD controller host. It asks OpenCode to review assigned drafts with GPT-6.3 Astra through the OpenAI API. It runs one GPU job at a time, keeps branches in draft and never merges. Use it only with trusted branches in this repository.

## First use

Run `pr-night setup` in an interactive terminal. Enter the OpenAI API key and then a fine-grained GitHub token for this repository when prompted. Grant Contents and Pull requests read and write access for branch commits and PR comments. Use an expiring token, check the [GitHub permissions](https://docs.github.com/en/rest/authentication/permissions-required-for-fine-grained-personal-access-tokens) and limit the OpenAI project to the intended usage. Setup checks the GitHub identity and model catalogue. A successful check does not guarantee write permission, quota or inference.

The two credentials are separate plaintext files with mode 0600 under `~/.config/pr-night`. Rotate with `pr-night setup --replace openai` or `pr-night setup --replace github`. Never put keys in a goal, the checkout, a Slurm script or a command argument. The run passes only the OpenAI key to OpenCode. Job submission exports PATH and HOME. Apptainer runs offline with a private temporary workspace.

## Commands

~~~sh
pr-night list
pr-night preview --pr 7 --probe boundary
pr-night start --pr 7 --no-repair --max-jobs 2 --goal "Check missing MI250 boundary parity. Report failures for desktop review. Stop when the probe passes."
pr-night status
pr-night stop
~~~

`list` and `preview` work before setup using the public repository owner's assignments. Preview checks out the current head and asks Slurm for a scheduling estimate. It makes no allocation, model request or GitHub write. Queue availability can change. Pick a current PR number and a probe that exists on its head.

When a draft mentions a sealed kit or checkpoint and also adds or updates
`scripts/mi210_nano_diagnostics.py`, the controller can review the independent
`graph` and `prefill` cases. It excludes generic GPU checks and keeps full-model
qualification blocked. Changes under `tests/model/` still block the whole draft.
For [#2](https://github.com/n1024829/vllm-mi250/pull/2), check the scope and
request up to two single-GPU jobs on MI210 with a 15-minute limit each.

~~~sh
pr-night list --pr 2
pr-night start --pr 2 --no-repair --max-jobs 2 --attempts 2 \
  --goal "Run each missing synthetic Nano probe once, graph then prefill. Skip checkpoint work and report any failure."
~~~

For a whole queue, omit `--pr`. Add `--authored` to include your own unassigned drafts. A draft assigned only to another contributor stays outside your queue even if you authored it. Only same-repository, open drafts qualify. The worker reads the queue at launch and finishes after one pass or when a limit applies. A later assignment needs a new campaign. You can disconnect after the start message. A private tmux server on the same host runs the controller. Automatic recovery after a host restart is unsupported.

~~~sh
pr-night start --no-repair --max-jobs 8 --attempts 3 \
  --goal "Check my assigned drafts. Skip completed checks. Run relevant weight-free parity probes and report failures for desktop review."
~~~

The controller has no campaign or queue deadline. Omit the retired `--hours` option. A pending job can wait indefinitely. The per-job time limit starts at allocation. Use `pr-night stop` to cancel an active or pending job. The defaults are eight submissions and three attempts per PR. Each PR gets up to twelve OpenCode decisions, with no inference while waiting on Slurm. There is no dollar cap. Use `--no-repair` on login nodes to keep CPU builds and fixes on the desktop. The controller still records the planned check and full SHA in a PR comment before submitting.

## Automatic results

After each submission the controller updates its own planning comment with a dated outcome for the tested SHA. The comment includes the job ID, requested GPU partition, Slurm state, exit code and available SIF and wheel digests. A verified boundary pass records both request orders. The result applies only to the recorded revision and probe. Review any later changes before using it for qualification.

Failed jobs, cancellations and unverified attempts also update the comment. The controller publishes only selected fields. It keeps raw output, provider responses and skip decisions private. A failed GitHub update retries once on the same comment without resubmitting the job. If delivery remains uncertain, check `pr-night status` and compare the comment with the attempt's private `github-result.json` before updating it manually. A hard process or host failure can still interrupt reporting.

## Checks and repairs

On a GPU-only installation, create the empty marker `~/.local/share/pr-night/gpu-only`. It forces `--no-repair` and blocks the worker's CPU validation path. Keep this marker on the AMD login host. A GPU job still builds its own wheel inside the allocation.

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
