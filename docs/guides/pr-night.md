# Overnight draft checks on Slurm

Use `pr-night` from the AMD controller host. By default it asks OpenCode to review assigned drafts with GPT-6.3 Astra through the OpenAI API and runs one GPU job at a time. The explicit Nano batch below uses Slurm dependencies instead. Both modes keep branches in draft and never merge. Use only trusted branches in this repository.

## Simulate the campaign offline

The [simulator](../../scripts/pr_night_simulate.py) derives both its dependency graph and reservation limits from the pinned planner. No setup, credentials, network, Slurm, checkpoint or GPU is needed. It assumes every pinned draft is eligible unless omitted with `--stale`. It never writes a receipt or submits a job.

~~~sh
python scripts/pr_night_simulate.py
python scripts/pr_night_simulate.py --mi250 0
python scripts/pr_night_simulate.py --stale 19
python scripts/pr_night_simulate.py --reject nano-ref
python scripts/pr_night_simulate.py --fail nano-graph --dot
python -m pytest --tier cpu tests/cpu/test_pr_night*.py
~~~

Each synthetic stage occupies one slot for its full limit. Ready stages start in submission order. With one available MI210 and four MI250 dies, the thirteen reservations sum to 20 MI210 and 2,030 MI250 GPU minutes and finish in 720 elapsed minutes. With one die of each type they finish in 2,040 minutes. These are deterministic scenarios. Actual runtimes, queue delays, partition availability, placement and scheduling priority are unknown. If no available partition can make progress, remaining jobs stay pending and elapsed time is null.

The JSON contains every dependency and simulated start and end where applicable. Use `--dot` for the same graph in Graphviz format. A rejected submission leaves earlier requests in the simulated queue. A failed job cancels dependent stages. An unavailable draft excludes its descendants before submission. Check the actual eligibility and receipts separately.

In a real campaign an ambiguous launcher reply leaves the campaign unfinished. A stale worker identity or active job record blocks relaunch. Inspect the original process, queue and accounting before manual recovery. An unconfirmed GitHub reply keeps the pending result for reconciliation. Never resubmit a job to repair delivery. Install or roll back the controller only while idle. These checks cost zero GPU minutes and do not change the requested devices, source pins or workload.

## Submit the assigned Nano batch

~~~sh
pr-night list --nano
pr-night preview --nano
pr-night start --nano
pr-night status
~~~

Run `start` once. It submits the whole eligible batch in a private tmux session, then monitors it. Slurm decides when jobs can run. Each allocation requests one CDNA 2 GPU at TP1. Only the two standalone writer screens use MI210. The other eleven jobs each need one MI250 die. Four initial jobs can overlap. The default limit here is 13 submissions. `--max-jobs 2` selects the first two eligible jobs. A fresh start repeats eligible stages, even after a previous pass.

| PR | Work | Required evidence |
| --- | --- | --- |
| #16 | Four-slot graph | Independent |
| #20 | C1 finalist | Independent |
| #19 | Graph, then unfused reference | Its own five-stage graph summary |
| #3 | Standalone writer probe | #16 and #19 |
| #20 | C4 wide and narrow | #16 and both summaries from the same #19 build |
| #21 | Graph, reference, writer screen, C1 and C4 comparisons, extended policy | Repeat graph and reference on #21. Also require #3 before the integrated screen and both comparisons before the extended policy. |

Only assigned, open, same-repository drafts labelled `ready-gpu` at the [pinned revisions](../../scripts/pr_night_nano.py) qualify. Missing or stale drafts also exclude dependent stages. Changing the plan requires reviewing the new head, wheel, input hashes and relevant device procedure. The batch uses GitHub credentials without OpenCode or automatic edits. It ignores no failed prerequisites. Slurm uses `afterok` and cancels unsatisfiable dependencies. Each child checks the private receipt and summary before launching. Review the actual hardware, timings, memory headroom and rollback before accepting device evidence.

Install all three files `pr_night.py`, `pr_night_nano.py` and `pr_night_job.sh` together under `~/.local/share/pr-night` while idle. Preserve the launcher, runtime and credentials. Under that same directory, link `nano/model` to the read-only eight-file Nano checkpoint folder. For each pinned commit put its [sealed kit](../research/2026-12-22-qualification-inputs.md#prepare-nano-4k-offline) in `nano/<commit>/kit`. Put the verified writer screen for #3 and #21 and the refreshed kernel search for #20 in their respective `nano/<commit>/report.json`. Never put credentials, private kits or model files in Git. The controller checks metadata on one login CPU. Full checkpoint hashing and model execution run on compute nodes. The standalone MI210 probes receive no model mount.

Preview validates staging and sends independent scheduling estimates without allocations. Use `pr-night stop` to cancel the batch. Inspect `active.json` and Slurm if cleanup is uncertain. A submission rejection leaves already accepted jobs under monitoring. Per-stage `evidence` directories hold summaries and receipts. [Batch verification](../research/2026-12-23-pr-night-nano.md) describes the remaining hardware checks.

### Verify the evidence chain

R1.12 is a follow-up to [#17](https://github.com/n1024829/vllm-mi250/pull/17). Do not install over a running campaign or use the new checks to rewrite historical results. Test with synthetic data first.

~~~sh
python -m pytest --tier cpu tests/cpu/test_pr_night.py tests/cpu/test_pr_night_nano.py
~~~

Previously, the receipt reader compared the summary's wheel to itself. A matching receipt and summary could both name a different wheel. The worker now verifies the producer's pinned bundle before copying the validated summary bytes. The controller independently verifies each result against that bundle and expects one matching allocation header, start and completion. Keep the private bundles available through final reporting.

Slurm still controls launch via `afterok`. Reporting waits for verified parents, matching job IDs and byte-identical mounted summaries. A child cannot earn a pass from a missing or failed parent. The C4 finalists must also name the exact reference and graph summary digests in the runner's order. Check paired statistics, dispatch, hardware, route parity and rollback against the individual reports. A receipt checks consistency within a trusted private workspace. It cannot authenticate a fabricated workload or replace a review of the device evidence.

Controller checks cost zero GPU minutes. When idle, install or restore the controller, Nano planner and worker together. Before the next independently scheduled qualification, run `pr-night preview --nano`, compare the reviewed pins and dependencies and reconcile any outstanding jobs. Never retry just because reporting failed. Preserve incomplete evidence and inspect Slurm accounting privately.

## First use

Run `pr-night setup` in an interactive terminal. Enter the OpenAI API key and then a fine-grained GitHub token for this repository when prompted. Grant Contents and Pull requests read and write access for branch commits and PR comments. Use an expiring token, check the [GitHub permissions](https://docs.github.com/en/rest/authentication/permissions-required-for-fine-grained-personal-access-tokens) and limit the OpenAI project to the intended usage. Setup checks the GitHub identity and model catalogue. A successful check does not guarantee write permission, quota or inference.

The two credentials are separate plaintext files with mode 0600 under `~/.config/pr-night`. Rotate with `pr-night setup --replace openai` or `pr-night setup --replace github`. Never put keys in a goal, the checkout, a Slurm script or a command argument. The run passes only the OpenAI key to OpenCode. Job submission exports PATH and HOME. Apptainer runs offline with a private temporary workspace.

## Commands

~~~sh
pr-night list
pr-night preview --pr 7 --probe boundary
pr-night start --pr 7 --partition MI250 --no-repair --max-jobs 2 --goal "Check missing MI250 boundary parity. Report failures for desktop review. Stop when the probe passes."
pr-night status
pr-night stop
~~~

`list` and `preview` work before setup using the public repository owner's assignments. Preview checks out the current head and asks Slurm for a scheduling estimate. It makes no allocation, model request or GitHub write. Queue availability can change. Pick a current PR number and a probe that exists on its head.

When a draft mentions a sealed kit or checkpoint and also adds or updates
`scripts/mi210_nano_diagnostics.py`, the controller can review the independent
`graph` and `prefill` cases. It excludes generic GPU checks and keeps full-model
qualification blocked. Changes under `tests/model/` still block the whole draft.
For [#2](https://github.com/n1024829/vllm-mi250/pull/2), check the scope and
request up to two single-GPU jobs with a 15-minute limit each.

~~~sh
pr-night list --pr 2
pr-night start --pr 2 --no-repair --max-jobs 2 --attempts 2 \
  --goal "Run each missing synthetic Nano probe once, graph then prefill. Skip checkpoint work and report any failure."
~~~

For a whole queue, omit `--pr`. Add `--authored` to include your own unassigned drafts. A draft assigned only to another contributor stays outside your queue even if you authored it. Only same-repository, open drafts qualify. The worker reads the queue at launch and finishes after one pass or when a limit applies. A later assignment needs a new campaign. You can disconnect after the start message. A private tmux server on the same host runs the controller. Automatic recovery after a host restart is unsupported.

To repeat a specific check, give `start` both `--pr` and `--probe`. This schedules the selected check directly after verifying the draft and its allowed scope, even when earlier results exist. With `--no-repair` it stops after one attempt. For example, the first command below checks eligibility and the second submits a single independent Mini sampler job.

~~~sh
pr-night preview --pr 23 --probe sampler
pr-night start --pr 23 --probe sampler --no-repair --max-jobs 1
~~~

~~~sh
pr-night start --no-repair --max-jobs 8 --attempts 3 \
  --goal "Check my assigned drafts. Skip completed checks. Run relevant weight-free parity probes and report failures for desktop review."
~~~

The controller has no campaign or queue deadline. Omit the retired `--hours` option. A pending job can wait indefinitely. The per-job time limit starts at allocation. Use `pr-night stop` to cancel an active or pending job. The defaults are eight submissions and three attempts per PR. Each PR gets up to twelve OpenCode decisions, with no inference while waiting on Slurm. There is no dollar cap. Use `--no-repair` on login nodes to keep CPU builds and fixes on the desktop. The controller still records the planned check and full SHA in a PR comment before submitting.

## Automatic results

After each submission the controller updates its planning comment with a dated outcome for the tested SHA. It includes the requested partitions, GPU count, allocated partition from Slurm accounting when known, job ID, state, exit code and available SIF and wheel digests. A verified boundary pass records both request orders. The reviewer gets a list of matching passes from the account's controller comments on the current commit. Older evidence still needs review after code changes. Use explicit revalidation for a required rerun.

Failed jobs, cancellations and unverified attempts also update the comment. The controller publishes only selected fields. It keeps raw output, provider responses and skip decisions private. A failed GitHub update retries once on the same comment without resubmitting the job. If delivery remains uncertain, check `pr-night status` and compare the comment with the attempt's private `github-result.json` before updating it manually. A hard process or host failure can still interrupt reporting.

## Checks and repairs

Slurm receives one job for one node. With [multiple eligible partitions](https://slurm.schedmd.com/sbatch.html#OPT_partition), the scheduler selects the earliest start subject to site priorities. Both MI210 nodes share the partition name `MI210`. Use `--partition MI210` or `--partition MI250` on preview or start to pin hardware. Each MI250 GCD counts as one GPU. The worker checks the exact visible device count and gfx90a on every device before running the probe.

| Probe | Eligible partitions | GPUs | Maximum minutes | Scope |
| --- | --- | ---: | ---: | --- |
| boundary | MI210, MI250 | 1 | 15 | Nano 256/257-key peer isolation |
| graph | MI210, MI250 | 1 | 15 | Nano synthetic graph check |
| prefill | MI210, MI250 | 1 | 15 | Nano synthetic prefill check |
| device | MI210, MI250 | 1 | 15 | Device arithmetic and plugin smoke |
| gpu | MI210 | 1 | 45 | GPU tier including MI210 registration |
| tp2 | MI210, MI250 | 2 | 15 | Mini selected-TP generation with dummy weights |
| sampler | MI210, MI250 | 1 | 15 | Mini sampling law, draft math and paged attention, plus registration on MI210 |

Use `tp2` for changes affecting Mini tensor-parallel generation or communication. It runs only the test that passes `--tp 2` to the engine. It establishes generation on two ranks and makes no parity claim. The sampler prerequisite is available on drafts changing the Mini sampler driver. It cannot qualify live sampling. Serving, checkpoint runs and timing require separate jobs. A pass requires successful Slurm accounting in an eligible partition and matching worker markers in order. See the [qualification guide](../research/2026-12-22-qualification-inputs.md).

Login commands inherit one allowed logical CPU at low priority. The repair worker checks affinity outside and inside Apptainer and sets build and numerical library parallelism to one. One validation attempt per draft has a ten-minute wall limit. Each side of the unique replacement is limited to 12 lines and 1,000 characters. A published fix is retried on the original partition. To disable repairs for all campaigns create the empty marker `~/.local/share/pr-night/gpu-only`. For a single campaign pass `--no-repair`. A GPU job builds its own wheel inside its allocation.

OpenCode receives the goal, PR text, selected public code, comments, previous decisions and filtered output excerpts. Keep private information out of those inputs. Tool use is denied in the review session. The controller validates structured proposals. Only a failed job that reached the probe enables an edit to an existing changed Python implementation file. The controller runs Ruff, builds the wheel, runs all three CPU tiers and rechecks the assignment and head. GitHub accepts the commit only at the expected parent SHA. The controller fetches that published revision before retrying. Inspect any generated commit and evidence before approval. CPU tests alone cannot validate a model.

## Status and rollback

Reports and job outputs stay under `~/.local/share/pr-night` outside Git. `status` shows the latest report tail and active Slurm job. `stop` signals the worker to cancel its uniquely named job. The controller waits for the job to disappear from your queue before clearing the active record. If cancellation, submission identity or queue visibility is uncertain it keeps the record and blocks a new launch. Verify with `squeue --me` and `sacct`. See the [rehearsal and recovery checks](../research/2026-12-22-pr-night-controller.md). On abnormal termination, check the recorded job ID and name before cancelling it. A missing finish record or unresolved active job blocks a new launch. Preserve the old campaign directory and move its `last.json` pointer aside only after checking that the worker has exited and no job remains. Revert an unwanted repair with a new reviewed commit on the draft branch.

## Deployment

The controller host needs Linux Python 3.10 or newer, tmux, Git, Slurm clients and OpenCode 2.6.7 for Astra reviews. The job environment uses the project's pinned Python from the runtime image. Install [the controller](../../scripts/pr_night.py), [the Nano planner](../../scripts/pr_night_nano.py) and [the worker](../../scripts/pr_night_job.sh) together in the private data directory and link the executable controller as `~/.local/bin/pr-night`. Put Apptainer on the controller and compute PATH. The shared private data directory needs these inputs.

- `image` contains the exact `stock_image` string in [the runtime lock](../../src/vllm_cdna2/data/runtime.lock.json).
- `runtime.sif` is the Apptainer conversion of that stock image. Create `runtime.sha256` with `sha256sum runtime.sif > runtime.sha256` in the same directory. The worker builds the PR wheel offline inside that runtime.
- `wheels/` contains the compatible offline test wheels for pytest, jsonschema, their dependencies and the pinned Ruff. Use only trusted wheels.
- An optional `fuse/bin/squashfuse` launcher lets Apptainer mount the SIF when the site has no global helper.

Rollback the tool by stopping the campaign, confirming allocation release and removing the launcher from PATH. Revoke unused tokens. Existing serving deployments and the normal project checkout are independent of the controller.
