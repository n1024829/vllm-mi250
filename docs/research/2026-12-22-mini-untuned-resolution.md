# M1.1 · Mini untuned drift resolution, 22 December 2026

The [diagnostic](2026-12-22-mini-untuned.md) isolated two causes of the reproduced
untuned drift. The stock reader split target decode into physical programs that
normalised against local maxima and rounded BF16 probability weights before the
value product, changing layer 0 at decision 2. Forcing the unsplit reader cleared
decision 2, but singleton decode still used a 16-row query tile while teacher
prefill used 128 rows; that arithmetic difference propagated through the layer 5
convolution history and left decision 6 above the 0.02 nat limit.

## Resolution

The `untuned` target reader now uses the prefill path for decode with one fixed
128-row target query tile, matching teacher prefill geometry for both singleton
decode and longer prefills. The stock split planner and size-dependent draft
block geometry remain available for DSpark block attention, so draft behaviour
is unchanged. The default parity reader and its profile selection are unchanged.

This removes both isolated mechanisms without changing the stock arithmetic:
- target decode no longer uses split-KV local maxima and separate BF16 rounding;
- singleton target decode uses the same query-tile rows as teacher prefill, so
  layer 5 convolution history receives identical inputs.

## Scope and rollback

Only `VLLM_CDNA2_PROFILE=untuned` target attention changes. No checkpoint, lock,
serving default or schedule changes. Roll back by reverting the reader dispatch
and query-tile change and restarting on the previous pinned wheel. Recheck the
default control before any further measurement.

## CPU checks

The draft CPU contract `tests/draft_cpu/test_mini_untuned.py` verifies target
decode selects the unsplit path, draft planning is preserved, and both singleton
and teacher launches use a 128-row tile. Existing drift contracts remain on the
branch. Full lint, CPU, draft CPU, wheel and runtime CPU checks must be repeated
on the tested commit.

## Device qualification on one MI210 gfx90a die · 23 December 2026

Slurm job `11920` ran the parity check on one gfx90a die of `electra025` (AMD
Instinct MI210, 104 CUs, 64 GiB visible memory; Python 3.14.10, PyTorch
2.13.0+rocm10.1.0, HIP 7.16.26385, vLLM 0.35.0) in 8m53s. The SIF was built
from branch commit `439c22d12c693462cf0b9dbf05df6f111ec6c27e`
(`vllm-cdna2-0.2.0.sif` SHA-256
`848cf45f7e20363e4809a7fdf942480ba5ea637713050eaeeca134729c512c15`;
image-built wheel SHA-256
`95e184aa01d99efcbd907d6ce7691e746e8c05926459ea332605762d10bc2219`;
installed site hash
`13f3a8f3ee113ba7d228a57b8a5722fb832861e679987ca000d15b1d25e1c46e`).
The MI250 partition was occupied by an unrelated six-hour job throughout this
run, so no MI250 result is claimed. MI210 qualification is accepted for merge;
the MI250 repeat is deferred to [M1.7](../../ROADMAP.md). Raw logs, tensors
and JSON remain outside Git at `runs/pr8/evidence/job-11920/`.

The four fresh TP1 eager workers ran default → untuned → untuned → default on
fixed prompt IDs 2 through 129. Both profiles matched every stream, generated
the same token IDs (`d2b256136093bf6c6e87ddc0e6cd4ca16e880dccc2514d630d49715e82608465`)
and matched all 16 teacher winners with finite gaps below 0.02 nat. Every one
of the 288 layer records and all computational fields in the 32 detail records
matched exactly; only the non-computational slot metadata differed. All lag
history cache and replay misses were zero.

| Profile (both orders) | Max gap (nats) | Target splits at layer 0 / 5 | Stable/control | Result |
|---|---:|---|---|---|
| default | 7.7486e-06 | 17 / 64 | Identical before and after untuned | Passed |
| untuned | 7.3761e-07 | 1 / 1 | Identical in both orders | Passed |

That untuned split count and fixed 128-row tile verify the new target path.
The initial wrapper run `11903` rejected the non-computational slot field;
`11905` then passed parity but had a smoke-log path typo. The clean rerun
`11920` passed parity and the weight-free GPU smoke. An earlier target-only and
DSpark job (`11908`, 23m12s) passed both eager and decode-graph paired checks
with `--proof-v2`: two prompts, five measured blocks plus three warmups each at
1024 input and 128 output tokens, both launch orders, greedy parity, rejection
recovery, isolation, counters and dispatch evidence all passed. Both modes
recorded 215 steps, 1,505 proposed and verified tokens, 1,065 accepted tokens
and acceptance positions 215/195/140/135/130/125/125. Its later fusion step
stopped before running because tokenization was called without a server.

Slurm job `11919` then ran the BF16 DSpark control and fusion A in both launch
orders on `electra025` in 10m53s. Each pair matched greedy streams, recovery,
isolation and all DSpark counters (order 0: 115 steps, 525 accepted, 805
proposed/verified; order 1: 100 steps, 540 accepted, 700 proposed/verified);
worker evidence recorded `mini_fusion=A`, `fusion_enabled=true` and
`dspark_fusion=A` only on the fusion arms. An earlier attempt (`11918`) on the
two-GPU `electra019` host was stopped by the one-die telemetry assertion and
is not used. Raw evidence for `11908`, `11919` and the superseded runs remains
under `runs/pr8/evidence/`.

The untuned fix is qualified on this MI210 die, and the default control is
unchanged after restoring it. In-process profile switching is the separate
R1.1 change and was not exercised or claimed here. The MI250 repeat was
unavailable and is deferred to [M1.7](../../ROADMAP.md); MI210 qualification
is accepted for merge. No serving default, checkpoint, lock or flag changed;
rollback is the previous pinned wheel and a fresh default worker.

## Integrated rerun · 23 December 2026

The [M1.1 launcher](../../scripts/mini-slurm.sh) tests the revised target
planner together with the call-time dispatch and profile-keyed linear settings
from [R1.1](https://github.com/n1024829/vllm-mi250/pull/1). The earlier MI210
jobs used fresh processes and cannot establish switching on this wheel.
The integrated run and review passed; the MI250 repeat is deferred to
[M1.7](../../ROADMAP.md).

Run from a clean checkout of the published PR 8 head on the AMD controller.
Use the existing pr-night runtime directory with its stock `image`,
`runtime.sif`, `runtime.sha256` and offline `wheels/`. Set `MINI_RUNTIME` to
override the default `$HOME/.local/share/pr-night`. Keep snapshots and run
directories on shared storage outside Git. Allow space for the runtime,
private traces and about 20.2 GB for a new snapshot.

If the locked publisher snapshot already exists, set `MINI_MODEL` to its
absolute directory. Set `MINI_MTP` only for a separate config and draft.
Otherwise the optional preparation command downloads the locked Mini and
DSpark files into a fresh directory under the runtime root. It verifies the
files before publishing the directory. Run it once on a transfer-capable
host with access to that storage.

~~~sh
bash scripts/mini-slurm.sh prepare
~~~

The following command verifies the PR revision, model hashes and runtime,
selects a single-GPU MI210 node for the HBM sampler, checks scheduling with
`sbatch --test-only`, then submits one job. Use `check` in place of
`submit` to stop before allocation. No API credentials are needed for the job.

~~~sh
bash scripts/mini-slurm.sh submit full
~~~

| Scope | Limit | Coverage |
|---|---:|---|
| switches | 20 min | No model files. Device smoke, attention tests, both in-process switch sequences and return to the starting profile. |
| target | 60 min | Adds both orders of the six eager traces and four fresh isolation workers. Set `MINI_PARTITION=MI250` for the optional MI250 repeat tracked as [M1.7](../../ROADMAP.md). |
| full | 110 min | Adds paired target and DSpark eager and graph runs with proof v2, then control and fusion A in both orders. |

Only the full run exercises the paired model workload. The shorter scopes
are independent checks. Scheduling, model startup time, HBM visibility and
real-device parity remain unverified until the run finishes.

The `unsplit` diagnostic now forces the **default** target through prefill.
Ordinary untuned already takes that path. For layers 0 and 5 check the actual
singleton launch separately from the logical tiles in the saved tensor.
Default uses multiple physical splits. Forced default uses one physical
split and retains the logical tiles. Untuned uses direct output buffers
with zero split programs and a single output per token. The draft planner
is unchanged. Historical traces use the old diagnostic and require their
original wheel.

Require all 16 winners and gaps strictly below 0.02 nat, matching streams,
stable layer comparisons, zero convolution cache and replay misses, passing
isolation and rejection recovery, correct dispatch and unchanged DSpark
counters across fusion arms. The last fusion run restores the control.
Roll back by discarding the isolated worker, clearing diagnostic and fusion
flags and restarting the default profile on the previous pinned wheel.

Verify Slurm state `COMPLETED` and exit `0:0`, the matching completion line
in `slurm.log` and `evidence/summary.json` in the printed private run directory.
Report the commit, job, wheel, runtime, GPU and per-order decode medians and
ranges in the PR. Keep raw evidence outside Git.

### Integrated target check · job 11996

The first integrated attempt, job `11995` at `29b5011`, passed profile
switching, drift and every individual isolation arm but failed the final
comparison. The script compared default and untuned continuations with the
0.10 nat same-arithmetic bound; those profiles legitimately use different
arithmetic and differed by up to 0.557 nat on chunk prompts while preserving
the same greedy tokens. Commit `7d4caa8` makes the comparison follow the
contract: each profile must repeat exactly across the two switch orders, and
default versus untuned must match prompt tokens and greedy token streams.

Job `11996` then passed the `target` scope at commit
`7d4caa882b59e4fdcb68816b0cdb7d6e93ea7509` on one MI210 gfx90a GCD of
`electra019` in 18m23s with exit `0:0` (wheel SHA-256
`511820f9b1ab33545a8f2898a91b1b867351a94d7a5f0cfb4354f5cfdbf07028`;
pinned runtime SIF `848cf45f…`; site hash
`6ceb17831c676459da587e124116d49ecf4c5f3e16e79f4486e487ce93cfa0fe`).

- Both in-process switch sequences returned to the starting profile.
- All six drift arms passed with the maximum teacher gaps unchanged: default
  and forced-default `7.7486e-06` nats, untuned `7.3761e-07` nats. Default
  layer 0/5 decode splits were 17/26 with 17/64 logical tiles; untuned used
  zero split programs and one tile; forced default used one physical split
  with the default logical tiles.
- The four fresh isolation arms completed with no failures. Default repeated
  exactly across orders, untuned repeated exactly across orders, and both
  profiles produced the same greedy token stream on all ten probes.
- Raw evidence remains outside Git under
  `runs/pr8/evidence/integrated-target-11996/`.

A repeat on the tree rebased onto merged #1/#9, job `11999` at
`aca583f13234693240705fcf148154109065e796`, passed the same `target` scope
on MI210 in 19m37s with wheel
`622ce68d30b17f4efcbe6c34e3bb9a85ebba81fe40b81fce5c231e17c3d8f76f`, the
same gaps and split counts, and bit-identical per-profile repeats (raw
evidence under `runs/pr8/evidence/integrated-target-11999/`). The follow-up
commit `f6036f0` tightens the repeat comparison to exact log probabilities
and updates the R1.1 offline launch-geometry expectation for the fixed
128-row target.

### Integrated full check · job 12000

Job `12000` passed the complete `full` scope at head
`a0f109729e902bd30f87b719e6c1b947722030df` on one MI210 gfx90a GCD of
`electra025` in 49m06s with exit `0:0` (wheel SHA-256
`e37ee7929184958c687496030a939219bfadfd2c3d9aac4c3b56218820a68b90`,
pinned runtime SIF `848cf45f…`, site hash
`2eb225eeea596061955428f91d71b46d5097b87cf0634c09afb766762dc73576`).
Raw evidence remains outside Git under
`runs/pr8/evidence/integrated-full-12000/`.

- Both switch sequences, all six drift arms and the four fresh isolation
  workers passed with the same gaps and split counts recorded above.
- Paired target and DSpark eager and decode-graph runs matched greedy parity,
  rejection recovery, counters, isolation and proof v2 in both orders. Median
  decode tokens/s: eager none `8.67`/`9.17`, DSpark `42.63`/`50.44`; decode
  graph none `35.21`/`35.23`, DSpark `104.45`/`119.11`.
- Fusion control/A matched outputs and counters in both orders. Median C1
  decode was slower with A in both orders (`46.09` vs `43.83` and `56.65` vs
  `49.75` tokens/s), so fusion remains off and no default changes.
- MI210 qualification is complete and accepted for M1.1; no GPU work remains
  for merge. The MI250 target repeat was deferred to
  [M1.7](../../ROADMAP.md) and its queued job cancelled while that partition
  is unavailable.
