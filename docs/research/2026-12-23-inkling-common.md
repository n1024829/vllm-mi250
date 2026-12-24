# R1.5 · Shared Inkling conversion and Mini dispatch · 23 December 2026

**Draft, awaiting device parity.** The [M1.1 result](2026-12-22-mini-untuned-resolution.md)
from MI210 job 12000 predates this change. It establishes the comparison
point for Mini. The new wheel still needs its own evidence.

The shared expert forward accepts an optional implementation supplied by
the model. Mini reads the existing fusion flags at target construction,
checks tensor, pipeline and expert parallelism and loads its implementation
only for enabled single-rank arms.
Disabled or incompatible shapes still use the unfused forward. Keep the
same profile and flags for the lifetime of each worker. The A kernel keeps
the name `_mini_prepare` used by the separate [M1.6 profiler](https://github.com/n1024829/vllm-mi250/pull/24).
No timing or qualification result transfers across draft heads.

Following [ADR 0001](../decisions/0001-preserve-publisher-precision.md),
[the common helper](../../src/vllm_cdna2/kernels/common/inkling.py) retains
the published formats, the FP64 intermediate in NV division, signed zeros,
round-to-nearest ties, adjacent-pair error reduction and the BF16 boundary
after gating. Against main `a6161d9`, Python syntax trees matched for all
three copies of the finite NVFP4/MXFP8 branch, the two gating functions
after renaming, both decoders, both rounders, division, `_grouped_mm` and
`project`. Masked stores, row rejection and Small rank ownership stay in
their respective entry points. Packing, W1/W2 schedules and defaults stay
unchanged.

## Reproduce the numerical checks

With the candidate installed, run the focused CPU checks below. The last
command requires the pinned Linux runtime with the GPU hidden.

~~~sh
python -m pytest -q --tier cpu tests/cpu/test_mini_dspark_fusion.py tests/cpu/test_mini_qualification.py tests/cpu/test_verifier.py
python -m pytest -q --tier draft_cpu tests/draft_cpu/test_inkling_common.py tests/draft_cpu/test_runtime_launch.py tests/draft_cpu/test_small_fusion.py
python -m pytest -q --tier runtime_cpu tests/runtime_cpu/test_compiler.py
~~~

The desktop checks passed for 64 CPU and 24 draft CPU cases with Bash available. The array
emulation compares all FP4 and FP8 codes, ties and adjacent FP32 values,
seeded and adversarial BF16 rows against independent scalar references.
The gate table covers all 65,536 bit patterns. Device lowering, actual
dispatch, memory and end-to-end parity remain open.

## Hardware gate

Use a clean checkout of the published draft SHA. Set `MINI_RUNTIME` to the
private pr-night runtime root with the locked stock SIF, its digest, image
identity and offline pytest wheels as in [M1.1](2026-12-22-mini-untuned-resolution.md).
Set `R15_PR` to this draft's numeric PR number. The [launcher](../../scripts/mini-slurm.sh)
compares the local SHA to that PR head and rechecks the head after staging.
Omitting `MINI_PR` selects #8. The submitted worker and source archive come
from the same commit. The worker builds the candidate wheel and preserves
scheduler visibility.

~~~sh
export MINI_PR="${R15_PR:?set R15_PR to the published draft number}" MINI_PARTITION=MI210
bash scripts/mini-slurm.sh check quantize
bash scripts/mini-slurm.sh submit quantize
~~~

Allow 20 minutes on one gfx90a die without weights. Require all selected
tests to pass, including production-width projections, nonfinite rejection,
determinism, bitwise Mini A and Small preparation versus unfused output,
NV row maxima, untouched remote and padded rows, Mini activation and B
reduction. Small coverage here is operator-level only. A separate MI250
operator repeat can use `MINI_PARTITION=MI250` with the same 20-minute cap.

Proceed only after checking Slurm completion, zero exit and the matching
`R1.5 completed quantize` marker. Set `MINI_MODEL` to the existing locked
Mini snapshot and `MINI_MTP` to its verified DSpark directory if separate.
Allow 110 more minutes on a single-GPU MI210 node with index 0 for telemetry.

~~~sh
export MINI_PARTITION=MI210
bash scripts/mini-slurm.sh check full
bash scripts/mini-slurm.sh submit full
~~~

Require the full M1.1 checks with both switch orders, all 16 teacher
winners and finite gaps strictly below 0.02 nat, stable layers, no cache
or replay misses, clean isolation, matching streams, rejection recovery,
proof v2 and matching control/A counters in both orders. Check the job
state, completion marker and private summary against the SHA and runtime.
Verify dispatch before interpreting timings. Worker flags alone cannot
prove a kernel ran. Retain separate trace evidence for `_mini_prepare`
on A and its absence on control before claiming fusion performance.
Report wheel and SIF hashes, GPU, settings, per-order medians and ranges,
and sampled memory. Keep raw evidence private. Full Mini coverage does
not qualify Small TP8, Mini B serving or a multi-client performance claim.

On mismatch, incomplete evidence or device failure, withhold qualification.
Cancel any stuck job and verify release. Discard the isolated worker, unset
`VLLM_CDNA2_FUSION` and `VLLM_CDNA2_DSPARK_FUSION`, restart the previous
pinned wheel with the default profile and repeat the control.
