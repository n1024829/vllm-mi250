# Mini paired controls on CPU · 28 December 2026

[Protocol frozen before evaluation](https://github.com/n1024829/vllm-mi250/issues/137#issuecomment-8143679873).
Base e317681, code 9def79e, Python 3.12.16, NumPy 2.5.5, CPU PyTorch 2.16.0.
The Mini lock is thinkingmachines/Inkling-2-Mini at
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, including tokenizer and original
mtp.safetensors, BF16 KV, TP1. No checkpoint loaded. #105 and #133 provide
the paired design only. Main has no shared distribution evaluator.
Use an editable draft/test install and run from the repository root.

~~~sh
python -m scripts.mini_quality
python -m pytest --tier draft_cpu tests/draft_cpu/test_mini_quality.py tests/draft_cpu/test_mini_drift.py tests/draft_cpu/test_mini_untuned.py
python -m scripts.mini_quality --fault split
python -m scripts.mini_quality --fault tile
python -m scripts.mini_quality --fault history
python -m scripts.mini_quality --fault stale
python -m scripts.mini_quality
~~~

Expect exit 1 for each injected fault. The tests rebuild a fresh control after each.
Optionally add `--trace <private-record>` to apply the existing 16-decision
`parity_check.scores` unchanged (IDs 2..129, identical stream, every winner,
finite absolute teacher gap strictly below 0.02 nat). No private record supplied.
The [original failures and device rollback](2026-12-22-mini-untuned-resolution.md)
remain authoritative. No synthetic result overrides an exact failure.

## mini-cpu-v1

For prose copy, code mirror, modular reasoning, retrieval, edit and warm
continuation in that order, number slices i=1..6. PCG64 seeds 10000i+[0,7]
calibrate clean repeats. Seeds 10000i+[1000,1031] are held out.
Use one 73-symbol prompt at a time, 32 teacher positions, full 29-way
toy vocabulary and one paired EOS-terminated answer. `compare(Pair)`
also accepts private full-vocabulary logit chunks with identical prefix and
chosen IDs, supplied by the caller. Keep the same vocabulary order and mask
outside-vocabulary padding identically before comparison. Never pool chunks
as independent prompts. `evaluate` enforces the reduced seed inventory only.

Require two independent clean generations per calibration seed. The initial
run used one clean pair per seed plus repeated suite runs. The reviewed
fixture now regenerates both sides on every calibration pass. Incomplete, duplicate, unstable or reordered inputs
are inconclusive. Per slice require mean KL(ref || candidate) <= 1e-5 nat,
mean top-five loss <= 0.01, upper empirical p99 absolute chosen gap <= 0.005
nat, exp(mean paired NLL difference) - 1 <= 0.001 and zero exact failures.
Any top-one flip fails the strict check, including a near tie. Count
flips with reference margin >= 0.1 nat separately. A named divergence
without a corresponding logit or token change fails as unexplained.
Report standard errors across 32 prompt means, maxima and first differences.
Zero events in 32 prompts still allow about 8.9% at the one-sided 95% binomial
upper bound. Inspect outliers individually. Never fit limits to the candidate.

| CPU control | First changed position (one-based) | Largest absolute chosen gap, nat | Failed slices |
| --- | ---: | ---: | ---: |
| Initial and restored | none | 0 | 0/6 |
| Local maximum before BF16 probability rounding | 2 | 1.255787 | 6/6 |
| Query boundary admits a future key | 17 | 0.102919 | 6/6 |
| Last convolution lag repeated | 6 | 3.765496 | 6/6 |
| Stale refill and rejected suffix | 1 | 0.999237 | 6/6 |

These are injected faults. The split readout amplifies the scalar drift by
4096 for sensitivity. The boundary fault tests masking, not actual tile
arithmetic. Stage names identify the injection, first logits and output
positions are measured, zero-based in JSON. All 6,144 held-out clean positions
and 192 paired answers matched, with zero KL, top-five loss, gap and prompt
standard errors. The greedy recovery stub exercises a forced rejection in
a seven-slot trace. It supplies no model proposals or sampling evidence.

## Unresolved device evidence

Model verdict **inconclusive**. No MI210 or other GPU was used. Every
real-model check below still needs MI210 evidence. Before any finalist, independently seal the
real prompt/token manifests, reference build, model hashes, disjoint controls
and held-out data, by workload, concurrency and context length. Predeclare
model-specific bounds from clean repeats, sample sizes, blind grading,
tails and prompt uncertainty before collecting candidate outputs. Require
thousands of teacher positions, paired natural completions, long retrieval,
edits, warm turns, cancellation/refill and recurrent state through first decode.
Check dispatch, route ties, masks, exact same-mode replay, target-only versus
official DSpark and real rejection probabilities where applicable. Follow
[ADR 0002](../decisions/0002-numerical-qualification.md) before timing.
Rollback removes these offline scripts/tests and restores the reference process.
