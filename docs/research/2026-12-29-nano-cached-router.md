# Cached vocabulary projection with the ordered Nano router graph

29 December 2026 · [Issue #252](https://github.com/n1024829/vllm-mi250/issues/252)

[Job 12680](2026-12-28-nano-fused-vocabulary.md) measured a 9.94–10.76%
decode increase in a private integration. The extra FP32 weight used
3 GiB. Main at `8ef0b57` still rejected that combination after the
router landed. This comparison tests a wheel built directly from
[1b08e61](https://github.com/n1024829/vllm-mi250/commit/1b08e61)
with the existing selectors. The cost of the cache matters on one
MI210, particularly with larger prefill or concurrent working sets.

## Reproduction

Use the locked Nano checkpoint and Tekken tokenizer on one MI210,
TP1, BF16, one active target request, context limit 4,096, two
scheduler slots and a 512-token chunk. Disable prefix reuse,
speculation, KV transfer and worker multiprocessing. Keep the
scalar index and leave the separate prefill kernel override unset.
The constructor must report that override as off in both arms.
Keep the original eager prompt path in both arms. Exclude the
separate cold prompt experiments from this comparison.

Use the Nano 4K profile with these switches in all four workers.

```sh
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_CONV_SILU=1
export VLLM_CDNA2_NANO_GATED_RMS=1
export VLLM_CDNA2_NANO_FUSED_ROUTER=1
```

Set `VLLM_CDNA2_NANO_VOCAB_HEAD=off` for C. This keeps 64
projections of 4,096 vocabulary rows. Use `cached_fp32` for D.
D retains the publisher BF16 weight, derives a nonpersistent FP32
copy and projects all 262,144 rows in one call. The arithmetic
and defaults are unchanged. Revert to C in a new worker to release
the cached weight.

Follow [#104](https://github.com/n1024829/vllm-mi250/issues/104)
with fresh C1, D1, D2, C2 workers. Apply the
[initialization control](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8183498893)
to every arm. Select the lower pair of four allocated cores before
Torch import, check all thread masks at load, restore the grant
and use the same pair for inference. Restore the original affinity
on exit. Each worker warms the cleared six-token English request
once, times three more, then repeats with the seven-token code
request. Use natural EOS with a 64-token cap.

Retain only with at least 3% faster median steady decode and
disjoint ranges on both prompts in both orders. Allow at most
5% longer median TTFT or total time, 3.25 GiB extra peak allocation
and require at least 2 GiB free after warm-up and measurement.
Compare only within this job. The earlier profile used different
worker placement.

## Results

The table gives medians and min–max of three trials. Input rate
divides prompt length by time to first token (TTFT). Decode uses
the 63 subsequent decisions divided by elapsed time after the
first token. Peak and minimum free memory are per worker.

| Arm | Prompt | TTFT ms | Input tokens/s | Decode tokens/s | Elapsed s | Peak bytes | Min free bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | English | 703.0 (702.5–703.1) | 8.54 (8.53–8.54) | 17.581 (17.579–17.584) | 4.286 (4.286–4.286) | 57,302,535,680 | 5,035,261,952 |
| C1 | Code | 806.6 (806.2–807.7) | 8.68 (8.67–8.68) | 17.576 (17.571–17.580) | 4.391 (4.390–4.393) | 57,302,535,680 | 5,035,261,952 |
| D1 | English | 683.7 (683.3–683.9) | 8.78 (8.77–8.78) | 19.471 (19.470–19.475) | 3.919 (3.919–3.919) | 60,523,028,480 | 4,613,734,400 |
| D1 | Code | 786.6 (785.6–786.7) | 8.90 (8.90–8.91) | 19.475 (19.473–19.477) | 4.021 (4.021–4.022) | 60,523,028,480 | 4,613,734,400 |
| D2 | English | 684.0 (683.9–685.5) | 8.77 (8.75–8.77) | 19.445 (19.444–19.447) | 3.924 (3.923–3.926) | 60,523,028,480 | 4,613,734,400 |
| D2 | Code | 787.5 (787.1–787.9) | 8.89 (8.88–8.89) | 19.445 (19.444–19.446) | 4.027 (4.027–4.028) | 60,523,028,480 | 4,613,734,400 |
| C2 | English | 691.7 (691.2–691.9) | 8.67 (8.67–8.68) | 17.731 (17.730–17.737) | 4.244 (4.244–4.245) | 57,302,535,680 | 5,035,261,952 |
| C2 | Code | 795.2 (794.3–795.8) | 8.80 (8.80–8.81) | 17.734 (17.731–17.736) | 4.347 (4.347–4.349) | 57,302,535,680 | 5,035,261,952 |

| Order | Prompt | TTFT change | Decode ranges separated | Decode change | Elapsed change | Peak change (B) | Decision |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| C1 then D1 | English | -2.73% | yes | +10.75% | -8.57% | 3,220,492,800 | pass |
| C1 then D1 | Code | -2.48% | yes | +10.80% | -8.42% | 3,220,492,800 | pass |
| D2 then C2 | English | -1.11% | yes | +9.66% | -7.55% | 3,220,492,800 | pass |
| D2 then C2 | Code | -0.96% | yes | +9.64% | -7.36% | 3,220,492,800 | pass |

**Retain D as an opt-in for this profile.** The cached head improved
median steady decode by 9.64–10.80% and reduced total request
time by 7.36–8.57%. The decode ranges separated in every
comparison. The single 3 GiB cache increased peak allocation by
3,220,492,800 bytes in each order. The lowest
free-memory reading was 4.30 GiB. Keep C for the smaller memory
footprint. No candidate median reached the 20 tokens/s baseline.

The original combination failed the constructor guard on main.
The change admits only the measured conjunction of cache, router
and both graph fusions on the two-slot 4K profile. The implicit
prefill kernel stays off. Explicit isolated QKV prefill, speculative
execution, prefix caching, KV transfer and C4 remain excluded.

## Correctness and recovery

Before the measurements each arm checked the constructor, five
short controls and a cleared English refill. A separate two-input
parity pass checked every chosen ID, score, top two and stop. All
63 decode steps per prompt matched the original residual, recurrent,
sparse selection and attention histories. Routes matched, with ten
distinct experts per routed layer. The same chosen-score limit
against the independent reference applied in all four workers.
The state and history digests matched the earlier controls
`d9f9c1d6cca45d40bdab32c481de4e2d5d6a64a95cf283a7eccbe67c286ca2b4`
and `a253105741a059e51d29c638c719093cdae880c314a7db9ce70c1459754f5a0d`.

D checked every FP32 word against the BF16 weight converted to FP32
in 4,096-row slices. The single cache appeared once in the buffers
and stayed out of the state dictionary. C had no cache. The inspected
head made 64 linear calls in C and one in D at both warm-up and
capture. Pointer, version, storage and data checks passed before
and after timing.

The timing graph was rebuilt after parity. Its body and head each
replayed 503 times. The per-step dispatch included 32 convolution,
32 gated RMS and 28 router fusions. Every measured request matched
its parity pass. C2 repeated the lower-memory configuration in a
fresh process, with no cache and the same peak as C1. The memory
columns use peak allocation after the reset and the minimum of four
free-memory readings, after each warm-up and each group of trials.
Free device memory includes allocator effects. The peak and free
deltas measure different quantities.

Slurm job 12849 ran on one MI210 without visible same-host overlap.
All 37 threads matched the selected pair at each initialization.
34 draft CPU and 72 runtime CPU checks passed inside the allocation.
The runtime image SHA-256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The installed wheel SHA-256 was
`cbdadec81caca6180c0012f9dd4a9a5d664a7c93f8e48c49f827c91cf644949e`.

This one-request diagnostic leaves longer contexts, C4 scheduling,
native MTP and the #105 quality study separate. It does not qualify
a production preset.
