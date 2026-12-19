# Nano layer zero · JSON input 2061

The [later MI210 study](ORDERED-MI210.md) passed the short decision checks. This page records the earlier CPU investigation.

**CPU result, 19 December 2026.** Changing how the reciprocal square root rounds in the attention input RMS normalisation reproduced the archived MI210 residual for the third JSON input. The next input still differed. We have a testable explanation for one layer-zero discrepancy. This test alone could neither explain the eighth generated JSON token nor qualify the model. No GPU ran in this study.

## What changed

The six input IDs were `1, 3745, 2061, 1557, 1418, 1077`. The first four are the prompt. The last two are teacher-forced from the frozen CPU history and match both device runs. One-based input positions include BOS. Channels are zero-based.

The [serial adapter](cdna2_nano/model.py) keeps the last three **raw** Q/K/V projection rows in its convolution history. In the archived ordered projection run, the history after inputs 4 and 5 differed from CPU and matched after input 6. Input 3 is the row that drops out between the last two snapshots. The residual fingerprints also first differed on input 3. The saved memory fingerprints cover complete decisions, so they cannot identify the first differing internal state during prefill.

We replayed the real block on the pinned PyTorch 2.13.0 ROCm OpenBLAS CPU build with one thread. The native serial replay first reproduced the original CPU residual, history and memory fingerprints at all three decisions. We then applied each arithmetic variant uniformly. No token or channel exceptions were used.

| Calculation at channel 827 | Native CPU | Direct reciprocal square root |
|---|---:|---:|
| FP32 mean square plus epsilon | 0.000016033049178076908 | Same |
| FP32 reciprocal RMS | 249.7421875 | 249.74220275878906 |
| Before BF16 cast | −0.0535888597369194 | −0.0535888671875 |
| After BF16 cast | −0.053466796875 | −0.0537109375 |

The direct variant evaluates the reciprocal square root in FP64 and rounds it to FP32. Its product lands on the BF16 midpoint. The split variant rounds the square root to FP32 before taking the reciprocal and rounding again. Split reproduced all 65 native CPU factors for the five frozen histories. Direct changed 19 factors. Just **one of 199,680 BF16 inputs** changed, at token 2061. Only the attention input normalisation was varied. The other 59 rows outside the six-row replay were checked through that normalisation only.

| Result versus native at input 3 | CPU reference projection order | Widened projections |
|---|---:|---:|
| Changed Q / K / V projection values | 11 / 22 / 15 | 12 / 22 / 15 |
| Changed FP32 recurrent memory entries | 24,085 | 24,085 |
| Maximum absolute memory change | 0.00009403 | 0.00009403 |
| Changed BF16 residual entries | 171 | 172 |

Compare each CPU variant to the archived device run with the corresponding projections. Both comparisons gave the same pattern.

| Layer-zero fingerprints matching MI210 | Native or split | Direct |
|---|---|---|
| History after inputs 4, 5, 6 | 6 | 4, 5, 6 |
| Residual by input | 1, 2 | 1, 2, 3, 6 |
| FP32 memory after inputs 4, 5, 6 | None | None |

These are exact fingerprint matches. They establish sufficiency in this replay. The archive contains no device measurement of the RMS factor. A reduction difference, another rounding point or a different upstream operation could produce the same BF16 row. The direct variant moves the CPU toward the failed device trace. Keep it diagnostic.

## Reproduce on CPU

Use the [pinned CPU environment](README.md#replaying-the-original-cpu-arithmetic) and the private inputs below. The launcher hides devices and checks the CPU libraries. Supply the original verified NTFS identity receipt only on the same WSL mount. Omit `--ntfs` for a fresh full checkpoint hash check. Use new output directories.

~~~bash
set -euo pipefail
runtime=$(cat runs/nano-cpu19/work.txt)
model=staging/mistral5/nano/cpu-734979ee
plan=runs/overnight1218/kit/nano-plan.json
out=runs/nano2061/new-control
bash nano/guest_cpu.sh runs/nano-cpu19 "$runtime" --layer0 prepare \
  "$model" "$plan" runs/nano-cpu19/guest "$out" \
  --ntfs runs/nano-cpu19/verified.json \
  --ordered runs/recheck19nano/data/n-order/run/ordered \
  --precise runs/recheck19/data/diag2/run/precise
digest=$(sha256sum "$out/summary.json" | cut -d' ' -f1)
bash nano/guest_cpu.sh runs/nano-cpu19 "$runtime" --layer0 rehearse \
  "$model" "$plan" "$out" "$out-rehearsal" --sha256 "$digest"
~~~

For checkpoint-free controls use CPU PyTorch, NumPy, safetensors and pytest. The [exact fixture](gdp_probe.py) checks decay and each ordered prefix against dyadic values. Reversing the updates or applying them simultaneously changes the answer. A separate nonzero decay case on device measures rounding.

~~~bash
export PYTHONPATH=.:nano:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q nano/tests/test_layer0.py
python -B nano/gdp_probe.py runs/fresh-gdp-check.json
~~~

## Smallest next device check

Only during a separately authorised session, use one visible gfx90a die, the pinned offline image with ROCm Triton 3.8, the verified retained checkpoint and a fresh writable results directory. Use the private kit and digests or a matching source tree and control. Keep the kit private. It contains intermediate tensors. The probe reads 17 layer-zero tensors and six embedding rows, verifies their fingerprints and never starts vLLM. Use the normal host admission, supervision and shutdown reserve.

From a verified kit extraction inside the offline container, with the read-only model at `/model`, the control digest from the trusted desktop receipt in `CONTROL_SHA256` and the output mount at `/results`, the future command is

~~~bash
set -euo pipefail
sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=.:nano:scripts HF_HUB_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 300 python -B nano/layer0_study.py device /model plan.json control \
  /results/layer0 --sha256 "$CONTROL_SHA256"
~~~

1. Check `fixture.json` first. A wrong exact state stops the probe. The separate readout and nonzero decay comparisons are diagnostic.
2. For each projection, check `native.archive_matches` before attributing the historical difference to this replay. Read `native.changes[2]` for token 2061. Compare the mixed residual, mean square, denominator, factor, pre-cast product and BF16 input in that order. A missing key in a completed changes map means bitwise equality.
3. Check `fixed_stages[2]` for the factor calculated on the exact CPU denominator. If only the factor differs and `split` restores the input and projections, investigate the reciprocal square root. If the denominator differs first, isolate the reduction. Check `fixed_x` for projection agreement with the CPU input supplied. Its earlier RMS fields still describe the native calculation.
4. Inspect `fixed_recurrence` independently. Every row starts with the CPU state and identical post-activation operands. Compare decay alone, then one, two and three updates and the BF16 readout. Check inputs 4 and 5 even if input 3 is resolved. A changed memory hash alone gives no error size.

No probe output can admit MTP or replace the frozen scores. Retain the original 0.10 nat limit, exact tokens and stops, two clean passes and the rollback check.
