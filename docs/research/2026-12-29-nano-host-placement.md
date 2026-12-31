# Nano first-token latency on the ordered 4K graph

29 December 2026 · [Issue #73](https://github.com/n1024829/vllm-mi250/issues/73)

**Hold the inference thread on the same pair of cores for matched
diagnostics on this host.** With helper masks unchanged, job 12770
found a reproducible 18.90–19.22% difference in TTFT between two
pairs. Steady decode changed by less than 0.14%. These results
apply to the specific placement test below.

## Helper separation

**Reject separating helpers from the inference thread.** In MI210 job
12763, median time to first token (TTFT) changed by −0.21% to +0.29%
across eight paired comparisons. None met the 3% reduction requirement.
The second sequence was about 10% slower in *both* modes on the same
worker. The experiment changed both prompt order and which CPU pair
the inference thread could use. It did not record the CPU actually
used during unrestricted requests.

### Design and controls

Job 12750 stopped at the initial topology check. The four granted
logical CPUs did not form two complete sibling pairs. No placement
change or timing took place. Slurm reported one thread per core.

[Follow-up protocol](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8174080514).
Job 12763 ran for 12m52s on one MI210 without visible allocation
overlap. Use `8d898a72c6314ee6f2eda6e649a8acd986552917`, runtime
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `e7d97fd26d8b3ebed82a5b036ab17de7b0b431228a7cd357fa80eb406a1bbefa`.
Use the locked Nano checkpoint, TP1, single slot, 4K graph, scalar
index and 512-token chunk limit. Keep optimized prefill, fusions,
prefix reuse, MTP and the proposed metadata cache off. This is the
original #73 control graph. It predates the newer 4K serving work.

Require four separate physical cores with disjoint sibling sets.
In A keep the original affinity. In B split the four allocated CPUs
by sorted logical number into two groups of two. In sequence one
the inference thread uses the first pair and its helpers use the
second. In sequence two swap the roles. Restrict only the worker's
own threads within the Slurm grant. Check all 37 masks before and
after requests. Restore every original mask on leaving a period.

Use one held graph. Run ABBA with English first and BAAB with code
first. Compare adjacent periods. In each period alternate the two
inputs, warming once each and then measuring three requests per input.
Clear model state before each request. Require both graph parts to
replay 63 times for 64 forced outputs. Check all five original short
controls, token IDs, scores, top two, finishes, graph identity and
final rollback. All checks passed. These fixed-length diagnostics
do not qualify the natural-stop benchmark in #104.

### Measurements

Times and steady decode tokens/s are median (min–max). Columns
show A and B in that order even in the reverse comparisons.

| Pair | Input | A TTFT ms | B TTFT ms | A decode | B decode | A elapsed s | B elapsed s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AB1 | English | 789.9 (789.5–790.8) | 790.9 (789.2–791.7) | 13.168 (13.168–13.169) | 13.169 (13.169–13.173) | 5.574 (5.573–5.575) | 5.574 (5.573–5.575) |
| AB1 | Code | 912.9 (911.3–913.8) | 911.7 (905.7–913.4) | 13.168 (13.166–13.170) | 13.169 (13.167–13.171) | 5.697 (5.696–5.699) | 5.695 (5.690–5.698) |
| BA1 | English | 790.0 (786.1–790.4) | 789.4 (789.0–792.1) | 13.170 (13.169–13.170) | 13.167 (13.167–13.169) | 5.574 (5.570–5.574) | 5.574 (5.573–5.577) |
| BA1 | Code | 911.2 (910.3–912.6) | 911.3 (909.2–912.7) | 13.167 (13.166–13.168) | 13.168 (13.165–13.169) | 5.696 (5.694–5.698) | 5.696 (5.693–5.698) |
| BA2 | English | 866.3 (864.8–866.7) | 868.9 (867.3–869.2) | 13.166 (13.163–13.168) | 13.168 (13.167–13.168) | 5.651 (5.649–5.653) | 5.653 (5.651–5.654) |
| BA2 | Code | 1004.3 (1000.6–1004.4) | 1002.2 (997.9–1002.5) | 13.163 (13.162–13.166) | 13.167 (13.166–13.169) | 5.789 (5.787–5.791) | 5.786 (5.783–5.787) |
| AB2 | English | 868.0 (867.8–868.3) | 867.3 (866.4–869.0) | 13.165 (13.163–13.167) | 13.168 (13.166–13.168) | 5.653 (5.652–5.654) | 5.652 (5.651–5.653) |
| AB2 | Code | 1000.8 (999.3–1002.5) | 1000.2 (999.0–1002.5) | 13.165 (13.165–13.168) | 13.166 (13.166–13.167) | 5.785 (5.785–5.788) | 5.785 (5.784–5.788) |

Require at least 3% lower median TTFT with separated ranges on
both inputs in all four pairs, at most 1% median decode loss, no
median elapsed regression and no peak allocation increase. Median
steady decode moved by −0.02% to +0.03%, total elapsed by −0.054% to
+0.034%, calling-thread CPU time by −0.057% to +0.037% and process
CPU time by −0.071% to +0.017%. Peak allocation ranged from
57,296,191,488 to 57,296,197,632 bytes in both modes.

The change between sequences warrants a separate test. English
medians moved from 789–791 ms to 866–869 ms, and code from 911–913
ms to 1,000–1,004 ms. Restoring the original affinity mask does
not force the thread to return to a specific CPU. To test whether
CPU location matters, keep helper masks fixed, alternate the main
thread's pair within each prompt order, record physical package
membership and verify where the thread ran at request boundaries.
Keep the original rejections, including #71, #158 and #172.

## Inference thread placement

[Protocol declared before job 12770](https://github.com/n1024829/vllm-mi250/issues/73#issuecomment-8175220155).
Keep the 12763 revision, runtime, graph, warm-ups, output length,
checks and input orders. Change only the inference thread's allowed
CPUs. Leave all helpers on the original four-CPU mask. Verify that
the four granted CPUs represent distinct physical cores and form
two pairs on different physical packages. Sort by logical CPU number
and label the lower pair A and upper pair B in both sequences.
These labels apply only to this study.

Use a symmetric rule. The same pair must reduce median TTFT by
at least 3% with disjoint ranges on both inputs in all four
comparisons. For each comparison, also require at most 1% median
decode loss, no increase in median elapsed time and no increase
in maximum allocated peak.

Job 12770 completed 0:0 in 12m41s on one MI210 without visible
overlap. Wheel SHA-256
`d8019ed8c4cd144bcb914c911b904b3e85433e444b3ef0750d292c70b6c31df9`.
All 37 masks matched the plan at request boundaries. Across the
64 requests, including warm-ups, the inference thread started and
ended each request on the same allowed CPU. These samples cannot
exclude migration between the two cores during a request. All
output and graph checks passed. Restore the original masks after
each period. Final controls and both unrestricted requests reproduced
the initial outputs.

### Results

Times and steady decode tokens/s are median (min–max). AB1 and BA1
are the first two pairs with English first. BA2 and AB2 are the
remaining pairs with code first.

| Pair | Input | A TTFT ms | B TTFT ms | A decode | B decode | A elapsed s | B elapsed s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AB1 | English | 706.2 (706.0–708.0) | 870.7 (869.4–871.2) | 13.251 (13.245–13.251) | 13.234 (13.232–13.235) | 5.461 (5.460–5.465) | 5.632 (5.629–5.632) |
| AB1 | Code | 813.2 (812.6–814.2) | 1002.8 (1002.2–1003.8) | 13.250 (13.249–13.253) | 13.234 (13.232–13.236) | 5.567 (5.567–5.569) | 5.764 (5.763–5.764) |
| BA1 | English | 705.4 (704.5–705.8) | 869.9 (869.5–870.2) | 13.250 (13.249–13.251) | 13.234 (13.234–13.235) | 5.460 (5.459–5.460) | 5.630 (5.630–5.630) |
| BA1 | Code | 811.7 (811.6–812.7) | 1003.7 (1000.7–1005.9) | 13.248 (13.246–13.249) | 13.235 (13.231–13.236) | 5.568 (5.567–5.568) | 5.765 (5.760–5.766) |
| BA2 | English | 705.9 (705.2–706.2) | 871.7 (870.6–872.2) | 13.251 (13.249–13.252) | 13.235 (13.235–13.237) | 5.460 (5.460–5.460) | 5.632 (5.630–5.632) |
| BA2 | Code | 812.1 (811.6–812.5) | 1001.3 (1001.1–1005.2) | 13.251 (13.250–13.253) | 13.239 (13.237–13.239) | 5.566 (5.566–5.567) | 5.760 (5.760–5.765) |
| AB2 | English | 704.6 (704.3–706.9) | 871.4 (871.3–872.1) | 13.249 (13.249–13.250) | 13.234 (13.233–13.236) | 5.460 (5.459–5.462) | 5.632 (5.632–5.632) |
| AB2 | Code | 811.8 (811.7–813.5) | 1005.0 (1003.7–1005.9) | 13.249 (13.249–13.253) | 13.231 (13.230–13.236) | 5.567 (5.565–5.568) | 5.765 (5.765–5.768) |

**A passed all eight comparisons.** Relative to B, median TTFT
fell 18.90–19.22%, elapsed time fell 3.02–3.44% and steady decode
rose 0.09–0.14%. Median calling-thread CPU time fell 3.00–3.41%
and process CPU time fell 3.90–4.45%. Both modes used peaks of
57,296,191,488 to 57,296,197,632 bytes. Compared with the first
sequence, each pair's median TTFT over the six measured requests
per input shifted by less than 0.18% in the second sequence.

This isolates the choice of pair on one allocation. It cannot
distinguish package locality from core, frequency or load effects,
or prove where earlier workers ran. Do not select CPUs by number on
another host or promote a serving affinity policy. Use A for both
arms of the predeclared [#219 diagnostic](https://github.com/n1024829/vllm-mi250/issues/219)
subject to the same topology checks. Leave prior decisions intact.

## Initialization and individual cores

[Job 12785](https://github.com/n1024829/vllm-mi250/pull/223) still had
a 10.90–10.95% reverse-order TTFT regression after pinning the inference
thread to pair A after model initialization. To separate startup placement
from the core used for inference, return to the original 12770 worker
at `8d898a7`. Keep the short TP1 target graph, one sequence slot, no
accelerated prefill, no fusion, no prefix cache and no speculation.

Job 12788 failed after 4m57s before measurement. One or more threads
had a different CPU mask after initialization. For the retry, set
`HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0` before importing Torch, following
[AMD's ROCr guidance](https://rocm.docs.amd.com/en/docs-7.2.2/reference/env-variables.html).
Keep the original mask assertions. The failure alone cannot identify
which library changed a thread's mask.

Use four fresh workers L1, U1, U2, L2. L loads on pair A, U on pair B.
Restore the full four-core grant to every thread after loading. During
the comparison, pin only the inference thread to X or Y, the two distinct
cores within A. Worker 1 runs X then Y, English first. Worker 2 runs Y
then X, code first. Use one graph throughout both periods within each
worker. Warm once, then measure three requests per input in each period.

At fixed inference core, compare L and U. At fixed worker, compare X
and Y. For each question require the same choice to reduce median
TTFT by at least 3% with disjoint ranges on both prompts in all eight
comparisons. Require at most 1% median decode loss, no increase in
median elapsed time and no additional peak allocation. The table gives
medians with min–max when distinct after rounding. CPU time measures the
host work during each generation call.

Job 12832 completed on one MI210 in 23m12s with exit 0 and no visible
same-node overlap. Runtime `e8557794`, wheel
`7a956411db05d1374129961b93f4d1e384a6af80c3660ce4378851616e982ab5`.
In every worker all 37 threads inherited the requested initialization
pair. The original four-core mask was restored after loading.
All five controls and both 64-token requests matched 12770 on IDs,
scores, top two and stop. Each measured request made 63 body and
63 head replays. All four unrestricted rollbacks passed.

| Init | Core | Prompt | TTFT ms | Decode tokens/s | Elapsed s | Process CPU s | Main CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | X | English | 689.7 (689.3–691.0) | 13.255 (13.254–13.256) | 5.443 (5.442–5.444) | 5.548 (5.548–5.549) | 5.442 (5.442–5.443) |
| L1 | X | Code | 791.7 (791.5–793.5) | 13.255 (13.252–13.255) | 5.546 (5.545–5.546) | 5.654 (5.652–5.655) | 5.545 (5.544–5.546) |
| L1 | Y | English | 690.1 (689.6–692.6) | 13.253 (13.251–13.255) | 5.443 (5.443–5.447) | 5.549 (5.548–5.552) | 5.443 (5.443–5.447) |
| L1 | Y | Code | 794.5 (793.0–795.8) | 13.250 (13.250–13.251) | 5.549 (5.548–5.550) | 5.657 (5.655–5.659) | 5.549 (5.547–5.550) |
| U1 | X | English | 783.3 (781.7–786.7) | 13.142 (13.141–13.143) | 5.577 (5.575–5.581) | 5.763 (5.760–5.768) | 5.575 (5.573–5.578) |
| U1 | X | Code | 907.8 (900.0–909.7) | 13.136 (13.135–13.139) | 5.704 (5.696–5.705) | 5.905 (5.896–5.906) | 5.701 (5.693–5.701) |
| U1 | Y | English | 782.9 (781.8–791.7) | 13.139 (13.138–13.139) | 5.578 (5.577–5.587) | 5.765 (5.763–5.773) | 5.576 (5.574–5.584) |
| U1 | Y | Code | 903.3 (903.0–908.0) | 13.136 (13.132–13.137) | 5.700 (5.699–5.704) | 5.902 (5.900–5.904) | 5.697 (5.696–5.701) |
| U2 | Y | Code | 897.2 (894.6–897.9) | 13.074 (13.073–13.078) | 5.715 (5.713–5.717) | 5.914 (5.913–5.916) | 5.712 (5.710–5.714) |
| U2 | Y | English | 777.3 (777.1–778.4) | 13.075 (13.075–13.076) | 5.596 (5.595–5.596) | 5.782 | 5.593 (5.593–5.594) |
| U2 | X | Code | 897.4 (897.0–898.0) | 13.074 (13.071–13.077) | 5.716 (5.715–5.717) | 5.915 (5.914–5.915) | 5.713 (5.712–5.714) |
| U2 | X | English | 778.0 (777.6–778.1) | 13.076 (13.074–13.077) | 5.596 (5.596–5.597) | 5.781 (5.780–5.782) | 5.593 (5.593–5.594) |
| L2 | Y | Code | 783.9 (782.6–784.2) | 13.269 (13.268–13.274) | 5.532 (5.529–5.532) | 5.639 (5.636–5.640) | 5.531 (5.528–5.532) |
| L2 | Y | English | 681.7 (681.7–682.0) | 13.272 (13.269–13.274) | 5.429 (5.428–5.430) | 5.533 (5.533–5.535) | 5.428 (5.428–5.429) |
| L2 | X | Code | 783.1 (782.6–784.5) | 13.271 (13.269–13.271) | 5.531 (5.530–5.532) | 5.643 (5.640–5.644) | 5.530 (5.530–5.531) |
| L2 | X | English | 680.5 (679.3–681.3) | 13.268 (13.267–13.271) | 5.428 (5.428–5.429) | 5.538 (5.537–5.539) | 5.428 |

Peak allocation ranged from 57,296,191,488 to 57,296,197,632 bytes.

**Choose L for initialization on this host.** While measuring on
pair A, loading on A instead of B reduced median TTFT by 11.85–12.80%
in all eight comparisons, with disjoint ranges. Median elapsed time
fell 2.41–3.24%, process CPU time fell 3.73–4.64% and calling-thread
CPU time fell 2.38–3.20%. Steady decode improved by 0.86–1.51%.

Neither X nor Y passed the 3% threshold. Switching between them
changed median TTFT by at most 0.50% and decode by at most 0.04%.
Only one TTFT comparison had disjoint ranges. Within each loading
choice, repeated workers still differed by up to 1.34% in median TTFT
at a fixed core and prompt.

This isolates an initialization effect when inference runs on A. It
does not identify the cause, test inference on B after each loading
choice, explain earlier rejections or establish the gain on a fused
configuration. Preserve those rejections. For new matched short
studies here, initialize both arms on A before Torch import, verify
all masks, then restore the grant and use the same pair for inference.
This is a measurement control for the observed topology. No serving
policy or model default changes.
