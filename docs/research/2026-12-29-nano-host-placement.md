# Nano first-token latency on the ordered 4K graph

29 December 2026 · [Issue #73](https://github.com/n1024829/vllm-mi250/issues/73)

**Reject separating helpers from the inference thread.** In MI210 job
12763, median time to first token (TTFT) changed by −0.21% to +0.29%
across eight paired comparisons. None met the 3% reduction requirement.
The second sequence was about 10% slower in *both* modes on the same
worker. The experiment changed both prompt order and which CPU pair
the inference thread could use. It did not record the CPU actually
used during unrestricted requests.

## Design and controls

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

## Measurements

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
