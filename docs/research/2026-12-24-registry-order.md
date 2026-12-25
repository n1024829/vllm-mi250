# R1.20 Cold registry startup on the pinned ROCm image

The Mini TP2 smoke test in job 12074 and Nano jobs 11988 and 11989 failed
during vLLM architecture inspection. On the #17 revision
`8dd02622ef914511689da21fc0f0085a5929c01e`, single-MI210 job 12077 registered
Mini successfully and then aborted in the child interpreter. The concurrent
Nano process in job 12078 ended with signal 9. Its cause is unknown.

Job 12079 compared startup orders in the same offline container on one MI210
(gfx90a). The SIF SHA-256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The wheel SHA-256 was
`f17cde1dbda97aff4f6d9f51df05c9593994914f8255b1e3a8aa72a2697b06c4`.
Importing vLLM first loaded both the development and core ROCm SDK copies
of libamd_comgr.so.3, then LLVM aborted with duplicate spirv-expand-step
registration (exit 134). Importing torch first in the cold registry child
loaded only the core copy and returned Inkling2LoopForConditionalGeneration
(exit 0, total job time 212 seconds). This is a diagnostic result on the
parent revision. It establishes neither generation nor Nano parity.

The GPU worker creates a temporary sitecustomize module after installation.
R1.20 targets the pinned registry module invocation. [R1.21](2026-12-24-tp2-spawn.md)
also covers opted-in TP2 spawn children before unpickling.
An import failure stops that child. No image, plugin defaults, weights,
device masks or model checks are modified. Recheck the child command and
library trace after changing the pinned runtime.

Require a clean Nano cold inspection and the selected Mini TP2 generation
test in the isolated worker. Check exact device counts, exit codes, wheel
digests and completion markers. Keep full studies blocked until their own
evidence exists. Discard the scratch directory and use the prior worker for
rollback.
