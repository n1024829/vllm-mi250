# Nano decode fusion, round one

**Owner: Mobocop.** This is the protocol for a new MI210 comparison. No new timing is claimed. The question is which reductions in kernel launches actually shorten one generated token.

## Controls

Start from [job 12200](2026-12-25-nano-decode-throughput.md) and its paired runner. That result covers the two switches together on short English and code prompts. Retain the same TP1 ordered graph, default expert layout, single live request, speculation off and cleared caches. Reproduce the combined result on the current build before attributing any effect to one switch.

| Comparison | Change in the candidate | What to inspect |
|---|---|---|
| Both off vs both on | Existing convolution/SiLU and gated RMS | Dispatch counts and repeatability of the combined result |
| Both off vs convolution only | Set only `VLLM_CDNA2_NANO_CONV_SILU` | Convolution history, BF16 rounding and launch count |
| Both off vs RMS only | Set only `VLLM_CDNA2_NANO_GATED_RMS` | Recurrent readout and gated normalisation |
| Best passing control vs one new experiment | Projection stacking, shortcut overlap or router fusion, one per comparison | Device time saved, serial gaps, stream joins and scratch lifetime |

The existing runner compares both switches together. Extend its dispatch checks for single-switch runs before timing. A disabled switch must register zero calls. Test the first, final and reused slot after a cache reset.

## Decision

Use M2.47 to locate time spent in the full step. Keep M2.48, M2.57 and M2.58 independent until each matches the ordered control. On the overlap path, read the shortcut before the residual update and join routed work before adding the shared output. Verify exact routes, recurrent state, greedy IDs and stops and the 0.10 nat chosen-token bound on two clean passes.

Measure fresh processes in both orders through MI210 Slurm. Report three unprofiled 64-output trials per prompt and arm, median and range, time to first token, output tokens/s and peak allocation. Recheck the selected combination against both the original and best single change. Clear all flags and reload to prove rollback. Record rejected experiments and remove unused implementations. Keep four-user claims separate until M2.53 passes.
