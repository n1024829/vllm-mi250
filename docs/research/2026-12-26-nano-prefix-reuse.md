# Nano prefix reuse on CPU · 26 December 2026

Job 12325 at `4d090c89500d981c164e55b17288bfbde6c8974c` completed
in 12m10s with exit 0:0. Ruff and wheel build passed, followed by
935 CPU, 522 draft CPU and 332 runtime CPU tests. Job 12318 had stopped
on duplicate LLVM option registration during runtime collection. The
retry used the Torch-first test imports from #51.

- Image SHA-256: `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256: `dd6e4620d365d2af124dadccf12e4232b5251867dcfba1da8182b10e2102a2e5`

The reduced test pairs one recurrent layer with one packed sparse layer.
Each checkpoint holds complete 16-token pages and the corresponding
convolution and memory state. A 32-token exact match resumes at 16 to
recompute the final token. Appending two tokens permits reuse of all 32.
Changing token 26 before appending those tokens reduces reuse to 16.
In all three cases, suffix hidden states, attention output, final recurrent
state and packed page bytes matched cold computation exactly.

The offline tests also exercise eviction and refill across four turns.
They do not establish GPU memory savings, concurrent reader lifetimes
or full-model logit parity. Keep serving prefix caching disabled.
