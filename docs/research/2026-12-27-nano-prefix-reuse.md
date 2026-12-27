# Nano prefix reuse after generation retirement · 27 December 2026

Job 12416 completed in 12m17s with exit 0:0 at
`05c68f463c2357088ef6a00f3c5bb7c5af654661`. Ruff, formatting and wheel
build passed. The pinned CPU run passed 1,204 CPU, 576 draft CPU and
389 runtime CPU tests (2,169 total).

- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `65f50cff9ee4240afcc4adfddcf62f95fdf0fd8dd032ede045f05ea7725336de`

The [reduced CPU model](2026-12-26-nano-prefix-reuse.md) forked two
32-token histories from one complete 16-token page. After retiring the
old generation, new lookups missed its entries. A separate tenant and a
replacement generation could each resume only their own shared-length
prefix. Readers already holding each fork completed in reverse order.
Suffix hidden states, attention, convolution, recurrent memory and
packed pages matched cold recomputation bit for bit.

This test uses immutable CPU snapshots. It makes no device, performance
or serving claim. Keep runtime prefix caching disabled. No serving
rollback is needed for this test-only change.
