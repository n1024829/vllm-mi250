# Mini activation and installed plugin checks · 27 December 2026

Job 12417 completed in 12m18s with exit 0:0 at
`f3084ff67c9a4dbde7a28eede2ed2830495dae11`. Ruff, formatting and wheel
build passed. The pinned runtime passed 1,193 CPU, 572 draft CPU and
391 runtime CPU tests (2,156 total).

- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `42a8d4031b2f4a99865ceb6da50ac25383f7bbf9e449ce5e9f4dcd70b621ddf5`

From outside the checkout, the installed distribution exposed the CLI
and general plugin entry points. The register hook loaded from the
wheel without importing Torch or vLLM. Disabled, empty and unexpected
settings left registration inactive. The enabled setting called a mocked
registration function once. This checks discovery and dispatch only.

The Mini lookup table matched the smooth-cap formula bit for bit for
all finite BF16 inputs, including signed zero. With the same gate and
up values, the pinned upstream clamp gave different BF16 results for
all three pairs (4, 2), (8, 25) and (−3, −9). Keep Mini's activation
and its current dispatch as described in the [adapter inventory](2026-12-26-plugin-adapters.md).

These CPU checks leave production code unchanged. No rollback is needed.
Live device registration, numerical parity and timing still need MI210
qualification before removing any adapter.
