# Nano depth switching coverage · 26 December 2026

Job 12304 on one MI210 at `2a6ef6bb3da9ceae0d72a0c5da506b2243b83467`
stopped after 20m24s at the transition coverage assertion.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`,
wheel `38f95efbb7f7e225cf65d087ebeb794a657adc9e22d7a91fe16f0b3a30a02049`.

Both forward fixed-depth controls passed. The first adaptive worker
matched five eight-decision histories, including committed recurrent and
sparse state. Forcing fallback after two observations showed only incoming
offset 2 at the first single-row replay. Rejections elsewhere in a history
do not establish a safe transition immediately after rejection (offset 1).
No adaptive timing or reverse comparison qualified.

Retry 12335 varies the forced minimum across two, three and four observations,
records every replay width and checks scheduler restoration after each audit.
Require both offsets before timing with the original calibrated policy.
Keep fixed depth and disable the zero graph for rollback.
