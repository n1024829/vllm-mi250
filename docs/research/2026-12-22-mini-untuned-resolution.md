# M1.1 · Mini untuned drift resolution, 22 December 2026

The [diagnostic](2026-12-22-mini-untuned.md) isolated two causes of the reproduced
untuned drift. The stock reader split target decode into physical programs that
normalised against local maxima and rounded BF16 probability weights before the
value product, changing layer 0 at decision 2. Forcing the unsplit reader cleared
decision 2, but singleton decode still used a 16-row query tile while teacher
prefill used 128 rows; that arithmetic difference propagated through the layer 5
convolution history and left decision 6 above the 0.02 nat limit.

## Resolution

The `untuned` target reader now uses the prefill path for decode with one fixed
128-row target query tile, matching teacher prefill geometry for both singleton
decode and longer prefills. The stock split planner and size-dependent draft
block geometry remain available for DSpark block attention, so draft behaviour
is unchanged. The default parity reader and its profile selection are unchanged.

This removes both isolated mechanisms without changing the stock arithmetic:
- target decode no longer uses split-KV local maxima and separate BF16 rounding;
- singleton target decode uses the same query-tile rows as teacher prefill, so
  layer 5 convolution history receives identical inputs.

## Scope and rollback

Only `VLLM_CDNA2_PROFILE=untuned` target attention changes. No checkpoint, lock,
serving default or schedule changes. Roll back by reverting the reader dispatch
and query-tile change and restarting on the previous pinned wheel. Recheck the
default control before any further measurement.

## CPU checks

The draft CPU contract `tests/draft_cpu/test_mini_untuned.py` verifies target
decode selects the unsplit path, draft planning is preserved, and both singleton
and teacher launches use a 128-row tile. Existing drift contracts remain on the
branch. Full lint, CPU, draft CPU, wheel and runtime CPU checks must be repeated
on the tested commit.

## Pending GPU qualification

No device result is claimed yet. On one MI250 gfx90a die, compare default and
untuned in both launch orders and repeat in-process profile switching. Require
identical generated IDs, all 16 teacher winners, every gap strictly below
0.02 nat, matching layer 0 and layer 5 records and zero convolution history or
replay misses. Then compare target-only and DSpark on identical prefixes and
verify rejection recovery, isolation and reverse-order control/fusion checks.
Budget 30 minutes for the parity and switching run and 45 minutes for the
target-only/DSpark and fusion repeats. Stop on any changed control, missing
output or failed gate; keep raw tensors and logs private.
