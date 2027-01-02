# Bounded serial drawing traversal, 2 January 2027

This optional client builds on the #461 renderer. Use trusted synthetic PDF
or PNG inputs from #456. Run from the checkout with the renderer dependencies
available. Output directories must be new. No server changes are needed.

```sh
python -m scripts.mini_traversal demo.pdf offline --span 640 --side 1280
python -m scripts.mini_traversal demo.pdf overview --span 1024 --side 640 --live
python -m scripts.mini_traversal demo.pdf detail --span 640 --bounds 32 432 672 752 --side 640 --live
python -m scripts.mini_traversal demo.pdf full --span 640 --side 640 --live
```

The first command only renders. The other three require a local #447
one-image target. The overview control sends one full-page image. The
fixed detail control uses the left region. Repeat with the bores and right
regions from #456 for a combined targeted control. Set span to the longest
edge of each region. Double coordinates and spans for the 2x demo scan.
Use the same page, question format and decoding settings in each arm.
Disable traversal by omitting the client and returning to single-image
requests or text-only serving. All requests are serial. No batching, remote
source selection or model-selected paths are supported.

## What to verify

The grid advances by 80% of the span in displayed page points or pixels.
It clips the final row and column. The smallest render side limit is 40.
Each report includes the saved overview, crop hashes, rotation, forward
and inverse transforms, source rectangles, skipped regions, visual tokens
for crops, and the total reservation including the unsent overview.
The client rejects grids above 256 positions. It visits at most the first
16 positions and reserves at most 16,384 visual tokens including the
overview. A skipped region prevents a complete coverage claim. Only 640
is allowed live. Larger sides are offline until separately qualified.

Inspect the raw replies alongside the crops. Each observation keeps its
crop index, pixel location and displayed page point. A duplicate needs
the same label and centres inside the common overlap within four nominal
tile pixels of **every** prior observation in the group. Distinct locations
stay separate. Conflicting readings, uncertain crossings or competing
matches require review. Check leader endpoints against the original page.
A malformed response gets no partial credit. Coverage measures rendering
only. A cut-off reply stops the run and leaves earlier files for inspection.

Pass the report groups, the matching #456 key and its score function to
`score_groups`. Repeated numbered labels in separate groups count as
duplicates and abstentions. Retain omitted, invalid, false-confident,
exact, tolerance, feature and value-with-unit counts. For targeted views
use their visible labels and also count omissions against the full page.
Report each serial request latency and sum per page, including every
targeted view. The unsent overview has no inference latency. Keep
malformed replies and clipped leaders in the denominator.

## CPU evidence and limits

On the #456 demo PDF at 0, 90, 180 and 270 degrees and its unrotated PNG
scan, all 15 render combinations covered the full page in four crops.
Displayed and original rectangles round-tripped within 0.01 source units.
The 640, 1280 and 1600 sides used 667, 2610 and 4032 crop tokens respectively,
plus 192 for the saved overview. The #456 scorer recovered all four injected
answers at 640 on each input. These were synthetic replies for testing the
adapter. No model extraction accuracy or acceleration has been measured.

Run the 640 comparison first on the demo. Check exact answers, signs,
units, tolerances, stops, latency, memory, crop provenance and text
rollback before held-out comparisons. Preserve all failures. Real model
readings of ambiguous crossings, larger tiles and repeat qualification
remain open.
