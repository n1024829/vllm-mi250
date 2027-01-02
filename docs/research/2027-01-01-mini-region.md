# Inspecting a drawing with one image per request

The optional [region client](../../scripts/mini_region.py) for [#461](https://github.com/n1024829/vllm-mi250/issues/461) compares a whole page, a predetermined crop and a model-selected crop. Only mock answers have been tested. Live evaluation depends on [#447](https://github.com/n1024829/vllm-mi250/issues/447). No automatic drawing extraction is qualified.

## CPU checks

Use a separate Python 3.12 environment with PyMuPDF 1.26.7 for the client. Keep it outside the serving environment. Run the ordinary CPU tests without a PDF dependency. For the [renderer check](../../tests/helpers/mini_region_check.py), generate the synthetic demo from [#456](https://github.com/n1024829/vllm-mi250/issues/456) and pass its directory as the argument.

~~~sh
python -m pytest --tier cpu tests/cpu/test_mini_region.py
python -m tests.helpers.mini_region_check "$DEMO"
~~~

The example accepts trusted local PDFs or PNGs chosen by the operator. Restrict inputs to synthetic fixtures. A document can be at most 16 MiB and 16 pages. PNGs are limited to 8192 per axis and 16,777,216 pixels. These limits do not sandbox a PDF parser. The model can supply six numeric fields only. It cannot change the path or page, execute a tool by name or access local metadata.

## Coordinates and verification

The client uses one-based pages and top-left displayed coordinates, in PDF points or source raster pixels. The orientation comes from the PDF page rotation. Each `inspect_region(page, x1, y1, x2, y2, resolution)` request must select an in-bounds rectangle at least one source unit on each axis. The client fits the original source to a 40–640 pixel long side without stretching. It records the displayed and unrotated rectangles, forward and inverse transforms, hashes, patch count and size. The marked PNG shows the selected region on a copy of the overview. The outline never enters a model request.

Use `Drawing.details(page, search)` locally to inspect text boxes, matches and vector path bounds. Scan-only pages have no embedded labels and require visual verification. The budget permits four views and 768 visual positions, counting the second overview used to choose a region. Each view is a separate single-image chat with its own text and output budget. A cancelled client rejects further calls. A null selection records an abstention.

## Live comparison plan

After qualifying #447, run against the isolated loopback Mini image target. Use a fresh output directory for each question. For example, with the demo PDF and a fixed left detail in source coordinates, run

~~~sh
python -m scripts.mini_region "$DEMO/demo.pdf" runs/offset 'Read the signed offset at feature C including its unit.' --fixed 32 432 672 752
~~~

Compare all three answers with the same source key. Test the bore section by asking which feature callout 1 points to (A), the signed offset at C (+0.80 mm), and the title-block general tolerance (±0.05 mm). Use fixed rectangles (64, 80, 896, 432), (32, 432, 672, 752) and (352, 432, 992, 752) respectively. Double these coordinates for the demo scan. Count each wrong sign, unit, symbol, decimal or feature as an error. Report misses, invalid tool calls, abstentions, cancellation and repeated-request isolation. Inspect the marked source manually whenever a label is ambiguous, a leader crosses another, a required tolerance is outside the crop or any answers disagree.

Keep larger selections disabled until separately qualified. Stop the optional client and restore the original text-only profile for rollback.
