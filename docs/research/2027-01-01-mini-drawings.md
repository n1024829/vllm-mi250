# Mini drawing benchmark at 640 pixels

This is the offline protocol for [#456](https://github.com/n1024829/vllm-mi250/issues/456). The first MI210 measurement depends on [#447](https://github.com/n1024829/vllm-mi250/issues/447). No device accuracy, latency or memory result is available yet. Keep the existing text profiles unchanged.

## Registered inputs

Use the [drawing generator](../../scripts/mini_drawings.py) in a separate CPU environment with Python 3.12.16 and PyMuPDF 1.26.7. Supply the DejaVu Sans file matching the SHA-256 in the generator. No renderer is needed on the server. Keep generated files outside Git.

~~~sh
python -m scripts.mini_drawings runs/demo --font "$FONT"
python -m scripts.mini_drawings runs/held640 --font "$FONT" --split held-out --side 640
python -m pytest --tier cpu tests/cpu/test_mini_drawings.py
~~~

Use the demo only for development. Freeze sheets h1–h4, including every answer, question, leader endpoint, crop and PNG digest, before querying the model. The registered 640-pixel manifest SHA-256 is `7e34fe8c6cf1cf2ccf02dad6c9cc5fc384737b9f802c4b0657680d64e1c5b0a1`. A changed rendering requires investigation and a separate registration. Do not select or tune cases based on answers.

Each sheet has two bore diameters with local tolerances, two signed offsets with a shared general tolerance, and four numbered leaders. Alternate crossing and straight leaders. Vary stroke width from 0.8 to 2.4 points, font size from 15 to 24 points, contrast and rotation. The manifest includes text boxes in source points and nominal cap height from the font's 1493/2048 em ratio. The vector original is a 1024 × 768 point PDF. The scan is a fixed 2048 × 1536 grayscale raster of the same original, without added noise. Upsampling the scan cannot recover lost detail.

Render each crop directly from the source with the same long-side budget as the overview. Run the same content at 1280, 2048 and 4096 only as those profiles are separately admitted. The benchmark client accepts only the registered 640-pixel input.

| View | Input pixels | Visual tokens | Requests across both sources |
|---|---:|---:|---:|
| Whole page | 640 × 480 | 192 | 8 |
| Bore pair | 640 × 271 | 112 | 8 |
| Left offset with title block | 640 × 320 | 128 | 8 |
| Right offset with title block | 640 × 320 | 128 | 8 |

## Measurement and scoring

After qualifying the image target, use an isolated MI210 allocation and the [benchmark client](../../scripts/mini_drawing_benchmark.py) against its loopback Mini server. Run `python -m scripts.mini_drawing_benchmark runs/held640 runs/answers.jsonl` with a fresh output file per pass. The client sends only the question and PNG. It checks prompt usage, one marker and the exact contiguous pad count. Record installed wheel, runtime, checkpoint, source, configuration, dispatch and job identity alongside the raw results. The HTTP wall time is diagnostic. The device samples after each request cannot establish peak HBM. Collect peak memory independently during each run. Keep both passes and the text rollback.

Grade 16 labels in each of four groups, crossing vector or scan with whole page or combined detail crops. Require natural stops and all 16 exact in each group for a clean pass. Report the measured fractions even on failure. Each field is a string. Ignore surrounding whitespace and accept the ASCII minus for the printed minus. Preserve all decimal places, signs, diameter and tolerance symbols and unit case.

- Count exact value with unit, exact tolerance and correct lettered feature separately. Exact requires all three.
- A complete asserted answer with any mismatch counts as false confident. This measures an incorrect non-abstention, without inferring model confidence.
- Count null as abstention and absent keys as omissions. Count malformed answers as invalid. Duplicate keys, extra labels, malformed JSON and non-natural stops invalidate the whole response.
- Report descriptive 95% Wilson intervals for the label fractions. Repeated views share a source and are correlated. Do not pool them as independent drawings or infer population accuracy.

Rollback by stopping the benchmark and restoring the original zero-image 4K profile. Retain the output, including wrong answers and failed checks.
