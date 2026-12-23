# M2.26 model screen refresh · 23 December 2026

After integrating main at `ca7eb3e625263678fd6021078463bf68a8fa5148`, the original
[component screen](2026-12-21-nano-finalists.md) no longer matches the installed sources.
Keep that report and its digest unchanged for the original experiments.

The [offline procedure](2026-12-22-nano-finalist-model.md#desktop-preparation) produced
SHA256 `1f0be52d6e767bed36ac137e6ed5c7e479b97d08dfdf8edeb20be57fa37b8ffa`
and canonical digest `040a6a9b4600e60014fa189afac2ad5563f8e901332a975aa6a424911e129c7d`.
The model runner checks the canonical digest and all twelve source hashes, including
the search tooling. Keep the JSON outside Git.

Only three entries in the source map changed. The ordered expert kernel in
`ordered_mx.py` now accepts tiled storage, `search_compile.py` supplies the row-major
constants and `candidate.py` passes layout choices to the projector. The row-major
path retains the four-way accumulation. All other report fields matched, including
compiler identity, resource counts, rejections, settings and rankings. Leave both
Petit tile options unset for control and candidate. The C1 and C4 plans are unchanged.

This compile and interpreter check establishes no device results. Run C1 separately.
For either C4 plan require graph and capacity summaries from the same prerequisite
wheel and manifest, then review their hardware and inputs against the model campaign.
Follow the [parity and rollback procedure](2026-12-22-nano-finalist-model.md#one-device-qualification).
