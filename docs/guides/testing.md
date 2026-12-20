# Historical test coverage

### Coverage from the pinned Inkling repository

| Original gate | Coverage in this checkout |
|---|---|
| T0 static image | The stock build checks the wheel, source fingerprint, imports and serving flags. The original T0 checks the frozen image’s exact extension, dependency, Rust binary and build provenance. |
| T1 CPU | Config, loop guards, parser/renderer, API grammar and negative response cases, precision sidecar and Triton compiler/interpreter cases run in the CPU tiers. Original T1 also exercises the old loader, DFlash draft embedding, candidate head, auxiliary IDs, VMM guard, named RPCs and per-group cache statistics inside the frozen runtime. |
| T2 gfx90a | The GPU and architecture tiers exercise CDNA2 projections, both quantisation chains, production geometry, routing/MoE, core ops, attention, draft capture IDs and tiny-loop generation. The architecture tier also includes the backend revision’s corrected production oracle and batch-size independence cases. The original T2 preserves its device-specific exclusions. |
| T3 serving | The architecture tier runs the selected TP tiny model. The model tier runs the real Mini server with cache off and on, mixed-length replay around 1024, token/score equivalence, chat, tool and structured JSON. Original T3 additionally checks its engine’s internal topology, per-group counters and cache-owner RPCs. |
| Additional checks | Image preprocessing runs on CPU and mixed-prefill graph/eager parity uses a tiny nonloop model. The optional Small tier retains the eight-die checkpoint comparison. The full campaign exposes the original R/G/K isolation diagnostics when the legacy comparison is configured. |

To reproduce an original gate, first build the [frozen control](READINESS.md) and then run the matching command below. Each gate writes to a new directory and propagates the original exit status. Set `GPU_COUNT` and expose matching dies for legacy T3. The legacy scripts and tests remain pinned as a unit, including checks for features specific to that image. [Frozen T0–T3 sources](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/tree/db9e2b9628f90a33655f3102c94108b59c0348cc/vllm_0.34.0_inkling/tests) · [Backend revision](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/tree/1977034556e71d16fbaa3d9d849c908f9ac7f185/vllm_0.34.0_inkling/tests)

~~~sh
bash scripts/test-inkling-control.sh staging t0 runs/control-t0
bash scripts/test-inkling-control.sh staging t1 runs/control-t1
bash scripts/test-inkling-control.sh staging t2 runs/control-t2
bash scripts/test-inkling-control.sh staging t3 runs/control-t3
bash scripts/test-inkling-control.sh staging small runs/control-small
~~~

The frozen image also ships upstream tests outside its T0–T3 gates. Run `bash scripts/test-inkling-control.sh staging extended runs/control-extended` for the fused all-reduce, DSpark, vision, image processing and nonloop model suites. Their platform selectors and the JUnit report identify which cases executed on the chosen hardware.
