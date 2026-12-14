# Review campaign · 12 December 2026

**Retain the defaults.** The two short score failures, long recall failure and absence of a calibrated Mini reference still block qualification. No serving arithmetic was changed on the strength of a diagnostic. Stock vLLM 0.35.0, ROCm 10.1, ordinary decoding and existing thresholds remain in place.

[Open work](TASKS.md) · [Offline and device commands](REVIEW-RUNBOOK.md) · [Provenance](PROVENANCE.md) · [Protocol](TESTING.md)

This audit started at `948da96`, the reviewed commit. The task prompts were supplied locally. During the campaign the checkout's benchmark and test changes specified a four-user spot check and the 1/2/4/16 curve. Those settings and per-user metrics were preserved. No rentals, GPU jobs, full checkpoint transfers, upstream edits, publishing or new licence grants. No installed ROCm image or Docker was available here.

## Acceptance checklist

Complete means the requested local deliverable passed, including conditional fallbacks where specified. Partial rows have implemented work with remaining verification. Blocked indicates the principal experiment could not run. Rejected records a source-based stopping condition. Path names below are relative to the checkout. Local evidence under `runs` and `staging` is intentionally ignored by Git.

| Task | Status | Completion criterion | Evidence and remaining dependency |
|---|---|---|---|
| P01 | Partial | Both modes, 16 streamed IDs, teacher winners and every absolute gap <0.02 | Historical deltas below. Added attention and convolution hooks, tag checks, CPU history tests. Need device traces and a verified cause before any fix |
| P02 | Partial | Align seven solo/mixed prompts, exact IDs, every gap <0.10 | Historical 7/7. New eager request, slot, path, stage and override probes. Synthetic schedules passed. Need worker and chunk arms |
| P03 | Partial | Cross live split changes with fixed controls, reference and graph replay | Actual planner executed with simulated CU counts. Added page, partial and replay tests. Live arithmetic pending |
| P04 | Partial | Actual gfx90a router preserves logits, IDs, weights and outputs across M | Verified staged selection and rejected wrong router. Device ties, padding and ownership matrix pending |
| P05 | Partial | Original 1,710-token low-effort request at 256 and all 11 pass | Rendered and hashed both inputs. Original 10/11. Need unchanged live replay and trusted control |
| P06 | Partial | Calibrated producer, exact prefixes, NLL, margins and greedy pass | Two historical and two held-out CPU sequences, both head arms. Ingestion and hash gates tested. Trusted production calibration missing |
| P07 | Partial | Matching two-rank transport, sum 3 and real vLLM TP2 startup | Scoped Docker and trial identity, both workers and negative tests. Two-die host needed |
| P08 | Complete | Verify grant or deliver inventory and conditional owner proposal | [Archive audit and proposal](PROVENANCE.md) delivered. Owner decision blocks distribution |
| P09 | Complete | Reject drift, match wheel and site twice per profile and check compatibility | Six builds, 22 modules per site, 80 imports, both draft paths. [Local source verification](#historical-offline-builds) |
| P10 | Complete | Reconcile A1–A8, outcomes and acceptance links | [Register](TASKS.md) linked from README and checked against the protocol |
| P11 | Partial | Three methods, recovery, warmups, greedy parity, acceptance, target and draft replay | CPU results and compiler counts below. No device speed or memory credit |
| P12 | Partial | Overlapping 1/2/4/16 streams, context checks, 3 screens and 5 confirmations | Added curve and rejected invalid cohorts offline. Live replay, TTFT, rates and HBM pending |
| P13 | Partial | Bounded mixed service, capacity, overlap, no starvation or restart | Added scheduler, block-pool and memory telemetry. Synthetic failure replay passed. Live limits unknown |
| P14 | Partial | Verify A/E, Q0–Q5, two starts, ten pairs, gain, CI, TTFT and memory | End-to-end synthetic review passed and rejected contradictory evidence. No qualified pair |
| P15 | Partial | Exact projections and graphs before timing fixed-wave NV tiles | Historical expert rank, source audit, sweep and offline compilation. Device bits, bandwidth and paired timing pending |
| P16 | Blocked | Separate setup, CPU, queue, GPU and emission at six lengths and verify actual replay | Added counter deltas and capture-only rejection. No current phase trace or basis to enable prefill graphs |
| P17 | Partial | Establish reference, memory bottleneck and end-to-end headroom | Historical bound below. Page matrix and compiler checks ready. No evidence to change memory access |
| P18 | Partial | Verify same package, TP1 per die, TP2 and matched four-user comparison | Synthetic topology and matched replica comparison pass. No MI250 measurement |
| P19 | Partial | Validate 48-layer TP8 loader, actual rank peaks and mixed parity | Synthetic loader and bounds below. Snapshot, authenticated payloads and eight dies missing |
| P20 | Partial | Verify MXFP4 metadata and ordered component arithmetic | Pinned tensors, bounded samples, detailed CPU stages and offline merge compilation. GPU and activation calibration pending |
| P21 | Partial | Four choices, complete returned frames, schema, counts, names and stop | Negative tests and tokenizer-only frames pass. Live parser and model needed |
| P22 | Rejected | Proceed only for adjacent, supported reduction and RMS on verified stock TP2 | Source proves intervening convolution and residual work. No custom collective experiment |

## Mini accuracy

**P01 historical hardware.** The cache-off eager result in `runs/wiline-mi210-20261212-followup/verified/model4` and graph result in `model3` have the same 16 check records as `runs/wiline-mi210-20261212-optimise/complete/layers` and `layersE`. The streamed IDs match and every teacher winner equals the ID shown. The unsplit graph shares build prefix `c2ac7306b1` with A. E used `d4ddb9c9f4`. All values below are absolute logprob gaps in nats, rounded for display. The ordinary prompt is `list(range(2,130))`. The 144-token teacher fits in one chunk. There is no post-fix result for either mode or historical eager unsplit measurement.

| Position | ID | Eager | Graph A and E | Graph A unsplit |
|---:|---:|---:|---:|---:|
| 1 | 231 | 0.0000001 | 0.0000001 | 0.0000001 |
| 2 | 129 | **0.1645228** | **0.1645228** | 0 |
| 3 | 231 | 0.0003681 | 0.0003681 | 0 |
| 4 | 129 | 0.0060304 | 0.0060304 | 0.0188624 |
| 5 | 231 | 0.0022126 | 0.0022126 | 0.0017549 |
| 6 | 129 | **0.0547579** | **0.0547579** | **0.0440792** |
| 7 | 231 | 0.0008038 | 0.0008038 | 0.0004022 |
| 8 | 129 | 0.0033798 | 0.0033798 | 0.0105647 |
| 9 | 231 | 0.0003104 | 0.0003104 | 0.0003923 |
| 10 | 129 | 0.0062872 | 0.0062872 | 0.0090768 |
| 11 | 231 | 0.0008996 | 0.0008996 | 0.0005485 |
| 12 | 129 | 0.0149458 | 0.0149458 | 0.0078318 |
| 13 | 231 | 0.0005153 | 0.0005153 | 0.0008464 |
| 14 | 129 | 0.0005993 | 0.0005993 | 0.0164671 |
| 15 | 231 | 0.0003258 | 0.0003258 | 0.0003508 |
| 16 | 129 | 0.0051190 | 0.0051190 | 0.0024752 |

`first.json` first locates both failures at layer 0 attention, pass 0. With unsplit, position 6 first changes at layer 5 attention convolution. These are observation points. Verify Q, logical K/V history, relative bias, split partials and LSE units, output gate and subsequent convolution taps before assigning blame. The new [detail hooks](cdna2/probe_detail.py) retain actual data alongside independent FP32 reconstructions. CPU tensor substitutes exercised both page sizes. A reconstruction cannot prove the exact device instruction order.

**P02–P04.** In `complete/modelE/*/chunked-prefill.json`, lengths 65, 1021, 1027, 1261, 2047, 2049 and 2051 had gaps 0.00000024, 0, 0.04452097, 0.00000149, 0.00000010, 0.08950287 and 0.06111193. All seven single-token selections matched. A one-token completion alone supplies no proof that split decode ran. [Alignment](cdna2/chunk_probe.py) uses scheduler request IDs, absolute positions, slots and embeddings, rejecting missing, duplicate and reordered visits. Check actual kernel calls and ROCm override state in fresh workers. No common cause established.

The verified planner with 24 query heads, eight KV heads and extent 1024 changed local splits 17→13 and full splits 26→13 at two requests on simulated 104 CUs. On 110 CUs full splits changed 27→13. Query length 17 returned zero. The GPU tests compare fixed plans and partials, independent arithmetic and padded graph replay at 16/64-token pages. Mini verifies `Cdna2MoE`, whose stable sort precedes the 16-row aligner. The generic fused threshold is bypassed. The architecture test captures the actual forward's gamma at M=1/15/16/17/65 with both formats. No routing threshold change is justified.

**P05.** The pinned renderer and tokenizer produced 1,710 tokens at low effort with canonical ID SHA-256 `62846d85c9df65b2d0da8f2bc616f6c36449c5b13a8986c379e837252a8cfbcf`. Effort none produced 1,708 and `15fcd254e259e1a170989619f3d4c01436923f0e289a1de04f7c1a210369388a`. In `verified/recall/accuracy.jsonl` the low-effort response ended by length with 254 of 256 tokens in reasoning and no visible answer. The 1,024 control used 1,022 reasoning tokens and also ended empty. The recorded 2,386-token limit failed separately. Effort none stopped after 230 tokens, 219 reasoning, with the expected key `V9J2`. The original suite stands at 10/11 applications, changed effort 11/11. Reasoning exhaustion is observed. These records cannot distinguish model generation from a stopping or parser defect. A trusted same-input control is missing.

**P06 fresh CPU diagnostics.** [The script](scripts/review-reference.py) uses the local verified target, Transformers 5.25.1, an independent CPU projection path without candidate kernels, three loop passes (48 visits), explicit packed input rounding, both head precisions on identical hidden states, output softcap and 200058 finite logits. The checks cover NVFP4 16-value E4M3 scales, four-versus-six error selection, maxima and outer denominator, MXFP8 32-value power-of-two scales, BF16 boundaries and EOS 200006. They do not calibrate production accumulation, activation or full-model behaviour. Inputs are pinned in [the template](configs/oracle.example.json). Margins below are differences between the first two candidates after the complete input.

| Input | BF16 NLL | FP32 NLL | BF16 / FP32 margin | Both CPU continuations | Historical E NLL minus new FP32 |
|---|---:|---:|---:|---|---:|
| 149917 151666 150080 260 | 7.828377 | 7.837771 | 0.081141 / 0.060835 | 13 68014 | +0.044089 |
| 302 149910 149876 158897 | 4.549589 | 4.546113 | 0.249069 / 0.258495 | 13 68014 | +0.126938 |
| held-short-a | 12.907990 | 12.899808 | 0.296665 / 0.320324 | 116 245 | unavailable |
| held-short-b | 15.306115 | 15.311054 | 0.076788 / 0.069439 | 29 81 | unavailable |

Historical E NLL was 7.881860 and 4.673051 in `complete/modelE/*/score.json`. Against the older diagnostic, deltas were +0.01189 and +0.08512, with the first mismatch at token one on historical-a (expected 149884, observed 13). Historical-b matched. Both new CPU continuations agree with E on these two inputs. The new deltas exceed 0.01 and the two head arms do not explain the older ID disagreement. Backend and producer differences remain confounded. All eight records in `runs/review/reference` remain diagnostic and independent=false. The [reviewed path](cdna2/oracle.py) was tested through the campaign hash gate with disposable full-vocabulary synthetic rows. Q3 remains open.

## Offline verification

The current evidence is in `runs/review`. The original baseline had 179 controller and 31 draft CPU tests. Initial regression failures exposed a changed fixture digest, a queue observing mid-run source edits and an obsolete synthetic import fixture. Preserved the original digest by making detailed stages opt-in, corrected the fixture and repeated tests on stable code.

| Check | Result | Local evidence |
|---|---|---|
| Windows and Ubuntu WSL CPU | 212 passed on each | `cpu-verified.log`, `linux-verified.log` |
| Windows Torch CPU | 33 passed | `draft-verified.log` |
| Compile and shell | Python compileall, all shell syntax, launcher dry run, 18 runbook shell blocks checked with bash -n, 142 local links resolved | `dry-run.log` |
| Mini and samples | Required local Mini hashes verified, 174 real rows from six projections, 12 full-width synthetic cases | `doctor.log`, `samples.log`, `final-fixtures.jsonl` |
| One and two simulated GPUs | Byte-identical reports on rebuild, 97 and 103 archive members. Deliberate drift, crash, OOM, stall and blocked jobs retained | `queues.log` and `queues` |
| Packaged source | All three profiles verified against 3,745 vLLM Python files and 80 imports, plugin entry point, draft capture IDs and loaders | `compat-*.log`, `source-check.json` |
| Triton 3.9.0 interpreter | Eight mixed pairs, padding, disposal and FP32 writes passed, max mix gap 4.77e-7 | `final-interpreter.json` |
| Offline gfx90a compiler | 22 DSpark, 3 DFlash2 and 26 target/Ergo code objects. Final controls include both combine sizes, gate, one-token unsplit and full prefill. No GPU execution | `final-gfx90a.json`, `final-dflash-gfx90a.json`, `verified-target-gfx90a.json` |
| Qualification | Synthetic end-to-end review and contradiction tests pass. Empty bundle rejected with 26 missing items | `missing.json` and [tests](tests/tiers/cpu/test_review.py) |

**P08–P10, original patch build.** Rebuilt from seven pinned inputs. The [raw digests](cdna2/data/upstream.lock.json) cover the 23 extracted files. The [backend lock](cdna2/data/backend.lock.json) covers the 22 modules for stock and E. Each named profile produced identical wheel and extracted site hashes twice on this toolchain. Every site passed inspection. The controller wheel SHA-256 is `590bfafb18f56c923522ce1b315bf57d5edeaa61888243eebed46bf36bf3de5b`. See `wheels.json` for the inventory. These are local reproducibility results. Upstream history and distribution rights remain unauthenticated.

| Profile | Wheel SHA-256 | Site SHA-256 |
|---|---|---|
| stock | `c60bbcb6442fb2ade3cce4247e7835e89834dc7f3bdb52ff55128bf09dfe8a82` | `638acfe19b170a4af1a33bc12f0eeb504a2a7cfbcc24fba3d629eae3b2348705` |
| graph-control A | `91d827e3563a4a020ce2d88d981272ae26e712776dcf8dea955e22d474a6404d` | `629c159babce517a878cc9899f4b9f9f57ecbb826a8333d9a118035a4f2ba85a` |
| measured E | `2268a92e022dd489818c649e21604a0c02b9be91f216113a08c953379806e1cf` | `330059d170d394485e1ebc1da8af2f53f99a5e3a489827ec2b7d53fb3c5a294b` |

## Historical offline builds

On 12 December 2026 the Windows build at `cbe7e0a` included the AMD modules in the source distribution. A second build from that archive matched the checkout build without a patch cache. The wheel, site and manifest matched for each profile. All 22 AMD files in each profile matched their earlier patch-built versions byte for byte. The controller, runtime lock and wheel metadata changed. Use a fresh build directory for this version.

| Profile | Wheel SHA-256 | Site SHA-256 |
|---|---|---|
| stock | `72fd233a682bce388b425417dea5c6153ec9719e29f088e81fb348be2d1af080` | `24953e90b62b0453f24354f9e961d9a184b3a7f1775b3fe3113a9ac4580c54d2` |
| graph-control A | `2ceb569ef428da1d59ea7b5d2b94c66e961cd21d196246e7b26285370758a169` | `4c2824d4103b9ba4dbda91d6daa346b785e90145fe0934320c3ee59b276bcb12` |
| measured E | `1782cb3ae64f1f3e4b8d6c3b42c605558ae61ebfa9411249fc6e682c66685410` | `9fb720deb3502fa38cdcf628182c836c9c328d200a5846b6338d05f6f712ee79` |

All three profiles passed the static checks for 3,745 pinned vLLM files and 80 imports. Windows and Ubuntu WSL each passed 213 CPU tests. Windows passed the 33 draft CPU tests. The offline compiler produced 22 gfx90a DSpark kernel variants from the measured site. These checks did not run a GPU.

## Serving and optimisation decisions

**P11.** On local CPU weights, DSpark accepted 14/14 counting, 1/14 prose and 3/14 code proposals. The separate greedy replay matched all 17, 4 and 6 committed tokens respectively. DFlash2 accepted 11/14 counting and 2/21 on its separate prose case with CPU greedy parity. All four normalised windows matched 7/7 versus 0/7 raw. See `dspark`, `greedy`, `dflash-*.json` and `spec-verified/simulation.json`. The prompts and number of steps differ. No comparative acceptance, speed, latency, HBM or graph claim follows. A simulated mismatch blocked graph progression.

**P12–P14.** The normal campaign retains early stops. The opt-in curve separates first use, invalid partial rates and complete overlapping cohorts. The mixed test starts two 1,024/256 streams before admitting 128/16 and 3,072/16 requests. It records scheduler windows, recomputation evidence, evictions, memory, gaps and prompt/output identity. It cannot establish service quality until live. Successful HTTP trials remain provisional. [Evidence review](cdna2/qualification.py) checks the full isolation matrix, original applications, independent scores and greedy IDs, both short modes and reviewed external evidence in addition to performance. Reviewer attestations must be checked against the source artifacts. Historical 37.66 tokens/s covers serial Mini on one MI210 only. No default promotion.

**P15–P17.** Historical `profileE-profile.json` attributes 6.8214 ms/token or 23.063% of summed decode kernel time to grouped experts and 58.028% of prefill. W13 already selects `r // REPEAT`. Eight Mini routes read about 34.2 MiB of distinct NVFP4 packed W13/W2 data plus block scales or 62.6 MiB MXFP8 per layer at one token before caching and repeated loads. This is layout arithmetic, not observed bus traffic. The three-wave tile screen keeps MXFP8 fixed. No traffic or scheduling measurement justifies epilogue fusion or persistent GEMM yet.

The historical 0.665 s E TTFT versus 1.948 s A lacks a current queue/CPU/emission breakdown. Capture-only evidence fails the replay check. E decode relative attention, split combine and prologue took 0.7817, 0.5880 and 0.4794 ms/token (2.643%, 1.988%, 1.621%). Removing all three from the additive kernel model would give about 1.067×. This optimistic calculation excludes overlap and host work. Prefill relative and prologue shares were 5.816% and 1.635%. No present memory-bound evidence supports vector loads or page reuse. Preserve the reduction and split plan until the P01 and P03 results are understood.

## Hardware and component boundaries

**P07/P18.** The 0015 PCIe issue affected RCCL 2.30.4 and older KFD with ROCm 10.0 userland. The supplied record gives no numeric host driver version or matched 10.1 speed comparison. Transport remains unset by default, scoped by trial, recorded at both ranks and matched before dependent TP2 runs. Synthetic XGMI, different-package, missing-link, single-die, failed-rank and overlap cases are covered. The [replica comparison](scripts/review-replicas.py) coordinates one shared four-stream workload across two isolated servers against TP2 and rejects unequal IDs. No device inference follows from the fixtures.

**P19.** The [Small estimate](cdna2/layouts.py) starts with 393,480,084,520 weight bytes. The publisher's 500 GB aggregate minimum is separate. Per-rank assumptions in bytes are 42,807,066,624 packed, 4,204,280,832 scales, 169,943,360 replicated router and denominators, 1,019,215,872 transient W13, 1,610,612,736 KV (16 × 4096, one KV head/rank), 2 GiB workspace, 1 GiB communication, remaining dense and vision tensors equally sharded to fully replicated, plus 10% fragmentation. All ranks tie at 60,703,241,594–77,276,877,049 bytes (56.5–72.0 GiB). The upper scenario exceeds 64 GiB. This is a sensitivity estimate without measured headroom. The isolated loader checked 2,176 sentinel slices across all 48 layers and eight ranks and 1,408 replicated gate, bias and denominator copies using the pinned default loader with a CPU copy substitute. See `backends.log` and `estimate.json`. The preflight binds configuration, sidecar and index, checks 24 shard headers and extents, but lacks trusted full payload digests.

**P20/P21.** The pinned Ergo layer-one header has ten checked tensors, two MXFP4 values per byte, 32-value scale blocks, 256 experts and top eight. Exact scale data is covered only within verified samples. Detailed synthetic fixtures separate weighting, routed rounding, shared addition and RMS. No calibrated activation contract, upstream Ergo target in the pin or supported serving path was established. DSpark metadata does not enable one. The installed parser is also untested. The pinned Inkling adjust_request TODO remains. In-memory marker changes triggered both the Ergo registration and parser warnings (`simulated-upstream.log`). Tokenizer-only constructed frames yielded one call for required, named and auto, zero for none (`tool-tokenizer.json`). Tests allow complete surrounding model prose and exercise a stricter future contract. No generated tool was executed or constrained decoding inferred.

**P22.** In the staged `loop.py`, lines 219–220 reduce attention into `attn_sconv`. `moe.py` line 275 reduces the expert result before `loop.py` line 282 passes it to `mlp_sconv` with addend, residual and stack ownership. Mixing precedes subsequent normalisation. The pinned `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` checks FlashInfer communication hooks. The campaign disables custom all-reduce. There is no adjacent reduction/RMS pair at these sites. Reject this fusion without modifying the fallback or claiming a fabric speed result. Reopen only after a model-order change, supported implementation and verified stock TP2.
