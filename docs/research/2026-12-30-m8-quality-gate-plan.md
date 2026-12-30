# Milestone 8 numerical quality gate plan · 30 December 2026

**Predeclared offline plan for #181.** This fixes the ADR 0002 and #105
comparison for Milestone 8 disaggregated workloads before any candidate
output is examined. It adds no runtime code, changes no serving default, no
decoder and no publisher precision, and makes no performance claim. The plan
is committed before the candidate job is submitted or run.

## Scope and workload status

| Workload | Status in this gate |
|---|---|
| Nano direct P/D through the pinned vLLM 0.35 proxy and `MooncakeConnector` (#177 qualified path, target-only depth 0, two MI210 nodes over RDMA `mlx5_0`) | **Evaluated** with the predeclared fixtures below. |
| Nano combined P/D + Mooncake Store offload (`MultiConnector`, #178) | **Blocked.** #178 is not merged and its device qualification is pending (job 12949). This gate does not depend on or modify unmerged #178 code or its harness. Follow-up: after #178 merges, apply this same pin to the combined workload with both direct P/D and Store byte/reuse evidence. |
| Mini P/D + Store with official DSpark (#179) | **Blocked.** #179 is blocked on #178; Mini has only contract/component evidence and no qualified P/D/offload device path or complete #105-equivalent held-out natural-generation suite. Existing Mini quality scripts (`scripts/mini_quality.py`, strict Mini teacher gap `< 0.02` nat and official DSpark configuration) must be extended to a separate workload-specific held-out protocol before any claim. Publisher DSpark/precision remain unchanged; no Mini quality or timing claim is made. |
| Nano MTP depth 1/2 P/D | **Out of scope** of this pin (only target-only depth 0 is device-qualified by #177). Official native MTP and publisher precision remain unchanged and are not silently disabled in serving; #177/#178 record the depth 1/2 device limits. |
| Flash, MI250, GPU-direct, SSD/NVMe, TCP | Out of scope; no claim. |

No serving default, checkpoint, decoder, precision, `configs/nano-4k.yaml`,
reference path or Mooncake opt-in posture changes. The strict
non-disaggregated reference remains the control and fallback.

## Locked identity and controls

- Source/runtime: `origin/main` `2fee4134e9a518804e05c4445b3f74ed11b3394d`
  (#177 merged); fresh clean `git archive` SIF and wheel/kit from that commit;
  pinned vLLM 0.35.0 at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`, PyTorch
  `2.13.0+rocm10.1.0`, Mooncake ROCm `0.3.14`, checkpoint
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` revision
  `734979ee6f2e51b194a223139ce58b00f7a6dde2`, locked Tekken tokenizer.
- Control R: non-disaggregated reference on node A, unchanged
  `configs/nano-4k.yaml` (BF16, TP1/PP1, eager, 4,096 context, 512-token
  chunks, two slots, prefix caching off, no Mooncake flags or
  `kv_transfer_config`, target-only depth 0).
- Candidate C: direct P/D on nodes A/B with the #177 settings: same config
  plus only `enable-prefix-caching: true` and
  `prefix-caching-hash-algo: sha256_cbor`, Mooncake opt-in flags,
  `CDNA2MooncakeConnector` producer on A and consumer on B, RDMA
  `mlx5_0`, `kv_load_failure_policy=fail`, and the upstream proxy.
- Both arms are run inside the pinned SIF, one exclusive MI210 per node, one
  request at a time, no timing claim. Local prefix caches are reset between
  every measured request (the vLLM 0.35 dev `/reset_prefix_cache` endpoint,
  enabled only in this untimed private qualification run). This prevents the
  candidate's enabled prefix cache from satisfying the free request from the
  teacher request on the same prompt and verifies fresh transfer each time.
- Private instrumentation only: vLLM `--enable-trace-replay` forces the
  declared 32 teacher tokens while leaving the raw logits and log-probability
  computation unchanged. A mounted private `sitecustomize` hook records raw
  FP32 logits, actual forward input IDs/positions, and per-row CPU-verified
  router IDs/gains/mixed hashes on both arms; it does not alter model weights,
  arithmetic, dispatch or serving defaults. The same hook and server flags
  are present on both arms; the candidate additionally has its #177 Mooncake
  settings.

## Fixtures and sample counts

Fixtures are the frozen #105 `nano-quality-v2` answer-protocol fixtures from
`scripts/nano_quality.py`, regenerated from the locked tokenizer. Both full
inventory digests were reproduced before candidate capture:

- Calibration (16 inputs): `08b332d33879ea0c9cc0bb3a41f0ebecbfcd596d90450b8c1c394aac269ca4cc`
- Held out (352 inputs): `9712f0c744c9ab8540cf9127b1b781208c6c0704f19cc2a607ad99c0649eba94`

The #105 v2 seeds, 32-token teacher labels, natural-generation caps
(1,024 short / 512 retrieval), grading rules and 0.10 nat chosen-token bound
are unchanged.

### Split A · calibration (16 prompts, all four slices)

All four calibration prompts per slice (zero-based indices 0–3) are evaluated.
Reference A/A runs each prompt twice in one fresh reference worker with cache
reset before every request; the candidate P/D arm runs each prompt once
(teacher + free), also after cache reset.

| Slice | Count | Prompt tokens | Fixture digests (indices 0–3) |
|---|---:|---:|---|
| prose | 4 | 49–50 | `35fd6b254b4f19d4fce0d5ed3aaae5e40cebfe65b7854b7a44961221c30b9053`, `e0eaff0b7174380a4ba840fb953d54698e7023c44d31a9434aae6c19ced34a78`, `c504b0d79077b09b3d0fecc31132e674b5e215f8923c6e3ce12091000fa945be`, `757394408482980bf72be8d4d786abde34307469ec507f12cb03decd0dcb177d` |
| code | 4 | 55 | `5b456307dcfddc094f98217e6b6ec423de30203cc51f8c2585e14a8969aca45b`, `fd2cdc6fe7d4bca808b7fe352fa13b0f2355621aa5952fbd50f35375e2b74f80`, `09ab805b0a6221d4a68292e73b5de0660c3d5e6ac342b26b16d7d5a313c8cc11`, `84c6ca39a8a516eac8050f8f812e0c5f3dc81c2a2495010a21911c434a2e4d8e` |
| reasoning | 4 | 53 | `9634db5f47f15473cbd0b9e247b237a0de9e2c1a301736ec588d7bf6069e75f0`, `f5a5ac06d2624a469430ae5bf80c5c0f265fa2e07cb06b911addbec1e03959ad`, `c1079ef6017606f84dc1ffb2b79289a4c211ef201c4b811e45bb4884e539de84`, `867918724af15b2f8df0f231f00fcff564921acd1ad527b17f7a78ee9cfce40b` |
| retrieval | 4 | 3,584 | `663a786ec7e8f7598554cbf43709d4755830bebb319b5d49555647b0400d67c2`, `96cc016df6f250bd0d7a780399583fcd1187fdb3f5626469b20a0ec9ccbd0652`, `e6793b343e33eaa0535b8e6a096679e1f54c02ae84a815b0d9aa4006a4cc4b8b`, `2a943c92280a414fd4002f77e1d1567ef8095263f0dc805ee6cddea2be020d40` |

### Split B · held-out screen (8 prompts, two per slice)

Only zero-based held-out indices 0 and 1 per slice are predeclared for this
bounded run (never calibration or tuning prompts). One reference pass and one
candidate P/D pass per prompt use the same criteria as Split A.

| Slice | Count | Fixture digests (indices 0, 1) |
|---|---:|---|
| prose | 2 | `447a19b2b82ccbd5cee89e2556a0f0bdd9725be3cace68528d5232ee0ae5c313`, `0cfc7d2756b578fcb33b41907f3cadef4608ee6ad3f3238ea7b5494b572184b8` |
| code | 2 | `c3ad4d83240a829cc00a9f104befecb4a1b2d30ddf38cac665ce327b68796ad1`, `429e24d41287c69774b6e460f086af1eaca5f27698a2691bae3c054797cb2480` |
| reasoning | 2 | `c4b3d166ac20a3e7ec4960ca088a432a27c6715e7dd65bdd4e4cfced45b98e29`, `b00df811c6d3781f7986a7d615a677480365ccb9e552c889029dc9490509c7ee` |
| retrieval | 2 | `accc5735d5dd713df1d6eece4aca9660fafb4893c72001c6beebd6d200a6ab93`, `b8c931e7de80d8dd2af225552e242df21e56efb4316ca8037b5eb5c5c91b50e0` |

Total predeclared matrix: **24 prompts × 2 arms** (reference A/A adds 16
calibration repeats) = 768 teacher positions plus free generations. Raw
fixture prompts, token histories, logits and individual answers stay private
outside Git; only aggregate results and hashes are published.

### Transfer-path coverage (Nano block size 1,408 tokens)

Nano's contracted Mooncake packed block size is 1,408 tokens. Prompts shorter
than one full block (prose, code, reasoning calibration/screen prompts) still
run through the proxy and connector contract, but no whole KV block is
transferable; decode recomputes the short prompt locally. The 3,584-token
retrieval prompts contain two full blocks and exercise the cross-node P→D KV
transfer. For every candidate request the driver records P and D metric
deltas: the retrieval teacher/free requests must show positive P transfer
bytes/descriptors and D `external_kv_transfer > 0`, `local_cache_hit = 0`,
`failed_recvs = 0`, and `local_compute` limited to the pinned Mamba boundary
token(s); short prompts are recorded as local-compute paths. A retrieval
request falling back to full local recompute is a gate failure, not a pass.
This screen therefore has transfer-path coverage on both calibration and
held-out retrieval prompts, not on every short prompt.

The complete #105 held-out inventory is 88 prompts per slice (352 total).
Split B is intentionally a screen, not the full #105 held-out study. Its
sample size gives no useful zero-failure uncertainty bound (for n=2 per slice
with 95% familywise Bonferroni, `1-(0.05/4)^(1/2)=0.888`); it cannot support a
claim of #105 held-out acceptance or a performance claim. The full #105
held-out study remains a documented blocker/gate item for #181 if not run.

## Fixed numerical and exact-invariant limits (not relaxed)

Every predeclared paired prompt applies the existing #105 limits unchanged:

- Full-vocabulary FP64 comparison of 32 teacher next-token distributions:
  mean KL ≤ `0.0001` nat, worst KL ≤ `0.001` nat, mean top-ten overlap
  ≥ `98%`, at least `8` shared top IDs on every row, absolute teacher and
  reference-winner log-probability error ≤ `0.10` nat, absolute relative
  perplexity change ≤ `0.5%`, zero top-one flips at reference margin
  ≥ `0.05` nat, and near-tie flips within the declared margin.
- Pooled slice p99 absolute teacher chosen-token error ≤ `0.05` nat and near
  flips ≤ `0.1%` of positions. Investigate every flip and outlier; high-margin
  flips are vetoes.
- Free generation: identical raw greedy token IDs, finish/stops and answer
  grades; maximum absolute chosen log-probability gap over the common prefix
  ≤ `0.10` nat; actual forward history matches the prompt plus committed
  prefix, with at most the one verified terminal EOS forward after an early
  natural stop.
- Exact Nano reference checks: sealed 5×8 and 5×64 references remain
  max-absolute-gap ≤ `0.10` nat; 0.10 nat remains the reference chosen-token
  bound. Official Nano native MTP and publisher precision remain unchanged.
- ADR 0002 invariants: nonfinite values, invalid indices, wrong masks, stale
  state/replay, cross-request leakage or rollback failure stop the gate.
  For identical router scores every routed row must pass the independent AVX2
  CPU dispatch check and have identical selection, tie order, gains and
  combined BF16 mixture; **zero route/gain/mixture changes** are accepted for
  this transport comparison.
- Calibration A/A: both unchanged-reference passes must have identical
  unnormalized raw logits (`torch.equal`), free tokens/scores/stops/grades
  and route/gain/mixture hashes, with zero free score gap.
- Calibration coverage (#105 v2): at least `3/4` natural correct reference
  answers per slice (prose requires nonempty visible answer plus EOS; code,
  reasoning and retrieval require the correct leading integer plus EOS).
  Shared wrong answers are recorded and earn no coverage credit.
- Rollback: after stopping P/D/proxy, a fresh reference worker with Mooncake
  disabled, no transfer configuration and unchanged reference YAML repeats
  sealed checks and a reference fixture with exact parity to R1.

## Declared gate decisions

- **G0 reference/artifact gate:** fresh clean artifacts and checks, sealed
  reference 5×8/5×64, and fresh rollback pass.
- **G1 calibration controls:** all 16 reference A/A pairs exact and all route
  invariants pass; calibration coverage meets the 3/4 floor per slice.
- **G2 Nano direct-P/D calibration quality:** every calibration prompt passes
  all limits above and all route/history invariants; any failure fails G2.
- **G3 held-out screen:** every predeclared H8 prompt passes the same limits
  and invariants. Because n=2 per slice is below the #105 88/slice floor, G3
  is reported as a screen only, never as full held-out acceptance.
- **G4 full #105 held-out acceptance & Milestone 8 workload coverage:**
  **blocked** until the full 88/slice held-out set is run and combined
  offload (#178) / Mini (#179) have their own predeclared quality evidence.
  Missing full coverage or a pending GPU allocation leaves this gate
  incomplete; no threshold may be relaxed and no quality pass may be
  fabricated.
- Combined/offload and Mini blockers are recorded above. **Until G0–G4 all
  pass, #181 cannot report the overall gate as passed, and #182 must not
  report claimable performance timings; any early timing remains diagnostic
  only.**
