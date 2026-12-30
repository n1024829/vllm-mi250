# When does KQ16 beat Q8 on a shared Mini history? · 30 December 2026

**Keep Q8 as the general candidate. Take explicit-FMA KQ16 forward for
heavily shared histories.** With four active requests and eight queries
each, the first tested prefix to clear the 5% screen was 6,144 of 8,192
pages (196,608 of 262,144 tokens). KQ16 saved 5.6% there and 16.7% at
full sharing. Private pages cost KQ16 about 20.5% more time even when they held
identical values. Use Q16 for reference and rollback.

This [predeclared component study](https://github.com/n1024829/vllm-mi250/issues/293#issuecomment-8215278841)
extends [job 12895](https://github.com/n1024829/vllm-mi250/blob/494e3962b3c7593b375f3cc0f75130f3feab60fd/docs/research/2026-12-29-mini-reader-mi210.md#matched-schedules-on-30-december).
Synthetic MI210 results only. The historical comparison and natural KQ16
still fail exactness. All KQ16 results below use explicit FP32 FMA.

## What changes the decision

- **Depth.** KQ16 lost all 24 pairs at 50% sharing. At 62.5% it won all
  24 but saved just 2.4%. At 75% the paired saving was 0.305–0.424 ms,
  rising to 0.976–1.106 ms at 100%. Every higher tested dense level
  passed, including a final tile with one shared and one private page.
  We did not interpolate a threshold.
- **Physical pages.** The independent and replicated private controls
  gave nearly identical total ratios (1.2044 and 1.2045). Sorting each
  request's physical prefix pages or changing the query and bias seed
  preserved the dense decision at the four repeated points. The weakest
  passing order median for that second seed was 0.9492, close to the limit.
- **Who shares.** At full depth, two pairs (AABB or ABAB) and three
  readers plus a fourth private reader (AAAB) all favoured Q8 by median.
  The same count of unique pages gave different costs. A page count
  alone cannot predict the winner. No hardware cache counters were taken.
- **Live rows.** With 8/1/7/0 queries in the same 32 reserved rows, KQ16
  passed at 50% sharing, saving 7.0%. The reader alone already favoured
  KQ16 there (ratio 0.9010), while the dense reader favoured Q8. At zero
  sharing the ragged component saving fell to 3.6%. Row counts and the
  number of active requests changed together. Neither the empty lane nor
  a particular cache effect has been isolated as the cause.

## Paired diagnostic timings

The [probe](../../scripts/mini_reader_sharing.py) used two fresh processes
and Triton caches, forward then reverse case order. Each comparison used
12 synchronised pairs of five warm graph replays per pass, alternating
AB and BA. Compute medians within each pass and launch order, then take
the median of those four medians. Ratios use the individual paired times.
A screen requires all four median ratios at most 0.95, at least nine wins
in each pass and the slowest candidate order median below the fastest
baseline order median. Apply the rule before rounding.

Each number after a case name counts shared 32-token pages. The dense
sweep aliases the same physical prefix across all four requests. Other
than the independent control, we copy the first request's prefix values
to private pages before aliasing. Letters identify which requests alias
one another at full depth. Every suffix stays private. The original seed
is 1219, the alternate query and bias seed is 1230.

### KQ16 against Q8

Times are total component ms in the direct pair. Forward and reverse show
Q8-first / KQ16-first median time ratios (KQ16 divided by Q8). Range spans
all 24 ratios. Wins count lower KQ16 times. KQ16 passed 12 of 25 maps.
The largest within-pass shift between order medians was 0.0110.
No order reversed the median winner. Individual pairs sometimes crossed
the screen boundary, including at 6,144 pages.

| Map | Q8 | KQ16 | Ratio | Forward | Reverse | Range | Wins | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| independent | 8.389 | 10.102 | 1.2044 | 1.2047 / 1.2051 | 1.2041 / 1.2017 | 1.1918–1.2114 | 0 | no |
| dense-0 | 8.385 | 10.102 | 1.2045 | 1.2046 / 1.2107 | 1.2033 / 1.2043 | 1.1931–1.2132 | 0 | no |
| dense-2048 | 7.407 | 8.439 | 1.1401 | 1.1399 / 1.1423 | 1.1403 / 1.1367 | 1.1332–1.1575 | 0 | no |
| dense-4096 | 6.799 | 7.001 | 1.0292 | 1.0290 / 1.0316 | 1.0280 / 1.0293 | 1.0210–1.0370 | 0 | no |
| dense-5120 | 6.595 | 6.444 | 0.9762 | 0.9775 / 0.9848 | 0.9730 / 0.9749 | 0.9694–0.9886 | 24 | no |
| dense-6144 | 6.454 | 6.094 | 0.9440 | 0.9479 / 0.9457 | 0.9404 / 0.9423 | 0.9344–0.9528 | 24 | yes |
| dense-7168 | 6.366 | 5.686 | 0.8933 | 0.8949 / 0.8948 | 0.8917 / 0.8882 | 0.8821–0.8992 | 24 | yes |
| dense-7680 | 6.333 | 5.460 | 0.8625 | 0.8688 / 0.8637 | 0.8613 / 0.8604 | 0.8555–0.8846 | 24 | yes |
| dense-8191 | 6.296 | 5.252 | 0.8349 | 0.8360 / 0.8378 | 0.8310 / 0.8338 | 0.8294–0.8447 | 24 | yes |
| dense-8192 | 6.295 | 5.251 | 0.8332 | 0.8383 / 0.8318 | 0.8346 / 0.8317 | 0.8248–0.8446 | 24 | yes |
| AABB | 6.531 | 6.991 | 1.0703 | 1.0701 / 1.0755 | 1.0596 / 1.0706 | 1.0473–1.0913 | 0 | no |
| ABAB | 6.523 | 6.620 | 1.0161 | 1.0254 / 1.0167 | 1.0155 / 1.0107 | 0.9979–1.0314 | 1 | no |
| AAAB | 7.008 | 7.592 | 1.0832 | 1.0832 / 1.0854 | 1.0832 / 1.0803 | 1.0781–1.0902 | 0 | no |
| ordered-0 | 8.339 | 10.183 | 1.2210 | 1.2223 / 1.2221 | 1.2198 / 1.2199 | 1.2107–1.2318 | 0 | no |
| ordered-4096 | 6.766 | 6.997 | 1.0342 | 1.0338 / 1.0345 | 1.0317 / 1.0350 | 1.0280–1.0445 | 0 | no |
| ordered-6144 | 6.431 | 5.974 | 0.9299 | 0.9299 / 0.9299 | 0.9255 / 0.9360 | 0.9170–0.9414 | 24 | yes |
| ordered-8192 | 6.271 | 5.177 | 0.8260 | 0.8269 / 0.8231 | 0.8286 / 0.8251 | 0.8196–0.8350 | 24 | yes |
| alternate-0 | 8.442 | 10.204 | 1.2079 | 1.2079 / 1.2112 | 1.2061 / 1.2079 | 1.1952–1.2224 | 0 | no |
| alternate-4096 | 6.802 | 6.985 | 1.0270 | 1.0234 / 1.0298 | 1.0250 / 1.0291 | 1.0182–1.0388 | 0 | no |
| alternate-6144 | 6.446 | 6.082 | 0.9436 | 0.9430 / 0.9442 | 0.9429 / 0.9492 | 0.9358–0.9543 | 24 | yes |
| alternate-8192 | 6.274 | 5.253 | 0.8368 | 0.8384 / 0.8355 | 0.8360 / 0.8377 | 0.8277–0.8448 | 24 | yes |
| ragged-0 | 7.362 | 7.100 | 0.9641 | 0.9625 / 0.9600 | 0.9696 / 0.9657 | 0.9586–0.9729 | 24 | no |
| ragged-4096 | 6.956 | 6.477 | 0.9304 | 0.9281 / 0.9268 | 0.9334 / 0.9328 | 0.9223–0.9362 | 24 | yes |
| ragged-6144 | 6.828 | 6.161 | 0.9024 | 0.8990 / 0.8982 | 0.9085 / 0.9058 | 0.8958–0.9141 | 24 | yes |
| ragged-8192 | 6.745 | 5.804 | 0.8600 | 0.8564 / 0.8519 | 0.8689 / 0.8636 | 0.8507–0.8717 | 24 | yes |

### Each candidate against Q16

Both candidates passed all 25 maps, each winning 600 of 600 total pairs.
Cells give reader / total ms. Total includes scratch preparation, both
head slices, merge and gating. Q16 times come from the Q8 pair. Each
candidate has its own Q16 comparison, so its time can differ slightly
from the table above. Parentheses span the four total ratio order medians.

| Map | Q16 | Q8 | KQ16 | Q8 / Q16 | KQ16 / Q16 |
|---|---:|---:|---:|---:|---:|
| independent | 12.021 / 14.514 | 7.163 / 8.382 | 9.002 / 10.098 | 0.5774 (0.5766–0.5783) | 0.6958 (0.6933–0.6986) |
| dense-0 | 12.022 / 14.517 | 7.118 / 8.391 | 8.872 / 10.077 | 0.5781 (0.5778–0.5782) | 0.6943 (0.6935–0.6954) |
| dense-2048 | 12.023 / 14.517 | 6.079 / 7.405 | 7.022 / 8.439 | 0.5102 (0.5091–0.5110) | 0.5813 (0.5803–0.5825) |
| dense-4096 | 12.026 / 14.517 | 5.534 / 6.794 | 5.651 / 7.018 | 0.4680 (0.4664–0.4705) | 0.4834 (0.4805–0.4840) |
| dense-5120 | 12.031 / 14.518 | 5.350 / 6.590 | 5.153 / 6.460 | 0.4541 (0.4516–0.4565) | 0.4449 (0.4441–0.4461) |
| dense-6144 | 12.028 / 14.519 | 5.217 / 6.447 | 4.773 / 6.086 | 0.4441 (0.4419–0.4463) | 0.4191 (0.4181–0.4199) |
| dense-7168 | 12.026 / 14.519 | 5.128 / 6.360 | 4.369 / 5.691 | 0.4382 (0.4357–0.4401) | 0.3919 (0.3913–0.3929) |
| dense-7680 | 12.026 / 14.520 | 5.086 / 6.318 | 4.149 / 5.467 | 0.4352 (0.4331–0.4374) | 0.3767 (0.3744–0.3772) |
| dense-8191 | 12.025 / 14.521 | 5.043 / 6.279 | 3.958 / 5.255 | 0.4325 (0.4308–0.4336) | 0.3620 (0.3607–0.3632) |
| dense-8192 | 12.029 / 14.519 | 5.042 / 6.275 | 3.952 / 5.251 | 0.4322 (0.4312–0.4339) | 0.3618 (0.3608–0.3625) |
| AABB | 12.029 / 14.520 | 5.294 / 6.525 | 5.593 / 6.989 | 0.4492 (0.4475–0.4514) | 0.4815 (0.4790–0.4829) |
| ABAB | 12.026 / 14.519 | 5.289 / 6.518 | 5.284 / 6.614 | 0.4490 (0.4472–0.4509) | 0.4555 (0.4531–0.4574) |
| AAAB | 12.028 / 14.520 | 5.734 / 7.009 | 6.392 / 7.612 | 0.4827 (0.4819–0.4835) | 0.5244 (0.5211–0.5253) |
| ordered-0 | 11.864 / 14.359 | 7.081 / 8.337 | 8.953 / 10.217 | 0.5806 (0.5794–0.5816) | 0.7117 (0.7096–0.7128) |
| ordered-4096 | 11.874 / 14.363 | 5.509 / 6.766 | 5.633 / 6.978 | 0.4712 (0.4697–0.4721) | 0.4860 (0.4856–0.4871) |
| ordered-6144 | 11.880 / 14.362 | 5.199 / 6.425 | 4.675 / 5.994 | 0.4473 (0.4457–0.4486) | 0.4172 (0.4160–0.4188) |
| ordered-8192 | 11.876 / 14.361 | 5.025 / 6.255 | 3.899 / 5.167 | 0.4355 (0.4351–0.4366) | 0.3599 (0.3594–0.3608) |
| alternate-0 | 12.022 / 14.517 | 7.059 / 8.458 | 8.784 / 10.213 | 0.5825 (0.5813–0.5837) | 0.7036 (0.7029–0.7045) |
| alternate-4096 | 12.027 / 14.520 | 5.540 / 6.796 | 5.670 / 6.983 | 0.4680 (0.4668–0.4691) | 0.4809 (0.4790–0.4825) |
| alternate-6144 | 12.029 / 14.519 | 5.213 / 6.442 | 4.768 / 6.086 | 0.4438 (0.4423–0.4448) | 0.4193 (0.4178–0.4215) |
| alternate-8192 | 12.023 / 14.520 | 5.027 / 6.259 | 3.945 / 5.235 | 0.4311 (0.4304–0.4325) | 0.3607 (0.3598–0.3620) |
| ragged-0 | 8.538 / 10.482 | 5.335 / 7.352 | 5.081 / 7.094 | 0.7012 (0.7003–0.7024) | 0.6769 (0.6752–0.6791) |
| ragged-4096 | 8.537 / 10.478 | 4.938 / 6.952 | 4.454 / 6.473 | 0.6635 (0.6619–0.6642) | 0.6179 (0.6158–0.6201) |
| ragged-6144 | 8.538 / 10.482 | 4.812 / 6.824 | 4.136 / 6.166 | 0.6510 (0.6505–0.6520) | 0.5886 (0.5848–0.5901) |
| ragged-8192 | 8.535 / 10.476 | 4.714 / 6.738 | 3.754 / 5.808 | 0.6429 (0.6424–0.6446) | 0.5543 (0.5482–0.5571) |

Isolated merge medians spanned 0.612–0.615 ms per dense slice and
0.342–0.346 ms per ragged slice. The separate gate took 14.7–16.5 µs.
A scalar-fill replay took 7.9–8.5 µs, a proxy for launch cost with no
subtraction. Peak bytes were 5,123,106,304 allocated and 5,140,119,552
reserved during timing, 7,350,672,896 allocated during validation.
Scratch was 814,173,696 bytes per reused slice. The fixture reserves
private pages even at full sharing, so it cannot measure serving capacity.

## Exact checks and dispatch

Both passes matched Q16 bitwise on all maps, including both four-KV-head
slices, FP32 partials, masses, merged values, LSE and gated BF16 outputs.
The four logical fixtures retained distinct output hashes. The independent
and dense hashes matched job 12895. All 120 reduced trace comparisons
across both passes agreed with the control, including the reference score
rounding order. Poison, padding, wrong-page injection, page replacement,
stale replay, isolation, shrink and Q16 restoration checks passed before
timing. Timed replay and post-timing rollback passed too.

Both passes used the same ten verified code objects as in the schedule
run of 12895. The timing graphs used the plain readers. No fallback.
All three used 128 physical splits, 4,109 logical tiles, 2,048 workgroups
per slice, four wave64s per workgroup, one stage, 16 KiB LDS, zero VGPR
spills and zero fixed private scratch. Q16 kept its original grid and
full clear. Both candidates placed requests adjacently and cleared only
unwritten partials. The table counts static instructions.

| Reader | HSACO SHA-256 prefix | BF16 MFMA | VGPR / SGPR / SGPR spills | Global dwordx4 loads / stores |
|---|---|---|---|---|
| Q16 | 7b33b86b2c97 | 48 × 32×32×8 | 205 / 100 / 23 | 12 / 8 |
| Q8 | 39c244facc21 | 48 × 16×16×16 | 126 / 86 / 0 | 10 / 4 |
| Explicit KQ16 | 7ea47e9d425c | 32 × 16×16×16 | 128 / 68 / 0 | 10 / 4 |

## Reproduce

Slurm 12946 completed with exit 0:0 in 509 seconds on one MI210 gfx90a
(104 CUs, 68,702,699,520 bytes), bringing the two studies to 1,307 GPU
seconds including the original failed run. The job used four CPUs and
one node. No speculation, model load or serving changes. The compiler
used opt-in global loads for all arms. Default lowering is unmeasured.

- [Tested revision](https://github.com/n1024829/vllm-mi250/tree/ecbcbb5a103785ee126b7499456dca26c76fe624) with three hash-checked diagnostic modules from [#154](https://github.com/n1024829/vllm-mi250/pull/154). These match the modules merged at 494e396.
- Image `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`
- SIF SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Private plugin wheel SHA-256 `e2d28d59eb69fbab2df57407356e1cdd3b9b2fe906c178d26193d56cef3d71b2`
- Installed site `1cc0c1fea2ba26d6b362014f7ad9822e0cd9593f239993bb8045bfa95cb3c3e4`
- HIP 7.16.26385, torch 2.13.0+rocm10.1.0, Triton 3.8.0+git669b31ac.rocm10.1.0, vLLM 0.35.0+rocm101. ROCm reported using a system-memory queue ring in both passes.

In a full clone, set TREE, INPUTS and OUT to three fresh private paths. Use
the pinned image inside an `sbatch --partition=MI210` allocation. Mount
the tree and inputs read-only and use a private writable OUT. Run the
two probes serially with no other workload on the GPU.

~~~bash
set -euo pipefail
umask 077
mkdir "$TREE" "$INPUTS" "$OUT"
git archive ecbcbb5a103785ee126b7499456dca26c76fe624 | tar -xf - -C "$TREE"
probe=494e3962b3c7593b375f3cc0f75130f3feab60fd
for name in device lab clear; do
    git show "$probe:scripts/mini_reader_$name.py" > "$INPUTS/mini_reader_$name.py"
done
git show 9aefc3d0e7c9b8ec497bd8c2406138d0fb639452:plugin/profiles/mini_parity/ops/attention.py > "$INPUTS/attention.py"
~~~

Inside the allocation use absolute private directories and the pinned
offline build dependencies. Install the wheel before adding the probe
modules, as in the submitted job.

~~~bash
set -euo pipefail
export SOURCE_DATE_EPOCH=1798416000 PYTHONDONTWRITEBYTECODE=1
export AMDGCN_USE_BUFFER_OPS=0 VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default
export VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$OUT/cache" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor"
export VLLM_CACHE_ROOT="$OUT/vllm" HF_HOME="$OUT/hf" HF_HUB_OFFLINE=1
cp -R "$TREE" "$OUT/repo"
cd "$OUT/repo"
python -m pip wheel --no-index --no-deps --no-build-isolation --no-cache-dir -w "$OUT/dist" .
sha256sum "$OUT"/dist/*.whl
python -m pip install --no-index --no-deps --target "$OUT/site" "$OUT"/dist/*.whl
export PYTHONPATH="$OUT/site:$PWD"
cp "$INPUTS"/mini_reader_{device,lab,clear}.py scripts/
for pass in forward reverse; do
    args=()
    if [[ "$pass" == reverse ]]; then args+=(--reverse); fi
    TRITON_CACHE_DIR="$OUT/cache-$pass" python -u -m scripts.mini_reader_sharing \
        "$INPUTS" "$OUT/code-$pass" "${args[@]}" > "$OUT/$pass.jsonl"
done
~~~

### Check and reduce the two receipts

Verify Slurm completion, the wheel, device identity and generated code
before using these numbers. This read-only calculation prints case,
phase, pair, two times, median ratio, four order medians, range, wins
and screen decision. Use Python with assertions enabled.

~~~bash
python - "$OUT/forward.jsonl" "$OUT/reverse.jsonl" <<'PY'
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import median

from scripts.mini_reader_sharing import ARMS, CONTROLS, PROBE, plan

cases = [c.name for c in plan()]
results = {}
for i, path in enumerate(sys.argv[1:]):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.startswith("{")]
    assert rows[0]["amd_buffer_ops"] is False and "MI210" in rows[0]["device"]
    code = {r["sha256"]: r for r in rows if r["kind"] == "code"}
    for sha in code:
        binary = Path(path).parent / ("code-" + Path(path).stem) / sha / "kernel.hsaco"
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == sha
    if i == 0:
        identity, binaries = rows[0], code
    assert rows[0] == identity and code == binaries and len(code) == 10
    assert rows[1] == dict(kind="comparison", source=PROBE, arms=list(ARMS), reverse=bool(i))
    assert rows[-1]["kind"] == "complete" and rows[-1]["cases"] == len(cases)
    assert not any(row.get("diff") for row in rows)
    maps = [row for row in rows if row["kind"] == "map"]
    assert [r["case"] for r in maps] == (cases[::-1] if i else cases)
    if i == 0:
        controls = rows[-1]["controls"]
    assert rows[-1]["controls"] == controls and CONTROLS.items() <= controls.items()
    assert all(r["digest"] == controls[r["group"]] for r in maps)
    for case in maps:
        sub = [r for r in rows if r.get("case") == case["case"]]
        replay = [r for r in sub if r["kind"] == "replay"]
        assert [r["arm"] for r in replay if r["digest"] == case["digest"]] == list(ARMS)
        slices = [r for r in sub if r["kind"] == "slice"]
        assert [(r["offset"], r["arm"]) for r in slices] == [(o, a) for o in (0, 4) for a in ARMS]
        for r in slices:
            name = "control" if r["arm"] == "control" else r["arm"].split("+")[0] + "_near"
            assert code[r["code"]]["name"] == "_reader_" + name
    for row in rows:
        if row["kind"] != "timing":
            continue
        a, b = row["a"], row["b"]
        pairs = row["pairs"]
        assert len(pairs) == 12
        for j, p in enumerate(pairs):
            assert list(p) == ([b, a] if j % 2 else [a, b])
            assert all(math.isfinite(x) and x > 0 for x in p.values())
        assert row["ratios"] == [p[b] / p[a] for p in pairs]
        runs = results.setdefault((row["case"], row["phase"], a, b), [])
        assert len(runs) == i
        runs.append(pairs)
assert set(results) == {(c, p, a, b) for c in cases for p in ("reader", "total")
                        for a, b in combinations(ARMS, 2)}
for (case, phase, a, b), runs in results.items():
    assert len(runs) == 2
    orders = [run[j::2] for run in runs for j in (0, 1)]
    x, y = ([median(p[k] for p in g) for g in orders] for k in (a, b))
    r = [median(p[b] / p[a] for p in g) for g in orders]
    ratios = [p[b] / p[a] for run in runs for p in run]
    wins = [sum(p[b] < p[a] for p in run) for run in runs]
    passed = max(r) <= 0.95 and min(wins) >= 9 and max(y) < min(x)
    print(case, phase, a, b, median(x), median(y), median(r), *r,
          min(ratios), max(ratios), *wins, passed)
PY
~~~

## Next decision and rollback

Advance tuned Q8 and the heavily shared explicit KQ16 case to a separate
[ADR 0002](../decisions/0002-numerical-qualification.md) investigation.
Keep KQ32 retired. First replay held-out, model-derived page maps and
operands with actual live row counts, if available. Allow roughly 3–6
GPU minutes for two paired passes on a small set. About 1 ms per fully
shared component is at stake versus Q8. Even the sign could change on
different request mixes or compiler settings. Establish whether the
workload actually encounters these layouts before testing a dispatch rule.

The strict teacher gap below 0.02 nat, model parity, recurrent drift,
capacity and serving speed remain unmeasured. To roll back, discard
private graphs, caches and scratch and replay unchanged Q16. No runtime
or production defaults changed.
