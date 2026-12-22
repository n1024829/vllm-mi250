"""Offline Triton specialisations. No torch device lookup or model loading."""

import json
import os
import re
import subprocess
import sys

from vllm_cdna2.models.mistral5_nano.kernel_search import BASELINE, CHOICES, EXPERTS, WIDTHS


def signatures(choice):
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
    from vllm_cdna2.models.mistral5_nano.ordered_device import _step
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    if choice.op == "gdp":
        for j in range(3):
            yield (
                _step,
                dict(M="*fp32", Key="*fp32", V="*bf16", Beta="*fp32", Dst="*fp32"),
                dict(J=j, DIVIDE=False),
            )
    elif choice.op in EXPERTS:
        k, n, repeat = EXPERTS[choice.op]
        yield (
            _expert_four,
            dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16"),
            dict(K=k, N=n, REPEAT=repeat, B=choice.tile, TILED=False, STORAGE=0),
        )
    else:
        for width in WIDTHS:
            if choice.op == "score":
                yield _score, dict(Q="*bf16", Rows="*fp32", S="*fp32", Lengths="*i32"), dict(N=width)
            else:
                yield _mix, dict(A="*fp32", Rows="*fp32", Y="*bf16", Lengths="*i32"), dict(N=width)


def inspect(asm, arch, wave):
    def field(key):
        match = re.search(rf"^\s*\.{key}:\s+(\d+)", asm, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing AMD metadata {key}")
        return int(match[1])

    if arch not in asm or field("wavefront_size") != wave:
        raise ValueError("Target mismatch")
    return dict(
        vgpr=field("vgpr_count"),
        sgpr=field("sgpr_count"),
        lds=field("group_segment_fixed_size"),
        spills=field("vgpr_spill_count") + field("sgpr_spill_count"),
        scratch=field("private_segment_fixed_size"),
    )


def compile_choice(choice, arch="gfx90a"):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    wave = {"gfx90a": 64, "gfx1201": 32}[arch]
    records = []
    for fn, signature, constants in signatures(choice):
        source = ASTSource(fn=fn, signature=signature, constexprs=constants)
        obj = triton.compile(source, target=GPUTarget("hip", arch, wave), options=choice.options())
        if not obj.asm["hsaco"]:
            raise ValueError("Missing code object")
        records.append(inspect(obj.asm["amdgcn"], arch, wave))
    return dict(objects=len(records), **{k: max(r[k] for r in records) for k in records[0]})


def verify_grid():
    from vllm_cdna2.models.mistral5_nano.nano_study import check_triton

    if os.environ.get("TRITON_INTERPRET") == "1":
        raise ValueError("The compiler must run outside the interpreter")
    compiler = check_triton()
    proc = subprocess.run(
        [sys.executable, "-m", "vllm_cdna2.models.mistral5_nano.search_oracle"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=240,
    )
    verdicts = json.loads(proc.stdout)
    resources, rejected = filter_grid(verdicts)
    return resources, rejected, compiler


def filter_grid(verdicts):
    if verdicts.keys() != CHOICES.keys():
        raise ValueError("Incomplete interpreter receipts")
    resources, rejected = {}, {}
    for name, choice in CHOICES.items():
        if verdicts[name] is not True:
            if name in BASELINE:
                raise ValueError(f"Control interpreter mismatch: {name}")
            rejected[name] = "CPU interpreter mismatch"
            continue
        try:
            stats = compile_choice(choice)
        except (RuntimeError, ValueError) as error:
            if name in BASELINE:
                raise ValueError(f"Control compilation failed: {name}") from error
            rejected[name] = str(error)
            continue
        if stats["spills"] or stats["scratch"] or stats["lds"] > 65536:
            rejected[name] = stats
        else:
            resources[name] = stats
    return resources, rejected


def portability(keys):
    # Radeon results are diagnostic only. They never feed the CDNA ranking.
    results = {}
    for key in sorted(keys):
        try:
            results[key] = compile_choice(CHOICES[key], "gfx1201")
        except (RuntimeError, ValueError) as error:
            results[key] = {"error": str(error)}
    return results
