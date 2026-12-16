"""Static resource counts for exact Mini launch dimensions. No device work or time attribution."""
import collections
import hashlib
import json
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import argparse
from pathlib import Path
import os
from fusion_compile import text_section
from mini_loader import VARIANTS, PIN, units, parameters
from mini_loader_device import inspect_launch


def count(asm):
    ins = collections.Counter(re.findall(
        r'^\s+([sv]_\w+|(?:global|buffer|ds|flat|scratch)_\w+)\s+', asm, re.MULTILINE))
    return dict(static=sum(ins.values()),
                vector=sum(v for k, v in ins.items() if k.startswith('v_')),
                mfma=sum(v for k, v in ins.items() if 'mfma' in k),
                packed=sum(v for k, v in ins.items() if 'v_pk_mul_f16' in k),
                global_load=sum(v for k, v in ins.items() if 'global_load' in k),
                scratch=sum(v for k, v in ins.items() if 'scratch' in k))


def compile_one(dest, env, mode, repeat, specialize, nv=True, rows=64):
    fn = env['_grouped_mm']
    types = ['*fp16', '*u8', '*u8', '*fp32', '*fp32', '*fp32',
             '*i32', '*i32', '*i32', '*bf16', 'i32']
    constants, options = parameters(mode, repeat, nv, rows)
    if not nv:
        types[0] = '*bf16'
    sig = dict(zip([n for n in fn.arg_names if n not in constants], types, strict=True))
    attrs = {(i,): [['tt.divisibility', 16]] for i in range(10 if rows == 8 else 11)} if specialize else {}
    src = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
    obj = triton.compile(src, target=GPUTarget('hip', 'gfx90a', 64),
                         options=options)
    asm = obj.asm['amdgcn']
    assert obj.asm['hsaco'].startswith(b'\x7fELF') and 'gfx90a' in asm
    assert obj.metadata.target == GPUTarget('hip', 'gfx90a', 64)
    assert re.search(r'\.wavefront_size:\s+64\b', asm)
    assert re.search(r'\.amdhsa_float_denorm_mode_16_64\s+3\b', asm)
    tag = 'aligned' if specialize else 'generic'
    name = f'{mode}-{repeat}-{tag}-{"nv" if nv else "mx"}-{rows}'
    (dest / f'{name}.s').write_text(asm)
    (dest / f'{name}.hsaco').write_bytes(obj.asm['hsaco'])
    metadata = {k: int(v) for k, v in re.findall(
        r'\.(vgpr_count|agpr_count|sgpr_count|private_segment_fixed_size|group_segment_fixed_size|vgpr_spill_count|sgpr_spill_count):\s+(\d+)', asm)}
    totals = count(asm)
    info = dict(name=name, mode=mode, repeat=repeat, alignment=tag, constants=constants, metadata=metadata,
                text_sha256=hashlib.sha256(text_section(obj.asm['hsaco'])).hexdigest(), shared=obj.metadata.shared,
                wavefront=64,
                counts=totals, assembly=hashlib.sha256(asm.encode()).hexdigest(), options=options,
                hsaco=hashlib.sha256(obj.asm['hsaco']).hexdigest(), fp16_denorm=3, rows=rows, nv=nv)
    if fn.__name__ == "_grouped_mm_" + mode:
        info["dispatch"] = inspect_launch(obj, mode, grouped=True)
    if mode == 'singleton' or not nv or rows == 8:
        return info
    for field in ('private_segment_fixed_size', 'vgpr_spill_count'):
        assert metadata[field] == 0
    if specialize:
        assert metadata['sgpr_spill_count'] == 0
    matches = list(re.finditer(r'^\.LBB\w+:\s*;[^\n]*Depth=1', asm, re.MULTILINE))
    assert matches and asm.count('This Inner Loop Header: Depth=1') == 1
    lo = matches[0].start()
    hi = matches[-1].end()
    loop = asm[lo:hi+asm[hi:].index('\n.LBB')]
    totals, hot = count(asm), count(loop)
    assert totals['mfma'] == hot['mfma'] == 8 and totals['scratch'] == 0
    print(mode, repeat, tag, 'vector', totals['vector'], 'in loop', hot['vector'],
          'VGPR', metadata['vgpr_count'], flush=True)
    return dict(info, loop=hot)


def witness(site, dest, base):
    """Prove that adding profiler labels leaves the selected executable text unchanged."""
    results = []
    for mode in VARIANTS:
        env = units(site, dest, mode, labelled=True)
        fn = env['_decode']
        constants = dict(BN=32, BK=128, NV=True, LOADER=2 if mode == "control" else 3)
        sig = dict(Packed="*u8", Scales="*u8", Out="*fp16")
        src = ASTSource(fn, signature=sig, constexprs=constants,
                        attrs={(i,): [['tt.divisibility', 16]] for i in range(3)})
        obj = triton.compile(src, target=GPUTarget('hip', 'gfx90a', 64),
                             options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
        operand = inspect_launch(obj, mode, grouped=False)
        (dest / f"{mode}-operand.s").write_text(obj.asm["amdgcn"])
        (dest / f"{mode}-operand.hsaco").write_bytes(obj.asm["hsaco"])
        for r in base:
            if r["mode"] == mode and r["alignment"] == "aligned":
                row = compile_one(dest, env, mode, r["repeat"], True, r["nv"], r["rows"])
                assert row['text_sha256'] == r['text_sha256']
                results.append(dict(name=row["name"], dispatch=row["dispatch"],
                                    operand=operand, text_matches_unlabelled=True))
    return results


def main():
    if not __debug__ or triton.__version__ != '3.9.0' or os.environ.get('TRITON_INTERPRET') != '0':
        raise RuntimeError('Require Triton 3.9.0 in compiler mode')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('site', type=Path)
    cli.add_argument('dest', type=Path)
    args = cli.parse_args()
    envs = {mode: units(args.site, args.dest, mode) for mode in VARIANTS}
    results = []
    for specialize in (True, False):
        for repeat in (8, 1):
            cases = [compile_one(args.dest, env, mode, repeat, specialize) for mode, env in envs.items()]
            base = cases[0]['loop']
            for case in cases[1:]:
                assert case['loop']['vector'] < base['vector']
                assert case['loop']['global_load'] == base['global_load']
                # Only the aligned specialization is a candidate. Record generic spills
                # too, including any regressions, so a fallback decision stays explicit.
                case['extra_sgpr_spills'] = (case['metadata']['sgpr_spill_count']
                                             - cases[0]['metadata']['sgpr_spill_count'])
                case['candidate_scope'] = 'aligned-only' if specialize else 'exclude'
            results.extend(cases)
    for repeat in (8, 1):
        for nv, rows in ((False, 64), (True, 8), (False, 8)):
            results.append(compile_one(args.dest, envs['control'], 'control', repeat, True, nv, rows))
    # R=64 and R=128 both specialize i32 R for divisibility by 16.
    solo = units(args.site, args.dest, "singleton")
    for repeat in (8, 1):
        results.append(compile_one(args.dest, solo, "singleton", repeat, True))
    labelled = witness(args.site, args.dest / 'labelled', results)
    (args.dest/'codegen.json').write_text(json.dumps(dict(device_execution=False, source_sha256=PIN, labelled=labelled,
        target='gfx90a', triton=triton.__version__, cases=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
