"""Reanalyse historical summaries without accessing remote hardware."""
import argparse
from pathlib import Path

from cdna2.io import read, save, sha
from cdna2.models import MINI, models
from cdna2.numerics import visits


def sequence(path, phase, record):
    # Redacted traces preserve stream, timestamp and name, without
    # arguments or shapes. Require the complete opcode pattern.
    files = list(path.parent.glob("*/**/traces/" + record["trace"]))
    if not files:
        return {"missing": record["trace"]}
    source = files[0]
    kernels = sorted((e for e in read(source)["traceEvents"] if e["cat"] == "kernel"), key=lambda e: e["ts"])
    pattern = ["_quantize_rows", "FillFunctor", "_grouped_mm", "bfloat16tofloat32", "bfloat16tofloat32",
               "sigmoid_kernel", "BUnaryFunctor", "tanh_kernel", "AUnaryFunctor", "BUnaryFunctor",
               "tanh_kernel", "AUnaryFunctor", "BinaryFunctor", "BinaryFunctor", "BinaryFunctor",
               "bfloat16_copy", "_quantize_rows", "FillFunctor", "_grouped_mm", "sum_functor<c10::BFloat16",
               "bfloat16_copy"]
    found = []
    for i, k in enumerate(kernels):
        if "_quantize_rows" not in k["name"] or i == 0 or "count_and_sort_expert" not in kernels[i-1]["name"]:
            continue
        segment = kernels[i:i+len(pattern)]
        if len(segment) == len(pattern) and all(e["tid"] == k["tid"] and name in e["name"]
                                                for e, name in zip(segment, pattern)):
            found.append(segment)
    total = record["scheduled_tokens"]
    plan = visits(models()[MINI]["config"]["text_config"])
    want = len(plan) * (total if phase == "decode" else (total + 511)//512)
    result = dict(trace_sha256=sha(source), complete_visits=len(found), expected_visits=want)
    if len(found) != want or 2*want != sum("_quantize_rows" in e["name"] for e in kernels):
        return result
    indices = dict(w13_quant=[0], w13_mm=[2], to_float=[3,4], raw_sigmoid=[5], tanh=[7,10],
                   ambiguous_scalar_and_products=[6,8,9,11,12,13,14], activation_cast=[15], w2_quant=[16],
                   w2_mm=[18], sum=[19], final_cast=[20], activation_window=list(range(3,16)),
                   A_window=list(range(3,17)), B_window=[19,20])
    for label, offsets in indices.items():
        ms = [sum(row[j]["dur"] for j in offsets)/1000 for row in found]
        result[label] = dict(calls=want*len(offsets), calls_per_token=want*len(offsets)/total,
                             ms_per_token=sum(ms)/total,
                             inferred_nv_ms_per_token=sum(v for i,v in enumerate(ms)
                                                          if plan[i%len(plan)][0] < 20)/total)
    return result


def analyse(path):
    data = read(path)
    result = dict(path=path.name, sha256=sha(path), inputs=data["input_tokens"], outputs=data["output_tokens"])
    for phase, record in data["phases"].items():
        t = record["scheduled_tokens"]
        records = []
        for k in record["kernels"]:
            name = k["name"]
            if "_grouped_mm" in name:
                label = "excluded grouped"
            elif "_quantize_rows" in name:
                label = "both quantisers"
            elif "sum_functor<c10::BFloat16, float, float>" in name:
                label = "consistent with B reduction"
            elif "sigmoid_kernel_cuda" in name or "tanh_kernel_cuda" in name:
                label = "mixed activation and other"
            elif "elementwise" in name or "copy_kernel" in name:
                label = "ambiguous"
            else:
                continue
            records.append(dict(**k, attribution=label, calls_per_token=k["calls"] / t,
                                ms_per_token=k["total_ms"] / t))
        result[phase] = dict(sequence=sequence(path, phase, record), tokens=t, kernels=records,
                             kernel_ms_per_token=sum(k["total_ms"] for k in record["kernels"]) / t)
    return result


def estimate():
    m, h = 8 * 1152, 2304
    # Per token per visit, tensor-level traffic. No cache, aligner,
    # allocation or internal register/LDS transfers. Activation chain
    # writes 2 casts, sigmoid, 2x(div,tanh,mul), 3 products and BF16.
    return dict(unit="bytes per token per MoE visit", visits=48,
                A=dict(common_pair_read=4*m, common_gamma_read=8*4,
                       common_operand_write=2*m, added_table_reads=8*m, common_nv_max_write=8*4,
                       eliminated_intermediate_writes=12*4*m+2*m,
                       # Raw g has two consumers, sigmoid and div.
                       eliminated_intermediate_reads=13*4*m+2*m),
                B=dict(common_down_read=8*h*2, common_output_write=h*2,
                       eliminated_intermediate_reads=h*4, eliminated_intermediate_writes=h*4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original_runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    inputs = sorted(args.original_runs.glob("wiline-mi210-*/*profile.json"))
    save(args.output, dict(profiles=[analyse(f) for f in inputs if "phases" in read(f)],
                           estimates=estimate(), device_execution=False))
