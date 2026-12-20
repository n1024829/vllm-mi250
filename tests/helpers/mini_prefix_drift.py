import torch

from tests.helpers.dspark_pair import require


def compare(left, right, length):
    require(list(left) == list(right), "Different visit order")
    first, start, first_bf16, changed = None, None, None, 0
    for (visit, label), tensor in left.items():
        a, b = tensor[:length], right[visit, label][:length]
        require(a.shape == b.shape and len(a) == length and a.dtype == b.dtype, "Incompatible trace")
        diff = a != b
        if diff.any():
            changed += 1
            i = int(diff.any(1).long().argmax())
            entry = dict(
                visit=visit,
                stage=label,
                row=i,
                unequal=int(diff[i].sum()),
                max_abs=float((a[i].float() - b[i].float()).abs().max()),
            )
            if first is None:
                first = entry
            if first_bf16 is None and a.dtype == torch.bfloat16:
                first_bf16 = entry
            if start is None or i < start["row"]:
                start = entry
    return dict(first_stage=first, first_bf16=first_bf16, earliest_row=start, changed_stages=changed)
