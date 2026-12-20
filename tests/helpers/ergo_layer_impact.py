

















def replace(eager, higher, rows):
    result = eager.clone()
    missing = {tuple(i) for i in (eager != higher).nonzero().tolist()}
    for row in rows:
        index = row["row"], row["column"]
        if (index not in missing or eager[index].item() != row["eager"] or higher[index].item() != row["fp64"]):
            raise ValueError("Inconsistent or duplicate sensitive coordinate")
        missing.remove(index)
        result[index] = row["actual"]
        if not result[index].isfinite() or result[index].item() != row["actual"]:
            raise ValueError("Expected a finite BF16 result")
    if missing:
        raise ValueError("Incomplete sensitivity report")
    return result
