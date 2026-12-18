"""Compare both reviewed wave64 trios on CPU using compact reports only."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from cdna2.io import read, sha
from scripts.mini_load import LOADS, SEEDS
from scripts.mini_wave64_report import METRICS
from scripts.mi210.same_boot import ARMS, ROUTERS


def compare(directory):
    reports = []
    for order, job in enumerate(ROUTERS[2::3]):
        path = directory/(job+".checked.json")
        if sha(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Changed wave64 report")
        record = read(path)
        report = record["serving"]
        if (record["verified"] is not True or record["job"] != job or report["order"] != order
                or report["output_parity"] is not True or report["seeds"] != list(SEEDS)):
            raise ValueError("Unmatched wave64 reports")
        reports.append(report["results"])

    result = {}
    for kind in ("fixed", "application"):
        for load in LOADS:
            key = f"{kind}/{load}"
            first, second = (report[key] for report in reports)
            result[key] = {}
            for metric in METRICS:
                baseline = [r["bf16"]["medians"][metric] for r in (first, second)]
                if not all(0 < n < math.inf for n in baseline):
                    raise ValueError("Invalid control")
                data = dict(control_second_over_first=baseline[1]/baseline[0])
                for arm in ARMS[1:]:
                    pairs = [r[arm]["paired_by_seed"][metric] for r in (first, second)]
                    if not all(len(row) == len(SEEDS) and all(0 < n < math.inf for n in row) for row in pairs):
                        raise ValueError("Invalid paired ratios")
                    a, b = map(median, pairs)
                    data[arm] = dict(candidate_over_control=[a, b], reversal=(a < 1 < b or b < 1 < a))
                result[key][metric] = data
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with both checked trio reports")
    print(json.dumps(compare(parser.parse_args().directory), indent=2, allow_nan=False))
