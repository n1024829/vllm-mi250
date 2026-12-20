"""Logical W13 read accounting on disjoint Mini CPU development continuations."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cdna2.io import read, save, sha
from scripts.prefetch_traffic import validate


def account(counts, fragment, retention, *, suppress=True, charge=0.25):
    """Cost units are one demand byte. Issue and duplicate checks cost full bytes."""
    visits, picks, unique, hits = (counts[k] for k in ("visits", "picks", "unique", "hits"))
    if not (visits > 0 and 0 <= hits <= unique <= picks and 0 < retention <= 1 and fragment > 0):
        raise ValueError("Invalid forecast counts")
    read_bytes = (unique if suppress else picks) * fragment
    useful = hits * fragment * retention
    overhead = counts["prediction"] + counts["checks"]
    cost = charge * read_bytes + overhead
    return dict(fragment=fragment, retention=retention, suppress=suppress, issue_cost=charge,
                read=read_bytes/visits, useful=useful/visits, wasted=(read_bytes-useful)/visits,
                duplicate=(picks-unique)*fragment/visits, overhead=overhead/visits,
                break_even=cost/(unique*fragment*retention) if unique else None,
                hit_rate=hits/unique if unique else None, net=(useful-cost)/visits)


def replay(arrays, names, schedule):
    """Train one transition model per visit on the opposite half of prompts."""
    totals = {}
    for fold in (0, 1):
        evaluate, train = names[fold::2], names[1-fold::2]
        if not train or not evaluate or set(train) & set(evaluate):
            raise ValueError("Overlapping or empty fold")
        def mask(ids):
            x = np.zeros((len(ids), 128), np.float32)
            np.put_along_axis(x, ids, 1, axis=1)
            return x
        for visit, (layer, step) in enumerate(schedule):
            if not step:
                continue
            prior = schedule.index((layer, step-1))
            x, y = [np.concatenate([mask(arrays[k][v]) for k in train]) for v in (visit-1, visit)]
            transition = (x.T @ y + 16*y.mean(0)) / (x.sum(0)[:, None] + 16)
            for case in evaluate:
                ids = arrays[case]
                prev = ids[prior]
                scores = transition[ids[visit-1]].sum(1)
                ranks = np.argsort(-np.take_along_axis(scores, prev, 1), axis=1, kind="stable")
                ranked = np.take_along_axis(prev, ranks, 1)
                for width in (8, 16):
                    for begin in range(0, len(prev)-width+1, width):
                        sl = slice(begin, begin+width)
                        truth = set(ids[visit, sl].ravel().tolist())
                        for label, predictions in (("prior", prev), ("ranked", ranked)):
                            for budget in (0, 1, 2, 4, 8):
                                key = f"{fold}/{width}/{label}/{budget}"
                                row = totals.setdefault(key, Counter())
                                candidates = predictions[sl,:budget].ravel().tolist()
                                unique = set(candidates)
                                # Save prior int32 IDs, scan all picks in each of 72 output tiles.
                                # Ranked also reads the previous-layer IDs and 8x128 float transition rows.
                                picks = width*budget
                                prediction = picks*4
                                if budget and label == "ranked":
                                    prediction += width*8*(4+4*128+4)
                                row.update(visits=1, needed=len(truth), picks=picks, unique=len(unique),
                                           hits=len(unique & truth), checks=72*picks*(1+picks)*4,
                                           prediction=prediction)
    return {k:dict(counts=dict(c), scenarios=[
        account(c, cap, retention, suppress=suppress, charge=charge)
        for cap in (32*72, 512*72, 2304*72) for retention in (.5, 1.)
        for suppress in (True, False) for charge in (.25, 1.)]) for k,c in totals.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("routes", "target", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise ValueError("Choose fresh output")
    data = read(args.routes)
    arrays, names, schedule = validate(data, args.target)
    # No training or evaluation on prompt padding, synthetic chunks or held-out cases.
    continuations = {k:arrays[k][:,data["cases"][k]["prompt"]:] for k in names}
    if [v for v, (_, step) in enumerate(schedule) if step] != list(range(18,42)):
        raise ValueError("Unexpected repeated layer visits")
    save(args.output, dict(cpu_only=True, modelled=True, inputs=[sha(args.routes), sha(args.target)],
                           folds=[names[::2], names[1::2]], rows=replay(continuations, names, schedule)))


if __name__ == "__main__":
    main()
