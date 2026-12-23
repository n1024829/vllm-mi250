"""Simulate the pinned Nano afterok plan offline. No Slurm, GitHub, credentials or model access."""

import argparse
import json

if __package__:
    from . import pr_night as night
    from . import pr_night_nano as nano
else:
    import pr_night as night
    import pr_night_nano as nano


def plan(stale=()):
    """Re-use the live eligibility code with synthetic drafts. Reject a broken stage order."""
    seen = set()
    for name, stage in nano.STAGES.items():
        if not seen.issuperset(stage.needs) or len(set(stage.needs)) != len(stage.needs):
            raise ValueError("Unknown, repeated or forward dependency")
        seen.add(name)
    drafts = [
        dict(number=n, head=dict(sha=head), labels=[] if n in stale else [dict(name="ready-gpu")])
        for n, (head, _) in nano.PINS.items()
    ]
    return night.nano_plan(drafts, len(nano.STAGES))


def simulate(*, mi210=1, mi250=4, stale=(), reject=None, fail=()):
    """Use one slot per stage for its full reservation. Ties use controller submission order."""
    stale, fail = set(stale), set(fail)
    slots = {"MI210": mi210, "MI250": mi250}
    if any(type(count) is not int or count < 0 for count in slots.values()):
        raise ValueError("Expected nonnegative partition capacities")
    if not stale <= nano.PINS.keys():
        raise ValueError("Unknown stale draft")
    eligible = plan(stale)
    if reject is not None and reject not in eligible:
        raise ValueError("Cannot reject an ineligible stage")
    stages = {}
    pending = []
    stopped = False
    for name, stage in nano.STAGES.items():
        if name not in eligible:
            state = "ineligible"
        elif stopped:
            state = "not-submitted"
        elif name == reject:
            state = "rejected"
            stopped = True
        else:
            state = "pending"
            pending.append(name)
        stages[name] = dict(
            pr=stage.pr, partition=stage.partition, minutes=stage.minutes, needs=stage.needs, state=state
        )
    if not fail <= set(pending):
        raise ValueError("Cannot fail an unsubmitted stage")

    now = 0
    running = {}
    reserved = dict.fromkeys(slots, 0)
    while pending or running:
        for name, end in list(running.items()):
            if end == now:
                del running[name]
                slots[stages[name]["partition"]] += 1
                stages[name]["state"] = "failed" if name in fail else "finished"
        for name in pending.copy():
            row = stages[name]
            partition = row["partition"]
            parents = {stages[key]["state"] for key in row["needs"]}
            if parents & {"failed", "cancelled"}:
                row.update(state="cancelled", end=now)
            elif parents <= {"finished"} and slots[partition]:
                slots[partition] -= 1
                reserved[partition] += row["minutes"]
                running[name] = now + row["minutes"]
                row.update(state="running", start=now, end=running[name])
            else:
                continue
            pending.remove(name)
        if not running:
            # No eligible partition can advance time. Pending jobs have no queue deadline.
            break
        now = min(running.values())
    return dict(
        simulation=True, gpu_minutes=reserved, elapsed_minutes=None if pending else now, stages=stages
    )


def dot(report):
    """Draw the simulated afterok edges including ineligible and cancelled stages."""
    lines = ["digraph nano {", '  label="Simulation only";']
    for name, row in report["stages"].items():
        label = f"{name} #{row['pr']} {row['partition']} {row['minutes']}m {row['state']}"
        lines.append(f'  "{name}" [label="{label}"];')
        for parent in row["needs"]:
            lines.append(f'  "{parent}" -> "{name}";')
    return "\n".join([*lines, "}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mi210", type=int, default=1, help="Available MI210 slots")
    parser.add_argument("--mi250", type=int, default=4, help="Available MI250 GCDs")
    parser.add_argument("--stale", action="append", type=int, choices=nano.PINS, default=[], help="Omit PR")
    parser.add_argument("--reject", choices=nano.STAGES, help="Stop submitting at this stage")
    parser.add_argument("--fail", action="append", choices=nano.STAGES, default=[], help="Fail a stage")
    parser.add_argument("--dot", action="store_true", help="Write Graphviz DOT instead of JSON")
    args = vars(parser.parse_args())
    draw = args.pop("dot")
    try:
        report = simulate(**args)
    except ValueError as exc:
        parser.error(str(exc))
    print(dot(report) if draw else json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
