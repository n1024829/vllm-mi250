"""Synthetic post-run snapshots. No historical receipt is reclassified."""

from dataclasses import replace

import pytest

from scripts.slurm_isolation import Allocation, verify_isolation

RUN = Allocation("100", "MI210", ("node01",), "COMPLETED", 100, 200, "0:0", 64, 1)
NEXT = Allocation("101", "cpu", RUN.nodes, "COMPLETED", 275, 300, "0:0", 4, 0)
LIVE = replace(NEXT, state="RUNNING", end=None, exit_code=None)
QUEUED = Allocation("101", "cpu", (), "PENDING", None, None, None, None, None)
POINT = replace(NEXT, state="FAILED", start=288, end=288, exit_code="1:0")


@pytest.mark.parametrize(
    ("first", "last"),
    [
        ([], []),
        ([NEXT], [NEXT]),
        ([LIVE], [NEXT]),
        ([QUEUED], [LIVE]),
        ([QUEUED], [POINT]),
        ([], [POINT]),
    ],
)
def test_postrun_transitions(first, last):
    verify_isolation(RUN, [RUN, *first], [*last, RUN])


@pytest.mark.parametrize("second", [99, 100, 101, 150, 199, 200, 201])
def test_entire_failed_cpu_second_is_charged(second):
    other = replace(POINT, start=second, end=second)
    rows = [RUN, other]
    if second < RUN.start or second > RUN.end:
        verify_isolation(RUN, rows, rows)
    else:
        with pytest.raises(ValueError, match="touching"):
            verify_isolation(RUN, rows, rows)


@pytest.mark.parametrize("partition", ["cpu", "MI210", "other"])
@pytest.mark.parametrize("start,end", [(1, 100), (1, 101), (1, 300), (100, 200), (150, 160), (200, 300)])
def test_overlap_on_any_expanded_node(partition, start, end):
    other = replace(NEXT, nodes=("node02", "node01"), partition=partition, start=start, end=end)
    with pytest.raises(ValueError, match="touching"):
        verify_isolation(RUN, [RUN, other], [RUN, other])
    disjoint = replace(other, nodes=("node02",))
    verify_isolation(RUN, [RUN, disjoint], [RUN, disjoint])


@pytest.mark.parametrize(
    "other",
    [
        replace(POINT, state="COMPLETED", exit_code="0:0"),
        replace(POINT, state="CANCELLED"),
        replace(POINT, exit_code="0:0"),
        replace(POINT, exit_code="0:9"),
        replace(POINT, exit_code="256:0"),
        replace(POINT, exit_code="1"),
        replace(POINT, gpus=None),
        replace(POINT, gpus=False),
        replace(POINT, gpus=1),
        replace(POINT, cpus=0),
        replace(POINT, nodes=("node02",)),
        replace(POINT, nodes=("node01", "node02")),
        replace(NEXT, nodes=("node[01-02]",)),
        replace(NEXT, nodes=()),
        replace(NEXT, nodes=("Unknown",)),
        replace(NEXT, partition=""),
        replace(NEXT, state="UNKNOWN"),
        replace(NEXT, start=None),
        replace(NEXT, start=301),
        replace(NEXT, end=None),
        replace(NEXT, exit_code=None),
        replace(NEXT, job_id="101.batch"),
        replace(LIVE, start=50),
        replace(LIVE, start=200),
        replace(LIVE, end=300),
        replace(QUEUED, start=300),
        replace(QUEUED, nodes=RUN.nodes),
    ],
)
def test_ambiguous_or_conflicting_rows(other):
    with pytest.raises(ValueError):
        verify_isolation(RUN, [RUN, other], [RUN, other])


@pytest.mark.parametrize(
    ("first", "last"),
    [
        ([], [RUN]),
        ([RUN], []),
        ([RUN, RUN], [RUN]),
        ([RUN], [RUN, NEXT, NEXT]),
        ([RUN], [replace(RUN, end=201)]),
        ([RUN, NEXT], [RUN]),
        ([RUN, NEXT], [RUN, replace(NEXT, end=301)]),
        ([RUN, QUEUED], [RUN]),
        ([RUN, QUEUED], [RUN, QUEUED]),
        ([RUN, QUEUED], [RUN, replace(NEXT, partition="other")]),
        ([RUN, QUEUED], [RUN, replace(NEXT, start=1, end=20)]),
        ([RUN, LIVE], [RUN, replace(NEXT, start=276)]),
        ([RUN, LIVE], [RUN, replace(NEXT, nodes=("node02",))]),
        ([RUN, LIVE], [RUN, replace(NEXT, gpus=1)]),
    ],
)
def test_reconcile_both_snapshots(first, last):
    with pytest.raises(ValueError):
        verify_isolation(RUN, first, last)


@pytest.mark.parametrize(
    "target",
    [
        replace(RUN, end=100),
        replace(RUN, state="FAILED", exit_code="1:0"),
        replace(RUN, exit_code="0:9"),
        replace(RUN, partition="cpu"),
        replace(RUN, cpus=4),
        replace(RUN, gpus=True),
        replace(RUN, nodes=("node01", "node02")),
    ],
)
def test_invalid_receipt(target):
    with pytest.raises(ValueError):
        verify_isolation(target, [target], [target])
