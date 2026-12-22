"""Independent follow-up jobs on one supervised booking. No provisioning."""

import re
from dataclasses import dataclass, field

if __package__:
    from .mi210_queue import RESERVE, Booking, require
else:
    from mi210_queue import RESERVE, Booking, require

# Seconds from job admission, including setup. Estimates never cancel a worker.
# Run the short independent Nano jobs first. Mini target-only stays last.
ESTIMATE = dict(
    softmax=300, wave=300, convolution=300, experts=300, graph=5400, docker=300, profiles=2100, mini=1200
)
LIMIT = dict(
    softmax=600,
    wave=600,
    convolution=600,
    experts=600,
    graph=7200 - RESERVE,
    docker=900,
    profiles=3600,
    mini=1200,
)
MODULES = dict(softmax="m210", wave="m29", convolution="m211", experts="m212")
MIGRATION = ("docker", "profiles")
STEP_TIMEOUT = 240
# Give an active step time to complete, then stop between processes.
STEP_ROOM = STEP_TIMEOUT + 30
DOCKER_STEPS = [
    f"{phase}-{profile}"
    for profile in ("default", "untuned", "untuned", "default")
    for phase in ("smoke", "verify")
] + ["plugin"]


def migration_status(job, lines, code, start, limit):
    """Validate ordered progress. Never turn a failed command or a bare exit 75 into a yield."""
    require(job in MIGRATION and limit == start + LIMIT[job], "Unknown migration window")
    names = DOCKER_STEPS if job == "docker" else ["switches", "attention"]
    expected = [(event, name) for name in names for event in ("begin", "done")]
    require(0 < len(lines) <= len(expected), "Missing or extra progress")
    previous = start
    for index, line in enumerate(lines):
        event, name, stamp = line.split()
        stamp = int(stamp)
        require(previous <= stamp < limit, "Invalid timestamp")
        if event == "yield":
            require(
                index == len(lines) - 1
                and code == 75
                and expected[index] == ("begin", name)
                and limit - stamp < STEP_ROOM,
                "Unverified yield",
            )
            return "overrun"
        require((event, name) == expected[index], "Unexpected step")
        previous = stamp
    require(code == 0 and len(lines) == len(expected), "Incomplete migration")
    return "complete"


def poll_delay(remaining, monotonic_left, *, step_left=None):
    """Bound a wait by both absolute and monotonic cutoffs, including the step watchdog."""
    delay = min(8, remaining, monotonic_left)
    if step_left is not None:
        delay = min(delay, step_left)
    require(delay > 0, "Deadline or stalled step")
    return delay


@dataclass
class Followup:
    booking: Booking
    attempted: list = field(default_factory=list)
    passed: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)
    failures: dict = field(default_factory=dict)
    holds: dict = field(default_factory=dict)
    rounds: dict = field(default_factory=dict)
    ready: dict = field(default_factory=dict)
    active: str | None = None
    closed: bool = False

    def window(self, job, now):
        require(job in LIMIT and self.booking.start <= now < self.booking.work, "Invalid admission")
        if job in ("graph", "mini"):
            return self.booking.window(job, now)
        cutoff = now + LIMIT[job] + RESERVE
        require(cutoff <= self.booking.work, "Insufficient time")
        return cutoff

    def offer(self, job, issue, revision, wheel, *, verified):
        """Operator attests CPU pass, review, publication and remote tree verification."""
        require(
            not self.closed
            and verified is True
            and self.failures.get(job) == issue
            and issue
            and self.failures.get(self.active) != issue,
            "Unverified or unrelated repair",
        )
        require(
            re.fullmatch("[a-f0-9]{40}", revision) and re.fullmatch("[a-f0-9]{64}", wheel), "Unpinned build"
        )
        prior = self.rounds[issue]
        require(
            len(prior) < 3
            and issue not in self.ready
            and all(x["revision"] != revision and x["wheel"] != wheel for x in prior),
            "Duplicate or exhausted repair",
        )
        self.ready[issue] = dict(job=job, revision=revision, wheel=wheel)

    def select(self, now):
        require(not self.closed and self.active is None, "Closed or busy")
        candidates = [(build["job"], issue) for issue, build in self.ready.items()]
        candidates += [(job, None) for job in ESTIMATE if job not in self.attempted]
        for job, issue in candidates:
            if any(job in names and key != issue for key, names in self.holds.items()):
                continue
            try:
                cutoff = self.window(job, now)
            except ValueError:
                continue
            # Keep the two migrations available before a long optional graph run.
            if job == "graph" and not issue:
                reserve = sum(
                    LIMIT[m] + RESERVE
                    for m in MIGRATION
                    if m not in self.attempted and not any(m in names for names in self.holds.values())
                )
                if cutoff + reserve > self.booking.work and reserve:
                    continue
            return job
        return None

    def begin(self, job, now, *, build=None):
        require(job in LIMIT and self.select(now) == job, "Wrong job")
        cutoff = self.window(job, now)
        issue = self.failures.get(job)
        if issue:
            require(
                build is not None and build == self.ready.get(issue) and build["job"] == job, "Wrong repair"
            )
            self.rounds[issue].append(self.ready.pop(issue))
        else:
            require(build is None, "Unexpected build")
        self.active = job
        self.attempted.append(job)
        return cutoff

    def finish(
        self, status, *, released, protected, evidence, healthy, issue=None, affected=(), orderly=False
    ):
        """An overrun is a controlled yield with intact partial results, never a killed worker."""
        job = self.active
        require(job is not None and not self.closed, "No active job")
        self.active = None
        self.closed = True
        previous = self.failures.get(job)
        if not all(x is True for x in (released, protected, evidence, healthy)):
            return
        if status == "complete" and issue is None:
            self.passed.append(job)
            if previous:
                del self.failures[job]
                if previous not in self.failures.values():
                    self.holds.pop(previous)
        elif status == "overrun" and orderly is True and issue is None:
            self.incomplete.append(job)
        elif status == "rejected" and issue:
            require(not previous or issue == previous, "Reclassify offline")
            require(set(affected) <= set(LIMIT), "Unknown dependency")
            self.failures[job] = issue
            self.rounds.setdefault(issue, [])
            self.holds[issue] = sorted(set(self.holds.get(issue, [])) | {job, *affected})
        else:
            return
        self.closed = False
