"""Admission decisions for one supervised MI210 boot. No provisioning or device access."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

FROZEN = "9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c"
REFRESH = "d170b9fd2a95fb1d0bba698bbf2437e2aee5b697e1abefcbea1fd4a398c42a5c"
SCREENS = {"m210": 600, "m29": 300, "m211": 300, "m212": 300}
QUALIFY = {"primary": "combined", "prefill": "prefill", "combined": "combined", "graph": "graph"}
RESERVE = 440


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Booking:
    start: int
    end: int

    def __post_init__(self):
        require(0 < self.end - self.start <= 16 * 3600, "Outside one boot")

    @property
    def work(self):
        return self.end - 2700

    @property
    def stop(self):
        return self.end - 1800

    @property
    def poweroff(self):
        return self.end - 1200

    def window(self, job, now):
        require(self.start <= now < self.work, "Work cutoff")
        if job in QUALIFY:
            cutoff = min(self.work, (self.start if job == "primary" else now) + 7200)
            require(cutoff - now >= 5400 + RESERVE, "Insufficient qualification time")
        elif job in SCREENS:
            cutoff = min(self.work, self.start + 7200)
            require(cutoff - now > SCREENS[job] + RESERVE, "Screen window closed")
        else:
            seconds = {"diagnostic": 600, "mini": 1200, "docker": 300, "profiles": 2100}[job]
            require(self.work - now > seconds + RESERVE, "Insufficient time")
            cutoff = now + seconds + (240 if job == "mini" else RESERVE)
        return cutoff


def validate_primary(root, child, cutoff, now):
    """Bind the actual, unmodified worker record to its parent before allowing a screen."""
    require(re.fullmatch(r"[a-z0-9-]{1,48}", child) and root.name == child, "Wrong child")
    record = root / "session.json"
    path = root / "jobs" / "nano" / (child + "-nano") / "status.json"
    for p in (record, path):
        require(
            p.resolve() == p.absolute() and cutoff - 7200 <= p.stat().st_mtime <= now < cutoff,
            "Stale receipt",
        )
    session = json.loads(record.read_bytes())
    nano = json.loads(path.read_bytes())
    require(
        session["nano"] == nano
        and nano["manifest"] == FROZEN
        and session["status"] == nano["status"] == "complete"
        and session["campaign"] == nano["campaign"] == "qualify-combined"
        and session["active"] is None
        and session["production_enabled"] is False
        and session["attempted_order"] == session["order"] == ["nano"]
        and nano["target_checks"] == nano["http"] == "passed"
        and nano["boundary_stats"]
        and not (root / "repair-request.json").exists(),
        "Unclean primary",
    )
    return hashlib.sha256(record.read_bytes()).hexdigest()


def command(job, bundle, nano, mini, evidence, child, cutoff):
    """Construct only the explicit independently staged Nano or Mini launch."""
    bundle = Path(bundle)
    kit = bundle / "kit"
    checksum = FROZEN if job in ("primary", "mini") else REFRESH
    require(hashlib.sha256((kit / "manifest.json").read_bytes()).hexdigest() == checksum, "Kit changed")
    tail = [str(kit), checksum, str(evidence), child, str(cutoff)]
    if job == "mini":
        return ["bash", str(kit / "nano-4k.sh"), "approved-boundaries", str(mini), *tail]
    return [
        "python3",
        "-Bu",
        str(bundle / "session.py"),
        "approved-session",
        str(nano),
        str(mini),
        *tail,
        "--campaign",
        "qualify-" + QUALIFY[job],
    ]


@dataclass
class Queue:
    booking: Booking
    attempted: list = field(default_factory=list)
    passed: list = field(default_factory=list)
    repairs: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)
    active: str | None = None
    closed: bool = False

    def select(self, now, *, blocked=(), clean=False, pending=False):
        require(not self.closed and self.active is None, "Session closed or busy")
        if not self.attempted:
            self.booking.window("primary", now)
            return "primary"
        jobs = list(SCREENS) if clean and "primary" in self.passed and not self.repairs else []
        if "primary" not in self.passed:
            jobs.append("diagnostic")
        jobs.append("prefill")
        if "prefill" in self.passed:
            jobs.append("combined")
        if pending:
            jobs.append("graph")
        jobs.extend(["docker", "profiles", "graph", "mini"])
        reserve = sum(
            n
            for j, n in (("docker", 300), ("profiles", 2100))
            if j not in self.attempted and j not in blocked
        )
        for job in jobs:
            if job in blocked or job in self.attempted:
                continue
            if job in QUALIFY and self.booking.work - now < 5400 + RESERVE + reserve:
                continue
            try:
                self.booking.window(job, now)
            except ValueError:
                continue
            return job
        return None

    def begin(self, job, now, *, issue=None, revision=None, **eligibility):
        require(not self.closed and self.active is None, "Session closed or busy")
        cutoff = self.booking.window(job, now)
        if issue is None:
            require(job == self.select(now, **eligibility), "Wrong order")
        else:
            require(self.failures.get(job) == issue and issue in self.repairs, "Unknown failure")
            builds = self.repairs[issue]
            require(
                len(builds) < 3 and re.fullmatch("[a-f0-9]{40}", revision or "") and revision not in builds,
                "Repair limit or duplicate",
            )
            builds.append(revision)
        self.active = job
        self.attempted.append(job)
        return cutoff

    def finish(self, status, *, released, protected, evidence, issue=None):
        job = self.active
        require(job is not None and not self.closed, "No active job")
        self.active = None
        if not all(flag is True for flag in (released, protected, evidence)):
            self.closed = True
        elif status == "complete" and issue is None:
            self.failures.pop(job, None)
            self.passed.append(job)
        elif status == "rejected" and issue:
            if job in self.failures and self.failures[job] != issue:
                # Reclassify offline. A new label must not reset the retry budget.
                self.closed = True
                return
            self.failures[job] = issue
            self.repairs.setdefault(issue, [])
        else:
            self.closed = True
