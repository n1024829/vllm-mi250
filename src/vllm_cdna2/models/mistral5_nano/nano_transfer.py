"""Validate the original Nano transfer plan and its pinned checkpoint limits."""

import hashlib
import json

MIB = 1 << 20
GIB = 1 << 30
CHUNK = 32 * MIB
OVERHEAD = 64 << 10
RESERVE = 75 * 60
RATE = 40 * MIB
NANO_CAP = 64 * GIB
OTHER_CAP = 8 * GIB
MIN_FREE = 90 * GIB
WINDOWS = ("untimed-checks", "review", "catch-up")
PLAN_SHA256 = "3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d"


def policy():
    # The original Mini controller still enforces its own 8 GiB cap. Reserve
    # all of that here even if Mini uses less. Neither pool can borrow.
    return dict(
        transfer_cap_bytes=NANO_CAP + OTHER_CAP,
        nano_cap_bytes=NANO_CAP,
        other_cap_bytes=OTHER_CAP,
        evidence_cap_bytes=8 * GIB,
        min_free_before_bytes=MIN_FREE,
        chunk_bytes=CHUNK,
        request_allowance_bytes=OVERHEAD,
        rate_limit_bytes_s=RATE,
        shutdown_reserve_s=RESERVE,
        windows=list(WINDOWS),
    )


def check_plan(raw, config):
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA256:
        raise ValueError("Unrecognised Nano plan")
    plan = json.loads(raw)
    if hashlib.sha256(config).hexdigest() != plan["config_sha256"] or any(
        plan[k] != v for k, v in policy().items()
    ):
        raise ValueError("Changed Nano config or limits")
    return plan
