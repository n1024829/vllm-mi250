"""Select prerequisites before importing tests that depend on the GPU stack."""

import os
from pathlib import Path

import pytest

TIERS = ("cpu", "draft_cpu", "runtime_cpu", "gpu", "model")
TIER_ROOT = Path(__file__).parent


def pytest_addoption(parser):
    parser.addoption("--mini-collection", help="Save selected node IDs for the MI210 JUnit audit")
    parser.addoption("--tier", choices=TIERS, default="cpu", help="Run one tier (default: cpu)")
    parser.addoption(
        "--checkpoint",
        default=os.environ.get("INKLING2_MINI_CHECKPOINT"),
        help="Local pinned Inkling 2 Mini snapshot for the model tier",
    )
    parser.addoption(
        "--mini-mode",
        choices=("eager", "decode-graph"),
        default="eager",
        help="Execution mode for the Mini model tier",
    )
    parser.addoption(
        "--probe-context-limit",
        action="store_true",
        help="Record an extra low-effort recall attempt using all remaining context",
    )
    parser.addoption(
        "--tp",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help="Tensor-parallel size for the selected-TP tests",
    )


def tier_for(path):
    if path.is_relative_to(TIER_ROOT) and path != TIER_ROOT:
        return path.relative_to(TIER_ROOT).parts[0]
    return "cpu"


def pytest_configure(config):
    tier = config.getoption("--tier")
    if tier != "cpu":
        os.environ.update(
            HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_USE_RUST_FRONTEND="0", VLLM_ROCM_USE_AITER="0"
        )
        if tier == "runtime_cpu":
            # vLLM selects its platform during collection, before fixtures run.
            os.environ.update(VLLM_TARGET_DEVICE="cpu", VLLM_CDNA2_ENABLE="0")
        elif tier != "draft_cpu":
            os.environ.update(VLLM_CDNA2_ENABLE="1", VLLM_PLUGINS="vllm_cdna2")


def pytest_collection_finish(session):
    path = session.config.getoption("--mini-collection")
    if path:
        from vllm_cdna2.io import save

        if Path(path).exists():
            raise pytest.UsageError("Use a fresh Mini inventory")
        save(path, [item.nodeid for item in session.items])


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0 and session.config.getoption("--tier") != "cpu":
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter and reporter.stats.get("skipped"):
            reporter.write_sep("=", "A selected hardware/runtime case skipped; this tier is incomplete")
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_ignore_collect(collection_path, config):
    if collection_path.parent == TIER_ROOT and collection_path.is_dir():
        return collection_path.name != config.getoption("--tier")
    if collection_path.name.startswith("test_") and collection_path.suffix == ".py":
        return tier_for(collection_path) != config.getoption("--tier")
    return None


def pytest_collection_modifyitems(config, items):
    # Explicit file arguments can bypass pytest_ignore_collect.
    excluded = [
        item for item in items if item.get_closest_marker("multi_gpu") and config.getoption("--tp") != 8
    ]
    if excluded:
        config.hook.pytest_deselected(items=excluded)
        items[:] = [item for item in items if item not in excluded]
    for item in items:
        tier = tier_for(item.path)
        if tier != config.getoption("--tier"):
            raise pytest.UsageError(f"{item.nodeid} requires --tier {tier}")
        item.add_marker(tier)


@pytest.fixture(scope="session")
def gfx90a():
    from vllm_cdna2.models.inkling2_mini.components import gpu

    return gpu()


@pytest.fixture(scope="session", autouse=True)
def selected_runtime(request):
    tier = request.config.getoption("--tier")
    if tier not in ("cpu", "draft_cpu"):
        from vllm_cdna2.runtime import check_version

        check_version()
        if tier != "runtime_cpu":
            request.getfixturevalue("gfx90a")


@pytest.fixture(scope="session")
def checkpoint(pytestconfig):
    from vllm_cdna2.catalog import checkpoint_check

    value = pytestconfig.getoption("--checkpoint")
    if not value:
        pytest.fail("Supply --checkpoint with a complete local Inkling 2 Mini snapshot")
    path = Path(value).resolve()
    errors = checkpoint_check(path, hash_weights=True)
    if errors:
        pytest.fail(f"Incomplete or changed Mini checkpoint at {path}: {errors}")
    return path
