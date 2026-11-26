"""Shared pytest configuration, Hypothesis profiles, and repo path helpers for tests/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Hypothesis profiles scaled cleanly from local dev -> CI -> RunPod heavy fuzzing.
settings.register_profile(
    "dev",
    max_examples=50,
    stateful_step_count=15,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "ci",
    max_examples=200,
    stateful_step_count=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "runpod",
    max_examples=1000,
    stateful_step_count=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "fmu: dynamic PyFMI tests that load and simulate compiled wrapped.fmu binaries",
    )
    config.addinivalue_line(
        "markers",
        "slow: tests that take more than a few seconds (e.g. full 15-FMU sweeps)",
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def all_fmu_paths() -> list[Path]:
    return sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))
