"""Shared pytest configuration, Hypothesis profiles, marker gates, and Allure environment hooks.

Every verification paradigm under ``tests/`` is switchable via standard pytest markers
registered in ``pyproject.toml`` under ``--strict-markers``:

    pytest -m static_invariant         # XML/AST invariants across all 12 compiled FMUs (<2s)
    pytest -m property                 # Hypothesis @given mathematical laws
    pytest -m differential             # Independent Golden Ruler oracle comparisons
    pytest -m stateful                 # ObservableStateMachine sequence invariants
    pytest -m regression               # Pinned defect proofs (BOP-FMU-01, PY-01..PY-11)
    pytest -m fmu_behavioral           # Live PyFMI physical-law checks (needs pyfmi)
    pytest -m "not pyfmi and not slow" # Pure-Python fast suite (runs anywhere)
"""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, settings

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.support.allure_helpers import ALLURE_AVAILABLE, write_allure_environment  # noqa: E402

PYFMI_AVAILABLE = importlib.util.find_spec("pyfmi") is not None

# Hypothesis profiles scaled cleanly from local dev -> CI -> heavy cloud fuzzing.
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
ACTIVE_HYPOTHESIS_PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "dev")
settings.load_profile(ACTIVE_HYPOTHESIS_PROFILE)


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip @pytest.mark.pyfmi / fmu_behavioral tests cleanly when PyFMI is absent."""
    if PYFMI_AVAILABLE:
        return
    skip_pyfmi = pytest.mark.skip(
        reason="pyfmi is not installed in this Python environment (run in pyfmi3 Conda/Docker)"
    )
    for item in items:
        if "pyfmi" in item.keywords or "fmu_behavioral" in item.keywords:
            item.add_marker(skip_pyfmi)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Stamp environment.properties into --alluredir when Allure capture is active."""
    allure_dir_opt = getattr(session.config.option, "allure_report_dir", None)
    if not allure_dir_opt or not ALLURE_AVAILABLE:
        return
    write_allure_environment(
        Path(allure_dir_opt),
        {
            "Repository": "ibpsa/project1-boptest",
            "Git.Commit": _git_short_sha(),
            "Python.Version": platform.python_version(),
            "Platform": platform.platform(),
            "NumPy.Version": np.__version__,
            "Pandas.Version": pd.__version__,
            "PyFMI.Available": str(PYFMI_AVAILABLE),
            "Hypothesis.Profile": ACTIVE_HYPOTHESIS_PROFILE,
            "Hypothesis.Observability": os.environ.get(
                "HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY", "0"
            ),
            "ExitStatus": str(exitstatus),
        },
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def all_fmu_paths() -> list[Path]:
    return sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))
