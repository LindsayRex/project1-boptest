"""Property-based & syntax/contract tests for examples/python/ controllers, custom_kpi, and scripts."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from examples.python.controllers import baseline, pid, pidTwoZones, sup
from tests.support.allure_helpers import epic, feature

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.property,
    pytest.mark.examples,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Example Controllers & Repository Python AST Integrity"),
]


@given(
    tz=st.floats(min_value=275.0, max_value=315.0, allow_nan=False, allow_infinity=False),
)
def test_example_pid_controller_monotonic_and_finite(tz: float) -> None:
    """Example proportional controller must increase heating command monotonically as T drops."""
    u_cold = pid.compute_control({"TRooAir_y": tz - 1.0})
    u_warm = pid.compute_control({"TRooAir_y": tz + 1.0})
    assert u_cold["oveAct_activate"] == 1
    assert u_warm["oveAct_activate"] == 1
    assert math.isfinite(u_cold["oveAct_u"]) and math.isfinite(u_warm["oveAct_u"])
    assert u_cold["oveAct_u"] >= u_warm["oveAct_u"]


@given(
    t1=st.floats(min_value=275.0, max_value=315.0, allow_nan=False, allow_infinity=False),
    t2=st.floats(min_value=275.0, max_value=315.0, allow_nan=False, allow_infinity=False),
)
def test_example_twozone_pid_independent_per_zone(t1: float, t2: float) -> None:
    """Two-zone proportional controller must actuate both zones independently and finitely."""
    import pandas as pd

    fc_data = {
        "time": [0.0],
        "LowerSetp[North]": [293.15],
        "UpperSetp[North]": [296.15],
        "LowerSetp[South]": [293.15],
        "UpperSetp[South]": [296.15],
    }
    fc_df = pidTwoZones.update_forecasts(fc_data, None)
    assert isinstance(fc_df, pd.DataFrame)
    u = pidTwoZones.compute_control({"TRooAirNor_y": t1, "TRooAirSou_y": t2}, fc_df)
    assert u["oveActNor_activate"] == 1 and u["oveActSou_activate"] == 1
    assert math.isfinite(u["oveActNor_u"]) and math.isfinite(u["oveActSou_u"])
    if 293.15 <= t1 <= 296.15:
        assert u["oveActNor_u"] == 0.0
    if 293.15 <= t2 <= 296.15:
        assert u["oveActSou_u"] == 0.0


@given(
    t_s=st.floats(min_value=0.0, max_value=31_536_000.0, allow_nan=False, allow_infinity=False),
)
def test_example_supervisory_and_baseline_controllers_valid_bounds(t_s: float) -> None:
    """Supervisory example controller must preserve heating <= cooling setpoint; baseline returns {}."""
    assert baseline.compute_control({"time": t_s}) == {}
    u = sup.compute_control({"time": t_s})
    assert u["oveTSetRooHea_activate"] == 1 and u["oveTSetRooCoo_activate"] == 1
    assert u["oveTSetRooHea_u"] < u["oveTSetRooCoo_u"]


def test_all_repo_python_files_parse_cleanly_in_python3() -> None:
    """Every non-test Python file across examples/, baselines/, bacnet/, testcases/ must parse cleanly."""
    targets = []
    for folder in (
        "examples",
        "baselines",
        "bacnet",
        "testcases",
        "kpis",
        "forecast",
        "data",
        "parsing",
        "service",
    ):
        targets.extend((REPO_ROOT / folder).rglob("*.py"))
    targets.append(REPO_ROOT / "testcase.py")
    assert len(targets) >= 80
    for fp in sorted(set(targets)):
        src = fp.read_text(encoding="utf-8", errors="ignore")
        ast.parse(src, filename=str(fp))
