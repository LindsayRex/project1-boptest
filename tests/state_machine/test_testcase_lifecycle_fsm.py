"""Hypothesis RuleBasedStateMachine fuzzing TestCase API lifecycle with a deterministic mock FMU."""

from __future__ import annotations

import array
import math
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import strategies as st
from hypothesis.stateful import invariant, rule

from kpis.kpi_calculator import KPI_Calculator
from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import ObservableStateMachine

pytestmark = [
    pytest.mark.stateful,
    pytest.mark.testcase,
    pytest.mark.regression,
    epic("3. Stateful Lifecycle & Sequence Invariants"),
    feature("TestCase REST API Lifecycle FSM"),
]


def _load_testcase_class():
    saved = {}
    for mod_name in ("pyfmi", "pytz"):
        saved[mod_name] = sys.modules.get(mod_name)
        if mod_name not in sys.modules:
            m: Any = types.ModuleType(mod_name)
            if mod_name == "pyfmi":
                m.load_fmu = MagicMock()
            sys.modules[mod_name] = m
    try:
        from testcase import TestCase

        return TestCase
    finally:
        for mod_name, orig in saved.items():
            if orig is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = orig


class _StubFmuDataManager:
    def get_data_metadata(self) -> dict[str, dict[str, str]]:
        return {"TDryBul": {"Unit": "K", "Description": "T"}}

    def get_data(self, index=None, variables=None, **_kwargs):
        idx = np.asarray(index, dtype=np.float64)
        out = {"time": idx.tolist()}
        for v in variables or []:
            if "LowerSetp" in v:
                out[v] = np.full_like(idx, 294.15).tolist()
            elif "UpperSetp" in v:
                out[v] = np.full_like(idx, 297.15).tolist()
            elif "UpperCO2" in v:
                out[v] = np.full_like(idx, 1000.0).tolist()
            elif "Price" in v:
                out[v] = np.full_like(idx, 0.20).tolist()
            elif "Emissions" in v:
                out[v] = np.full_like(idx, 0.30).tolist()
            else:
                out[v] = np.zeros_like(idx).tolist()
        return out


class _MockFmu:
    """Fast deterministic mock FMU tracking every value passed into simulate()."""

    def __init__(self) -> None:
        self.received_inputs: list[object] = []

    def reset(self) -> None:
        pass

    def get_variable_unit(self, var: str) -> str:
        return "K" if "t" in var.lower() or "ove" in var.lower() else "W"

    def get_variable_description(self, var: str) -> str:
        return f"mock {var}"

    def get_variable_min(self, _var: str) -> float:
        return 278.15

    def get_variable_max(self, _var: str) -> float:
        return 308.15

    def simulate(self, start_time, final_time, options=None, input=None):
        self.received_inputs.append(input)
        # Fail loudly if any NaN/Inf control value ever slipped past TestCase validation!
        if input is not None:
            names, traj = input
            arr = np.asarray(traj, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite control leaked into FMU: {names}={arr}")
        t_pts = np.array([float(start_time), 0.5 * (start_time + final_time), float(final_time)])
        return {
            "time": t_pts,
            "tz_y": np.full_like(t_pts, 295.0),
            "pe_y": np.full_like(t_pts, 250.0),
            "ove_u": np.full_like(t_pts, 294.15),
            "ove_y": np.full_like(t_pts, 294.15),
            "ove_activate": np.zeros_like(t_pts),
        }


def _make_stub_testcase():
    TestCase = _load_testcase_class()
    tc = object.__new__(TestCase)
    tc.version = "1.0.0-dev"
    tc.name = "mock_building"
    tc.area = 48.0
    tc.fmu = _MockFmu()
    tc.options = {"ncp": 0, "initialize": True}
    tc.input_names = ["ove_u", "ove_activate"]
    tc.output_names = ["tz_y", "pe_y"]
    tc.inputs_metadata = {
        "ove_u": {"Unit": "K", "Description": "setp", "Minimum": 278.15, "Maximum": 308.15},
        "ove_activate": {"Unit": None, "Description": "act", "Minimum": None, "Maximum": None},
    }
    tc.outputs_metadata = {
        "tz_y": {"Unit": "K", "Description": "T", "Minimum": None, "Maximum": None},
        "pe_y": {"Unit": "W", "Description": "P", "Minimum": None, "Maximum": None},
    }
    tc.kpi_json = {"AirZoneTemperature[1]": ["tz_y"], "ElectricPower": ["pe_y"]}
    tc.days_json = {"peak_heat_day": 20}
    tc.forecast_names = ["TDryBul", "HGloHor"]
    tc.data_manager = _StubFmuDataManager()
    tc.forecaster = MagicMock()
    tc.forecaster.get_forecast.return_value = {"time": [0.0, 3600.0], "TDryBul": [285.0, 286.0]}
    tc.y = {
        "time": array.array("d", []),
        "tz_y": array.array("d", []),
        "pe_y": array.array("d", []),
    }
    tc.y_store = {k: array.array("d", []) for k in tc.y}
    tc.u = {
        "time": array.array("d", []),
        "ove_u": array.array("d", []),
        "ove_activate": array.array("d", []),
    }
    tc.u_store = {k: array.array("d", []) for k in tc.u}
    tc.step = 900.0
    tc.start_time = 0.0
    tc.initial_time = 0.0
    tc.end_time = np.inf
    tc.scenario = {
        "electricity_price": "constant",
        "time_period": None,
        "temperature_uncertainty": None,
        "solar_uncertainty": None,
        "seed": None,
    }
    tc.scenario_end = False
    tc.elapsed_control_time_ratio = np.array([])
    tc.tic_time = None
    tc.cal = KPI_Calculator(tc)
    status, _msg, _pl = tc.initialize(0.0, 0.0)
    assert status == 200
    return tc


@story(
    "Arbitrary TestCase initialize/step/advance/results/kpi/scenario sequences preserve safety & never HTTP-500"
)
@severity(Severity.BLOCKER)
class LifecycleStateMachine(ObservableStateMachine):
    """Fuzzes arbitrary sequences of TestCase API operations including adversarial NaN/Inf/bounds."""

    def __init__(self) -> None:
        super().__init__()
        self.tc = _make_stub_testcase()

    @rule(
        step=st.one_of(
            st.floats(min_value=60.0, max_value=3600.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-100.0, max_value=0.0, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
            st.just(float("inf")),
        )
    )
    def set_step(self, step: float) -> None:
        prev_step = self.tc.step
        status, _msg, _pl = self.tc.set_step(step)
        if not math.isfinite(step) or step <= 0.0:
            assert status == 400, f"Invalid step={step} was accepted with status={status}"
            assert self.tc.step == prev_step
        else:
            assert status == 200
            assert self.tc.step == step

    @rule(
        u_val=st.one_of(
            st.floats(min_value=260.0, max_value=330.0, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
            st.just(float("inf")),
            st.just(float("-inf")),
        ),
        act=st.sampled_from([0, 1]),
    )
    def advance_with_input(self, u_val: float, act: int) -> None:
        status, _msg, _pl = self.tc.advance({"ove_u": u_val, "ove_activate": act})
        if not math.isfinite(u_val):
            assert status == 400, (
                f"Non-finite input ove_u={u_val} leaked past TestCase validation (status={status})"
            )
        else:
            assert status == 200

    @rule(
        t_a=st.floats(min_value=-1000.0, max_value=50_000.0, allow_nan=False, allow_infinity=False),
        t_b=st.floats(min_value=-1000.0, max_value=50_000.0, allow_nan=False, allow_infinity=False),
    )
    def query_results_window(self, t_a: float, t_b: float) -> None:
        status, _msg, payload = self.tc.get_results(["tz_y"], t_a, t_b)
        # Must NEVER crash with HTTP 500 on out-of-range or inverted [t_a, t_b] queries!
        assert status in (200, 400), f"get_results([{t_a}, {t_b}]) crashed with status={status}"
        if status == 200 and payload and payload.get("time"):
            assert len(payload["time"]) == len(payload["tz_y"])
            assert all(t_a - 1e-9 <= tv <= t_b + 1e-9 for tv in payload["time"])

    @rule()
    def query_kpis(self) -> None:
        status, _msg, payload = self.tc.get_kpis()
        assert status == 200
        assert payload is not None
        assert math.isfinite(payload["ener_tot"])

    @rule(
        start=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
        warmup=st.floats(min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False),
    )
    def reinitialize(self, start: float, warmup: float) -> None:
        status, _msg, _pl = self.tc.initialize(start, warmup)
        assert status == 200
        assert self.tc.start_time == start

    @rule(
        price=st.sampled_from(["constant", "dynamic", "highly_dynamic", "invalid_tariff"]),
        seed=st.sampled_from([None, 0, 42, -1, True]),
    )
    def set_scenario_and_seed(self, price: str, seed) -> None:
        status, _msg, pl = self.tc.set_scenario(
            {
                "electricity_price": price,
                "time_period": None,
                "temperature_uncertainty": None,
                "solar_uncertainty": None,
                "seed": seed,
            }
        )
        if (
            price == "invalid_tariff"
            or isinstance(seed, bool)
            or (isinstance(seed, int) and seed < 0)
        ):
            assert status == 400
        else:
            assert status == 200
            assert self.tc.scenario["electricity_price"] == price
            assert self.tc.scenario["seed"] == seed
            assert pl["seed"] == seed

    @rule(
        horizon=st.sampled_from([3600.0, -10.0, float("nan")]),
        interval=st.sampled_from([900.0, 0.0, float("nan")]),
    )
    def query_forecast_validation(self, horizon: float, interval: float) -> None:
        status, _msg, _pl = self.tc.get_forecast(["TDryBul"], horizon=horizon, interval=interval)
        if (
            not math.isfinite(horizon)
            or horizon < 0
            or not math.isfinite(interval)
            or interval <= 0
        ):
            assert status == 400
        else:
            assert status == 200

    @rule()
    def query_metadata_and_non_mutating_scenario_copy(self) -> None:
        assert self.tc.get_name()[0] == 200
        assert self.tc.get_version()[0] == 200
        assert self.tc.get_inputs()[0] == 200
        assert self.tc.get_measurements()[0] == 200
        assert self.tc.get_step()[0] == 200
        assert self.tc.get_forecast_points()[0] == 200
        orig_scen = dict(self.tc.scenario)
        converted = self.tc.none_to_string(self.tc.get_scenario()[2])
        # none_to_string must NEVER mutate self.tc.scenario in place!
        assert self.tc.scenario == orig_scen
        assert "none" not in [v for v in self.tc.scenario.values() if v is None]
        assert isinstance(self.tc.keys_to_camel_case(converted), dict)

    @invariant()
    def clock_and_stores_stay_consistent(self) -> None:
        assert math.isfinite(self.tc.start_time)
        assert len(self.tc.y_store["time"]) == len(self.tc.y_store["tz_y"])


TestTestCaseLifecycleFSM = LifecycleStateMachine.TestCase


def test_set_scenario_accepts_partial_dicts_and_rejects_non_dicts() -> None:
    """Direct Python TestCase.set_scenario() MUST default omitted keys rather than raising KeyError."""
    fsm = LifecycleStateMachine()
    st, msg, pl = fsm.tc.set_scenario({"electricity_price": "dynamic"})
    assert st == 200, msg
    assert pl["electricity_price"] == "dynamic"
    assert fsm.tc.scenario["electricity_price"] == "dynamic"
    assert fsm.tc.scenario["temperature_uncertainty"] is None
    assert fsm.tc.scenario["solar_uncertainty"] is None
    assert fsm.tc.scenario["seed"] is None

    st_bad, _msg_bad, _pl_bad = fsm.tc.set_scenario("not_a_dict")  # type: ignore[arg-type]
    assert st_bad == 400
