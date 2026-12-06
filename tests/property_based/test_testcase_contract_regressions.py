"""Contract regressions for the TestCase REST layer and the uncertain-forecast path.

Unlike the lifecycle state machine, the fake FMU used here *reacts to its inputs* and the fake
data manager returns a *different price for every tariff*, so that faults in activation handling,
bound clipping, step length, tariff selection, result slicing and request atomicity are observable.
"""

from __future__ import annotations

import array
import datetime
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from forecast.forecaster import Forecaster
from kpis.kpi_calculator import KPI_Calculator

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [pytest.mark.testcase, pytest.mark.regression]

PRICE = {
    "PriceElectricPowerConstant": 0.10,
    "PriceElectricPowerDynamic": 0.20,
    "PriceElectricPowerHighlyDynamic": 0.40,
    "PriceGasPower": 0.05,
    "PriceDistrictHeatingPower": 0.08,
    "PriceFreshWaterFlowRate": 2.0,
}
EMISSIONS = {
    "EmissionsElectricPower": 0.30,
    "EmissionsGasPower": 0.18,
    "EmissionsDistrictHeatingPower": 0.10,
}
BASELINE_SETPOINT = 294.15
AREA = 48.0
# constant loads of the fake building: electricity, gas, district heating [W] and fresh water [m3/s]
P_ELE, P_GAS, P_DIH, V_WAT = 1000.0, 2000.0, 3000.0, 1.0e-5


def _load_testcase_class():
    saved = {name: sys.modules.get(name) for name in ("pyfmi", "pytz")}
    for name in saved:
        if name not in sys.modules:
            module: Any = types.ModuleType(name)
            if name == "pyfmi":
                module.load_fmu = MagicMock()
            sys.modules[name] = module
    try:
        from testcase import TestCase

        return TestCase
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class _TariffDataManager:
    """Returns a distinct constant price per tariff so the tariff actually used is observable."""

    def get_data_metadata(self) -> dict[str, dict[str, str]]:
        return {"TDryBul": {"Unit": "K", "Description": "outdoor dry bulb temperature"}}

    def get_data(self, index=None, variables=None, **_kwargs):
        idx = np.asarray(index, dtype=np.float64)
        out: dict[str, list[float]] = {"time": idx.tolist()}
        for name in variables or []:
            if name in PRICE:
                value = PRICE[name]
            elif name in EMISSIONS:
                value = EMISSIONS[name]
            elif "LowerSetp" in name:
                value = 294.15
            elif "UpperSetp" in name:
                value = 297.15
            else:
                value = 0.0
            out[name] = np.full_like(idx, value).tolist()
        return out


class _ReactiveFmu:
    """Fake FMU whose outputs depend on the inputs it receives (inputs persist like in a real FMU)."""

    def __init__(self) -> None:
        self.inputs = {"ove_u": BASELINE_SETPOINT, "ove_activate": 0.0}
        self.calls: list[tuple[float, float]] = []
        self.input_objects: list[Any] = []

    def reset(self) -> None:
        self.inputs = {"ove_u": BASELINE_SETPOINT, "ove_activate": 0.0}

    def get_variable_unit(self, name: str) -> str:
        return "W" if name == "pe_y" else "K"

    def get_variable_description(self, name: str) -> str:
        return f"mock {name}"

    def get_variable_min(self, _name: str) -> float:
        return 278.15

    def get_variable_max(self, _name: str) -> float:
        return 308.15

    def set_log_level(self, _level: int) -> None:
        return None

    def get_version(self) -> str:
        return "2.0"

    def get_model_variables(self, causality: int) -> dict[str, None]:
        return (
            {"ove_u": None, "ove_activate": None}
            if causality == 2
            else {"tz_y": None, "pe_y": None}
        )

    def simulate_options(self) -> dict[str, Any]:
        return {"ncp": 0, "initialize": True}

    def simulate(self, start_time, final_time, options=None, input=None):
        self.calls.append((float(start_time), float(final_time)))
        self.input_objects.append(input)
        if input is not None:
            names, trajectory = input
            row = np.atleast_2d(np.asarray(trajectory, dtype=np.float64))[0]
            self.inputs.update(dict(zip(names, row[1:], strict=True)))
        ncp = int((options or {}).get("ncp", 0)) or 1
        time = np.linspace(float(start_time), float(final_time), ncp + 1)
        setpoint = self.inputs["ove_u"] if self.inputs["ove_activate"] == 1 else BASELINE_SETPOINT
        return {
            "time": time,
            "ove_y": np.full_like(time, setpoint),
            "ove_u": np.full_like(time, self.inputs["ove_u"]),
            "ove_activate": np.full_like(time, self.inputs["ove_activate"]),
            "tz_y": np.full_like(time, setpoint - 1.0),
            # 1 kW baseline electric power plus 100 W per kelvin of setpoint increase
            "pe_y": np.full_like(time, P_ELE + 100.0 * (setpoint - BASELINE_SETPOINT)),
            "pg_y": np.full_like(time, P_GAS),
            "pd_y": np.full_like(time, P_DIH),
            "wf_y": np.full_like(time, V_WAT),
        }


def _make_testcase(scenario_price: str = "constant", all_sources: bool = False):
    TestCase = _load_testcase_class()
    tc = object.__new__(TestCase)
    tc.version = "test"
    tc.name = "reactive_mock"
    tc.area = AREA
    tc.fmu = _ReactiveFmu()
    tc.options = {"ncp": 0, "initialize": True}
    tc.input_names = ["ove_u", "ove_activate"]
    tc.output_names = ["tz_y", "pe_y"]
    tc.inputs_metadata = {
        "ove_u": {"Unit": "K", "Description": "setpoint", "Minimum": 278.15, "Maximum": 308.15},
        "ove_activate": {"Unit": None, "Description": "activate", "Minimum": None, "Maximum": None},
    }
    tc.outputs_metadata = {
        "tz_y": {"Unit": "K", "Description": "zone temperature", "Minimum": None, "Maximum": None},
        "pe_y": {"Unit": "W", "Description": "electric power", "Minimum": None, "Maximum": None},
    }
    tc.kpi_json = {"AirZoneTemperature[1]": ["tz_y"], "ElectricPower": ["pe_y"]}
    if all_sources:
        tc.output_names += ["pg_y", "pd_y", "wf_y"]
        for name, unit in (("pg_y", "W"), ("pd_y", "W"), ("wf_y", "m3/s")):
            tc.outputs_metadata[name] = {
                "Unit": unit,
                "Description": name,
                "Minimum": None,
                "Maximum": None,
            }
        tc.kpi_json.update(
            GasPower=["pg_y"], DistrictHeatingPower=["pd_y"], FreshWaterFlowRate=["wf_y"]
        )
    tc.days_json = {"peak_heat_day": 20}
    tc.forecast_names = ["TDryBul", "HGloHor"]
    tc.data_manager = _TariffDataManager()
    tc.forecaster = MagicMock()
    tc.y = {name: array.array("d", []) for name in ["time", *tc.output_names]}
    tc.y_store = {key: array.array("d", []) for key in tc.y}
    tc.u = {
        "time": array.array("d", []),
        "ove_u": array.array("d", []),
        "ove_activate": array.array("d", []),
    }
    tc.u_store = {key: array.array("d", []) for key in tc.u}
    tc.step = 900.0
    tc.start_time = 0.0
    tc.initial_time = 0.0
    tc.end_time = np.inf
    tc.scenario = {
        "electricity_price": scenario_price,
        "time_period": None,
        "temperature_uncertainty": None,
        "solar_uncertainty": None,
        "seed": None,
    }
    tc.scenario_end = False
    tc.elapsed_control_time_ratio = np.array([])
    tc.tic_time = None
    tc.cal = KPI_Calculator(tc)
    status, message, _ = tc.initialize(0.0, 0.0)
    assert status == 200, message
    return tc


def _advance(tc, u=None, n=1):
    payload = None
    for _ in range(n):
        status, message, payload = tc.advance({} if u is None else u)
        assert status == 200, message
    return payload


# ── advance(): what reaches the FMU ──────────────────────────────────────────────────────────


def test_activation_flag_decides_whether_the_overwrite_reaches_the_fmu() -> None:
    tc = _make_testcase()
    y_on = _advance(tc, {"ove_u": 300.15, "ove_activate": 1})
    assert tc.fmu.inputs == {"ove_u": 300.15, "ove_activate": 1.0}
    assert y_on["tz_y"] == pytest.approx(299.15)
    y_off = _advance(tc, {"ove_u": 300.15, "ove_activate": 0})
    assert tc.fmu.inputs["ove_activate"] == 0.0
    assert y_off["tz_y"] == pytest.approx(BASELINE_SETPOINT - 1.0)


@pytest.mark.parametrize(
    ("requested", "expected"), [(400.0, 308.15), (100.0, 278.15), (300.0, 300.0), (308.15, 308.15)]
)
def test_overwrite_value_passed_to_the_fmu_is_clipped_to_declared_bounds(
    requested, expected
) -> None:
    tc = _make_testcase()
    status, message, _ = tc.advance({"ove_u": requested, "ove_activate": 1})
    assert status == 200
    assert tc.fmu.inputs["ove_u"] == pytest.approx(expected)
    assert ("WARNING" in message) == (requested != expected)


@pytest.mark.parametrize("step", [30.0, 600.0, 3600.0])
def test_advance_simulates_exactly_one_control_step(step) -> None:
    tc = _make_testcase()
    assert tc.set_step(step)[0] == 200
    n_calls = len(tc.fmu.calls)
    payload = _advance(tc)
    assert tc.fmu.calls[n_calls:] == [(0.0, step)]
    assert payload["time"] == pytest.approx(step)
    payload = _advance(tc)
    assert tc.fmu.calls[-1] == (step, 2 * step)
    assert payload["time"] == pytest.approx(2 * step)


@pytest.mark.parametrize("bad_u", [None, [], "abc", 3.0, True])
def test_advance_rejects_a_non_dict_request_with_400(bad_u) -> None:
    tc = _make_testcase()
    n_calls = len(tc.fmu.calls)
    status, _message, payload = tc.advance(bad_u)
    assert (status, payload) == (400, None)
    assert len(tc.fmu.calls) == n_calls


def test_advance_and_set_step_reject_booleans_as_numbers() -> None:
    tc = _make_testcase()
    n_calls = len(tc.fmu.calls)
    assert tc.advance({"ove_u": True, "ove_activate": 1})[0] == 400
    assert len(tc.fmu.calls) == n_calls
    assert tc.set_step(True)[0] == 400
    assert tc.step == 900.0


def test_only_simulated_steps_contribute_to_the_time_ratio() -> None:
    tc = _make_testcase()
    _advance(tc)
    assert tc.advance({"not_an_input_u": 1.0})[0] == 400
    assert tc.advance({"ove_u": float("nan"), "ove_activate": 1})[0] == 400
    _advance(tc, n=2)
    # three simulated steps -> two controller computation intervals between them
    assert len(tc.elapsed_control_time_ratio) == 2


# ── get_results(): slicing ───────────────────────────────────────────────────────────────────


def test_get_results_returns_every_sample_of_the_window_for_any_point_list() -> None:
    tc = _make_testcase()
    _advance(tc, n=4)  # 0..3600 s at 30 s
    expected_time = [t for t in tc.y_store["time"] if 900.0 <= t <= 2700.0]
    assert len(expected_time) == 61
    for points in (["tz_y"], ["time"], ["tz_y", "time"], ["tz_y", "tz_y"], ["ove_u", "pe_y"]):
        status, message, payload = tc.get_results(points, 900.0, 2700.0)
        assert status == 200, message
        assert payload["time"] == expected_time, points
        for name in points:
            assert len(payload[name]) == len(expected_time), (points, name)


# ── KPIs: tariff ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tariff", "variable"),
    [
        ("constant", "PriceElectricPowerConstant"),
        ("dynamic", "PriceElectricPowerDynamic"),
        ("highly_dynamic", "PriceElectricPowerHighlyDynamic"),
    ],
)
def test_cost_uses_the_selected_electricity_tariff(tariff, variable) -> None:
    tc = _make_testcase(tariff)
    _advance(tc, n=4)  # one hour at a constant 1 kW
    status, message, kpis = tc.get_kpis()
    assert status == 200, message
    energy_kwh = 1.0
    assert kpis["ener_tot"] == pytest.approx(energy_kwh / AREA, rel=1e-12)
    assert kpis["cost_tot"] == pytest.approx(PRICE[variable] * energy_kwh / AREA, rel=1e-12)


# ── set_scenario(): atomicity ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_request",
    [
        {"electricity_price": "highly_dynamic", "time_period": "no_such_period"},
        {"electricity_price": "highly_dynamic", "temperature_uncertainty": "bogus"},
        {"electricity_price": "highly_dynamic", "solar_uncertainty": "bogus"},
        {"electricity_price": "highly_dynamic", "seed": -1},
        {"electricity_price": "highly_dynamic", "seed": True},
    ],
)
def test_a_rejected_scenario_request_changes_nothing(bad_request) -> None:
    tc = _make_testcase("constant")
    assert (
        tc.set_scenario(
            {"temperature_uncertainty": "low", "solar_uncertainty": "medium", "seed": 3}
        )[0]
        == 200
    )
    _advance(tc, n=2)
    before = dict(tc.scenario)
    stored = len(tc.y_store["time"])
    status, _message, _payload = tc.set_scenario(bad_request)
    assert status == 400
    assert tc.scenario == before
    assert len(tc.y_store["time"]) == stored
    _advance(tc, n=2)
    kpis = tc.get_kpis()[2]
    assert kpis["cost_tot"] == pytest.approx(
        PRICE["PriceElectricPowerConstant"] * 1.0 / AREA, rel=1e-12
    )


# ── initialize(): validation before side effects ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "args", [("abc", 0), (0, "x"), (-5, 0), (float("nan"), 0), (0, 0, "zzz"), (True, 0), (0, False)]
)
def test_a_rejected_initialize_request_keeps_the_running_test_intact(args) -> None:
    tc = _make_testcase()
    _advance(tc, n=2)
    stored = list(tc.y_store["time"])
    start_time = tc.start_time
    status, _message, payload = tc.initialize(*args)
    assert (status, payload) == (400, None)
    assert list(tc.y_store["time"]) == stored
    assert tc.start_time == start_time
    assert tc.get_kpis()[0] == 200
    assert tc.advance({})[0] == 200


# ── uncertain forecasts ──────────────────────────────────────────────────────────────────────


class _DiurnalDataManager:
    def __init__(self, case) -> None:
        self.case = case

    def get_data(self, horizon=24 * 3600, interval=None, index=None, variables=None, category=None):
        if index is None:
            start = self.case.start_time
            index = np.arange(start, start + horizon + 0.1, interval or self.case.step).astype(int)
        t = np.asarray(index, dtype=float)
        data = {
            "TDryBul": 285.0 + 4.0 * np.sin(2.0 * np.pi * t / 86400.0),
            "HGloHor": np.maximum(0.0, 600.0 * np.sin(np.pi * ((t % 86400.0) - 21600.0) / 43200.0)),
        }
        out: dict[str, list[float]] = {"time": t.tolist()}
        for name in variables or list(data):
            out[name] = data[name].tolist()
        return out


class _ForecastCase:
    def __init__(self, start_time: float = 0.0) -> None:
        self.start_time = start_time
        self.step = 3600.0
        self.data_manager = _DiurnalDataManager(self)


def _forecaster(start_time: float = 0.0) -> Forecaster:
    return Forecaster(
        _ForecastCase(start_time), str(REPO_ROOT / "forecast" / "forecast_uncertainty_params.json")
    )


POINTS = ["TDryBul", "HGloHor"]


@pytest.mark.forecast
def test_stored_forecast_error_is_not_reused_for_another_uncertainty_level() -> None:
    fc = _forecaster()
    low = fc.get_forecast(POINTS, wea_tem_dry_bul="low", wea_sol_glo_hor="low", seed=5)
    high = fc.get_forecast(POINTS, wea_tem_dry_bul="high", wea_sol_glo_hor="high", seed=5)
    fresh_high = _forecaster().get_forecast(
        POINTS, wea_tem_dry_bul="high", wea_sol_glo_hor="high", seed=5
    )
    for name in POINTS:
        assert high[name] != low[name], name
        assert high[name] == fresh_high[name], name


@pytest.mark.forecast
def test_temperature_and_solar_errors_are_stored_independently() -> None:
    fc = _forecaster(0.0)
    fc.get_forecast(["TDryBul"], wea_tem_dry_bul="low", seed=5)
    fc.case.start_time = 3600.0
    fc.get_forecast(["HGloHor"], wea_sol_glo_hor="low", seed=5)
    after = fc.get_forecast(["TDryBul"], wea_tem_dry_bul="low", seed=3605)
    fresh = _forecaster(3600.0).get_forecast(["TDryBul"], wea_tem_dry_bul="low", seed=3605)
    assert after["TDryBul"] == fresh["TDryBul"]


@pytest.mark.forecast
def test_changing_the_horizon_within_an_hour_does_not_break_the_forecast() -> None:
    fc = _forecaster()
    fc.get_forecast(["TDryBul"], horizon=24 * 3600, wea_tem_dry_bul="low", seed=5)
    fc.get_forecast(["HGloHor"], horizon=12 * 3600, wea_sol_glo_hor="low", seed=5)
    short = fc.get_forecast(["TDryBul"], horizon=12 * 3600, wea_tem_dry_bul="low", seed=5)
    assert len(short["TDryBul"]) == len(short["time"]) == 13


@pytest.mark.forecast
@pytest.mark.parametrize(
    ("horizon", "interval", "n"), [(3599.95, 3600, 2), (7199.95, 600, 13), (86399.99, 3600, 25)]
)
def test_uncertain_forecast_accepts_a_horizon_that_is_not_a_multiple_of_an_hour(
    horizon, interval, n
) -> None:
    out = _forecaster().get_forecast(
        POINTS,
        horizon=horizon,
        interval=interval,
        wea_tem_dry_bul="low",
        wea_sol_glo_hor="low",
        seed=5,
    )
    assert len(out["time"]) == len(out["TDryBul"]) == len(out["HGloHor"]) == n
    assert np.all(np.isfinite(out["TDryBul"])) and np.all(np.isfinite(out["HGloHor"]))


@pytest.mark.forecast
@pytest.mark.data
def test_seeded_uncertain_forecast_reproduces_the_published_reference() -> None:
    """Seed 1, level 'low' on testcase2 must reproduce testing/references (legacy tolerance rule)."""
    from data.data_manager import Data_Manager

    class Case:
        fmupath = str(REPO_ROOT / "testcases" / "testcase2" / "models" / "wrapped.fmu")
        start_time = 0.0
        step = 3600.0
        data = None
        kpi_json = None
        days_json = None
        config_json = None

    if not Path(Case.fmupath).is_file():
        pytest.skip("testcase2 wrapped.fmu is not available")
    case: Any = Case()
    case.data_manager = Data_Manager(testcase=case)
    case.data_manager.load_data_and_jsons()
    fc = Forecaster(case, str(REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"))
    out = fc.get_forecast(
        POINTS,
        horizon=24 * 3600,
        interval=3600,
        wea_tem_dry_bul="low",
        wea_sol_glo_hor="low",
        seed=1,
    )
    ref = pd.read_csv(
        REPO_ROOT
        / "testing"
        / "references"
        / "forecast"
        / "testcase2"
        / "tc2_forecast_uncertain_low.csv",
        index_col="time",
    )
    tol = 1e-3  # testing/utilities.py
    for name in POINTS:
        test, reference = np.asarray(out[name], dtype=float), ref[name].to_numpy(dtype=float)
        assert test.shape == reference.shape
        error = np.abs(test - reference)
        relative = np.where(
            np.abs(reference) > 10 * tol, error / np.maximum(np.abs(reference), 1e-300), 0.0
        )
        assert float(np.max(error + relative)) <= tol, name


# ── seeded forecasts through TestCase.get_forecast (the FMU itself is never loaded) ──────────


def _forecast_only_testcase(seed: int | None):
    """TestCase shell with the real testcase2 boundary data and a real forecaster."""
    from data.data_manager import Data_Manager

    fmupath = REPO_ROOT / "testcases" / "testcase2" / "models" / "wrapped.fmu"
    if not fmupath.is_file():
        pytest.skip("testcase2 wrapped.fmu is not available")
    tc = object.__new__(_load_testcase_class())
    tc.fmupath = str(fmupath)
    tc.config_json, tc.days_json, tc.kpi_json, tc.data = {}, {}, {}, pd.DataFrame()
    tc.start_time = 0.0
    tc.step = 3600.0
    tc.data_manager = Data_Manager(testcase=tc)
    tc.data_manager.load_data_and_jsons()
    tc.forecast_names = list(tc.data.keys())
    tc.forecaster = Forecaster(tc, str(REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"))
    tc.scenario = {
        "electricity_price": "constant",
        "time_period": None,
        "temperature_uncertainty": "medium",
        "solar_uncertainty": "low",
        "seed": seed,
    }
    return tc


def _assert_reproduces_reference(tc, horizon: float, interval: float, reference: str) -> None:
    status, message, payload = tc.get_forecast(list(tc.forecast_names), horizon, interval)
    assert status == 200, message
    ref = pd.read_csv(
        REPO_ROOT / "testing" / "references" / "testcase2" / reference, index_col="time"
    )
    tol = 1e-3  # testing/utilities.py
    assert np.allclose(payload["time"], ref.index.to_numpy(dtype=float), rtol=0.0, atol=tol), (
        reference
    )
    for name in ref.columns:
        test, expected = np.asarray(payload[name], dtype=float), ref[name].to_numpy(dtype=float)
        error = np.abs(test - expected)
        relative = np.where(
            np.abs(expected) > 10 * tol, error / np.maximum(np.abs(expected), 1e-300), 0.0
        )
        assert float(np.max(error + relative)) <= tol, (reference, name)


@pytest.mark.forecast
@pytest.mark.data
def test_seeded_forecast_sequence_reproduces_the_published_rest_references() -> None:
    """Replays testing/utilities.py::test_get_forecast_uncertain for testcase2, request by request."""
    tc = _forecast_only_testcase(seed=1)
    _assert_reproduces_reference(tc, 86400, 3600, "put_forecast_uncertain.csv")
    tc.start_time = 300.0  # five minutes later, same hour: the stored error realisation is kept
    _assert_reproduces_reference(tc, 86400, 3600, "put_forecast_uncertain_5min.csv")
    tc.start_time = 3900.0  # next hour: a new realisation, seeded with seed + test time
    _assert_reproduces_reference(tc, 86400, 3600, "put_forecast_uncertain_next_hour.csv")
    assert tc.get_forecast(list(tc.forecast_names), 50 * 3600, 3600)[0] == 400
    _assert_reproduces_reference(tc, 24 * 3600, 1800, "put_forecast_uncertain_interval.csv")
    _assert_reproduces_reference(tc, 48 * 3600, 3600, "put_forecast_uncertain_horizon.csv")


@pytest.mark.forecast
@pytest.mark.data
def test_seed_zero_gives_a_reproducible_forecast() -> None:
    """Seed 0 is reported as applied by set_scenario, so it must seed the error model."""
    first = _forecast_only_testcase(seed=0).get_forecast(["TDryBul", "HGloHor"], 86400, 3600)[2]
    second = _forecast_only_testcase(seed=0).get_forecast(["TDryBul", "HGloHor"], 86400, 3600)[2]
    unseeded = _forecast_only_testcase(seed=None).get_forecast(["TDryBul", "HGloHor"], 86400, 3600)[
        2
    ]
    assert first["TDryBul"] == second["TDryBul"]
    assert first["HGloHor"] == second["HGloHor"]
    assert first["TDryBul"] != unseeded["TDryBul"]


# ── closed-form scenario, timing and KPI contract ────────────────────────────────────────────


@pytest.mark.parametrize("u", [{}, {"ove_u": None, "ove_activate": None}])
def test_nothing_is_passed_to_the_fmu_when_no_input_is_overwritten(u) -> None:
    tc = _make_testcase()
    status, message, _ = tc.advance(u)
    assert status == 200, message
    assert tc.fmu.input_objects[-1] is None


def test_time_period_scenario_is_two_weeks_around_the_day_after_one_week_of_warm_up() -> None:
    tc = _make_testcase()
    status, message, _ = tc.set_scenario({"time_period": "peak_heat_day"})  # days_json: day 20
    assert status == 200, message
    day = 86400.0
    assert tc.initial_time == tc.start_time == 13 * day
    assert tc.end_time == 27 * day
    assert tc.fmu.calls[-1] == (6 * day, 13 * day)


def test_the_test_stops_exactly_at_the_end_time(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)  # a finished scenario is stored in the working directory
    tc = _make_testcase()
    # pytz may be a bare stub on machines without the simulation stack
    pytz_module = sys.modules[type(tc).__module__].pytz
    monkeypatch.setattr(pytz_module, "UTC", datetime.timezone.utc, raising=False)
    monkeypatch.setattr(pytz_module, "utc", datetime.timezone.utc, raising=False)
    assert tc.initialize(0.0, 0.0, end_time=2 * tc.step)[0] == 200
    _advance(tc, n=2)
    assert tc.start_time == 2 * tc.step
    assert tc.scenario_end is True
    simulated = len(tc.fmu.calls)
    tc.advance({})
    assert len(tc.fmu.calls) == simulated
    assert tc.start_time == 2 * tc.step


def test_time_ratio_is_the_controller_time_divided_by_the_control_step(monkeypatch) -> None:
    tc = _make_testcase()
    ticks = iter(
        np.arange(0.0, 900.0, 9.0).tolist()
    )  # every clock reading is 9 s after the previous one
    monkeypatch.setattr(
        sys.modules[type(tc).__module__], "time", types.SimpleNamespace(time=lambda: next(ticks))
    )
    _advance(tc, n=3)
    assert tc.get_kpis()[2]["time_rat"] == pytest.approx(9.0 / tc.step, rel=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), "abc", None])
def test_get_results_rejects_an_invalid_time_window(bad) -> None:
    tc = _make_testcase()
    _advance(tc)
    assert tc.get_results(["tz_y"], bad, 900.0)[0] == 400
    assert tc.get_results(["tz_y"], 0.0, bad)[0] == 400


def test_core_kpis_of_constant_loads_match_the_closed_form() -> None:
    """Constant 1 kW electricity, 2 kW gas, 3 kW district heating, 1e-5 m3/s water, zone 1 K too cold."""
    tc = _make_testcase(all_sources=True)
    assert tc.initialize(7200.0, 3600.0)[0] == 200  # the hour of warm-up must not count
    hours = 2.0
    _advance(tc, n=int(hours * 3600 / tc.step))
    status, message, kpis = tc.get_kpis()
    assert status == 200, message
    kw = {"ele": P_ELE / 1000.0, "gas": P_GAS / 1000.0, "dih": P_DIH / 1000.0}
    expected = {
        "tdis_tot": 1.0 * hours,
        "idis_tot": 0.0,
        "ener_tot": (kw["ele"] + kw["gas"] + kw["dih"]) * hours / AREA,
        "pele_tot": kw["ele"] / AREA,
        "pgas_tot": kw["gas"] / AREA,
        "pdih_tot": kw["dih"] / AREA,
        "cost_tot": (
            (
                PRICE["PriceElectricPowerConstant"] * kw["ele"]
                + PRICE["PriceGasPower"] * kw["gas"]
                + PRICE["PriceDistrictHeatingPower"] * kw["dih"]
            )
            * hours
            + PRICE["PriceFreshWaterFlowRate"] * V_WAT * hours * 3600.0
        )
        / AREA,
        "emis_tot": (
            EMISSIONS["EmissionsElectricPower"] * kw["ele"]
            + EMISSIONS["EmissionsGasPower"] * kw["gas"]
            + EMISSIONS["EmissionsDistrictHeatingPower"] * kw["dih"]
        )
        * hours
        / AREA,
    }
    for name, value in expected.items():
        assert kpis[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name


def test_version_txt_falls_back_to_package_directory_outside_repo_cwd(
    monkeypatch, tmp_path
) -> None:
    """TestCase.__init__ must locate version.txt even when CWD has no version.txt."""
    TestCase = _load_testcase_class()
    fmu_path = REPO_ROOT / "testcases" / "testcase2" / "models" / "wrapped.fmu"
    if not fmu_path.is_file():
        pytest.skip("testcase2 wrapped.fmu is not available")
    fake_fmu = _ReactiveFmu()
    monkeypatch.setattr(sys.modules[TestCase.__module__], "load_fmu", lambda _p: fake_fmu)
    monkeypatch.chdir(tmp_path)
    tc = TestCase(
        fmupath=str(fmu_path),
        forecast_uncertainty_params_path=str(
            REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"
        ),
    )
    assert tc.version.strip() == (REPO_ROOT / "version.txt").read_text().strip()


def test_initialize_and_set_scenario_reset_fmu_uncertainty_and_forecast_cache() -> None:
    """Verify initialize resets FMU state and set_scenario normalizes 'none' & resets error cache."""
    tc = _make_testcase()
    _advance(tc, {"ove_u": 300.15, "ove_activate": 1})
    assert tc.fmu.inputs["ove_activate"] == 1.0
    assert tc.initialize(0.0, 0.0)[0] == 200
    assert tc.fmu.inputs == {"ove_u": BASELINE_SETPOINT, "ove_activate": 0.0}

    assert (
        tc.set_scenario({"temperature_uncertainty": "low", "solar_uncertainty": "high", "seed": 5})[
            0
        ]
        == 200
    )
    assert tc.scenario["temperature_uncertainty"] == "low"
    assert tc.scenario["solar_uncertainty"] == "high"
    assert tc.forecaster.reset_stored_error.call_count >= 2

    prev_resets = tc.forecaster.reset_stored_error.call_count
    assert (
        tc.set_scenario(
            {"temperature_uncertainty": "none", "solar_uncertainty": "none", "seed": 99}
        )[0]
        == 200
    )
    assert tc.scenario["temperature_uncertainty"] is None
    assert tc.scenario["solar_uncertainty"] is None
    assert tc.forecaster.reset_stored_error.call_count == prev_resets + 1
