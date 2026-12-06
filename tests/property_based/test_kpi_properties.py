"""Hypothesis property-based tests for kpis/kpi_calculator.py against tests/ref/kpi_oracles.py."""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, strategies as st

from kpis.kpi_calculator import KPI_Calculator
from tests.ref.kpi_oracles import (
    actuator_total_variation_ref,
    energy_kwh_per_m2_ref,
    iaq_discomfort_ref,
    thermal_discomfort_ref,
    time_weighted_bin_mean_peak_kw_per_m2_ref,
    weighted_energy_ref,
)
from tests.ref.tolerances import EXACT_ATOL, EXACT_RTOL
from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import declare_regimes, mark_regime

pytestmark = [
    pytest.mark.property,
    pytest.mark.kpis,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("KPI Calculator"),
]


class _FakeDataManager:
    """Deterministic in-memory schedule/price/emission lookup matching Data_Manager.get_data()."""

    def __init__(self, series_fn) -> None:
        self._series_fn = series_fn

    def get_data(self, index=None, variables=None, **_kwargs):
        idx = np.asarray(index, dtype=np.float64)
        out = {"time": idx.tolist()}
        for v in variables or []:
            out[v] = self._series_fn(v, idx).tolist()
        return out


class _FakeTestCase:
    """Minimal duck-typed TestCase exposing only what KPI_Calculator reads/writes."""

    def __init__(
        self,
        *,
        area: float,
        kpi_json: dict[str, list[str]],
        y_store: dict[str, list[float]],
        initial_time: float = 0.0,
        data_fn=None,
    ) -> None:
        self.area = float(area)
        self.kpi_json = kpi_json
        self.y_store = y_store
        self.initial_time = float(initial_time)
        self.elapsed_control_time_ratio = [0.01, 0.02]
        self.data_manager = _FakeDataManager(
            data_fn or (lambda _v, idx: np.full_like(idx, 1.0, dtype=np.float64))
        )
        # Dynamic attributes populated by KPI_Calculator methods (typed for ty)
        self.ener_tot: Any = None
        self.ener_dict: Any = {}
        self.ener_dict_by_source: Any = {}
        self.cost_tot: Any = None
        self.cost_dict: Any = {}
        self.cost_dict_by_source: Any = {}
        self.emis_tot: Any = None
        self.emis_dict: Any = {}
        self.emis_dict_by_source: Any = {}
        self.pele_tot: Any = None
        self.pele_dict: Any = None
        self.pgas_tot: Any = None
        self.pgas_dict: Any = None
        self.pdih_tot: Any = None
        self.pdih_dict: Any = None
        self.tdis_tot: Any = None
        self.tdis_dict: Any = {}
        self.idis_tot: Any = None
        self.idis_dict: Any = {}
        self.atvl_tot: Any = None
        self.atvl_dict: Any = {}
        self.atvl_dict_by_source: Any = {}
        self.time_rat: Any = None
        self.ldfs: Any = None
        self.ppks: Any = None

    def _get_area(self) -> float:
        return self.area

    def _get_elapsed_control_time_ratio(self) -> list[float]:
        return self.elapsed_control_time_ratio


@st.composite
def monotonic_time_and_series(draw, min_len: int = 4, max_len: int = 24):
    """Draw strictly increasing time vector [s] and non-negative power series [W]."""
    n = draw(st.integers(min_value=min_len, max_value=max_len))
    dts = draw(
        st.lists(
            st.floats(min_value=30.0, max_value=900.0, allow_nan=False, allow_infinity=False),
            min_size=n - 1,
            max_size=n - 1,
        )
    )
    t = np.concatenate([[0.0], np.cumsum(dts)])
    p1 = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=np.float64,
    )
    p2 = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=np.float64,
    )
    return t, p1, p2


@pytest.mark.differential
@pytest.mark.regression
@story(
    "Incremental vs one-shot energy, cost & emissions match exact SI oracles (kills PY-01, PY-10)"
)
@severity(Severity.BLOCKER)
@given(
    data=monotonic_time_and_series(),
    area=st.floats(min_value=10.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    price_ele=st.floats(min_value=0.05, max_value=1.5, allow_nan=False, allow_infinity=False),
    price_gas=st.floats(min_value=0.02, max_value=0.5, allow_nan=False, allow_infinity=False),
    emis_ele=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    emis_gas=st.floats(min_value=0.1, max_value=0.4, allow_nan=False, allow_infinity=False),
)
def test_kpi_energy_cost_emissions_exact_si_and_incremental_equals_oneshot(
    data, area: float, price_ele: float, price_gas: float, emis_ele: float, emis_gas: float
) -> None:
    """Incremental mid-run KPI calls MUST match one-shot end-of-run totals AND *_dict_by_source.

    Directly kills:
      - PY-01: O(N^2) quadratic double-counting in ener/cost/emis_dict_by_source
      - PY-10: 6-digit truncated 2.77778e-7 factor vs exact 1/3_600_000
    """
    t, p_ele, p_gas = data
    kpi_json = {"ElectricPower": ["p_ele_y"], "GasPower": ["p_gas_y"]}

    def _data_fn(var: str, idx: np.ndarray) -> np.ndarray:
        mapping = {
            "PriceElectricPowerConstant": price_ele,
            "PriceGasPower": price_gas,
            "EmissionsElectricPower": emis_ele,
            "EmissionsGasPower": emis_gas,
        }
        return np.full_like(idx, mapping[var], dtype=np.float64)

    # Golden Ruler expectations
    ref_ener, ref_ener_d = energy_kwh_per_m2_ref(t, {"p_ele_y": p_ele, "p_gas_y": p_gas}, area)
    ref_cost, ref_cost_d = weighted_energy_ref(
        t,
        {"p_ele_y": p_ele, "p_gas_y": p_gas},
        {
            "p_ele_y": np.full_like(t, price_ele),
            "p_gas_y": np.full_like(t, price_gas),
        },
        area,
    )
    ref_emis, ref_emis_d = weighted_energy_ref(
        t,
        {"p_ele_y": p_ele, "p_gas_y": p_gas},
        {
            "p_ele_y": np.full_like(t, emis_ele),
            "p_gas_y": np.full_like(t, emis_gas),
        },
        area,
    )

    # 1) One-shot evaluation
    tc_one = _FakeTestCase(
        area=area,
        kpi_json=kpi_json,
        y_store={"time": t.tolist(), "p_ele_y": p_ele.tolist(), "p_gas_y": p_gas.tolist()},
        data_fn=_data_fn,
    )
    cal_one = KPI_Calculator(tc_one)
    assert math.isclose(cal_one.get_energy(), ref_ener, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
    assert math.isclose(
        cal_one.get_cost("Constant"), ref_cost, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL
    )
    assert math.isclose(cal_one.get_emissions(), ref_emis, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)

    # 2) Incremental evaluation at every step (simulates RL reward / live telemetry polling)
    y_inc: dict[str, list[float]] = {
        "time": [float(t[0])],
        "p_ele_y": [float(p_ele[0])],
        "p_gas_y": [float(p_gas[0])],
    }
    tc_inc = _FakeTestCase(area=area, kpi_json=kpi_json, y_store=y_inc, data_fn=_data_fn)
    cal_inc = KPI_Calculator(tc_inc)
    for k in range(1, len(t)):
        y_inc["time"].append(float(t[k]))
        y_inc["p_ele_y"].append(float(p_ele[k]))
        y_inc["p_gas_y"].append(float(p_gas[k]))
        cal_inc.get_energy()
        cal_inc.get_cost("Constant")
        cal_inc.get_emissions()

    assert math.isclose(tc_inc.ener_tot, ref_ener, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
    assert math.isclose(tc_inc.cost_tot, ref_cost, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
    assert math.isclose(tc_inc.emis_tot, ref_emis, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
    # Critical PY-01 contract: *_dict_by_source MUST match per-signal totals (never O(N^2) inflated!)
    assert math.isclose(
        tc_inc.ener_dict_by_source["ElectricPower_p_ele_y"],
        ref_ener_d["p_ele_y"],
        rel_tol=EXACT_RTOL,
        abs_tol=EXACT_ATOL,
    )
    assert math.isclose(
        tc_inc.cost_dict_by_source["GasPower_p_gas_y"],
        ref_cost_d["p_gas_y"],
        rel_tol=EXACT_RTOL,
        abs_tol=EXACT_ATOL,
    )
    assert math.isclose(
        tc_inc.emis_dict_by_source["ElectricPower_p_ele_y"],
        ref_emis_d["p_ele_y"],
        rel_tol=EXACT_RTOL,
        abs_tol=EXACT_ATOL,
    )


@pytest.mark.differential
@pytest.mark.regression
@story("15-min peak demand is invariant to CVODE adaptive timestamp clustering (kills PY-02)")
@severity(Severity.CRITICAL)
@given(
    low_w=st.floats(min_value=10.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    spike_w=st.floats(min_value=2000.0, max_value=8000.0, allow_nan=False, allow_infinity=False),
    n_cluster=st.integers(min_value=5, max_value=40),
    area=st.floats(min_value=20.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_peak_demand_invariant_to_nonuniform_cvode_timestamp_clustering(
    low_w: float, spike_w: float, n_cluster: int, area: float
) -> None:
    """15-minute peak demand MUST be the time-weighted integral, invariant to CVODE event density.

    Constructs a 900 s bin with a 1-second spike of `spike_w` sampled `n_cluster` times by CVODE,
    followed by 899 seconds at `low_w`. Unweighted `.resample('15T').mean()` explodes toward
    `spike_w`, whereas the true time-weighted 15-min mean stays near `low_w`. Kills PY-02.
    """
    t_spike = np.linspace(0.0, 1.0, n_cluster, endpoint=True)
    t = np.concatenate([t_spike, [1.001, 450.0, 899.999, 900.0]])
    p = np.concatenate([np.full(n_cluster, spike_w), [low_w, low_w, low_w, low_w]])

    ref_peak, ref_dict = time_weighted_bin_mean_peak_kw_per_m2_ref(t, {"p_ele_y": p}, area, 900.0)
    tc = _FakeTestCase(
        area=area,
        kpi_json={"ElectricPower": ["p_ele_y"]},
        y_store={"time": t.tolist(), "p_ele_y": p.tolist()},
    )
    cal = KPI_Calculator(tc)
    got_peak = cal.get_peak_electricity()
    assert math.isclose(got_peak, ref_peak, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(tc.pele_dict["p_ele_y"], ref_dict["p_ele_y"], rel_tol=1e-6, abs_tol=1e-9)


@pytest.mark.differential
@pytest.mark.regression
@story("15-min peak demand handles non-zero start time and empty interior gaps without NaN")
@severity(Severity.CRITICAL)
def test_peak_demand_nonzero_start_and_sparse_gap_matches_golden_ruler() -> None:
    """Verify _compute_peak_demand with k_min > 0 and an empty 900 s interior bin (kills diff survivors)."""
    # Starts at t = 1800 s (k_min = 2 != 0), with a sparse segment spanning an interior bin
    # and a flat second segment at t = 5400..6300 s.
    t = np.array([1800.0, 2700.0, 5400.0, 6300.0], dtype=np.float64)
    p = np.array([1000.0, 1000.0, 4000.0, 4000.0], dtype=np.float64)
    area = 100.0
    ref_peak, ref_dict = time_weighted_bin_mean_peak_kw_per_m2_ref(t, {"p_ele_y": p}, area, 900.0)
    tc = _FakeTestCase(
        area=area,
        kpi_json={"ElectricPower": ["p_ele_y"]},
        y_store={"time": t.tolist(), "p_ele_y": p.tolist()},
    )
    cal = KPI_Calculator(tc)
    got_peak = cal.get_peak_electricity()
    assert math.isfinite(got_peak)
    assert math.isclose(got_peak, ref_peak, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(tc.pele_dict["p_ele_y"], ref_dict["p_ele_y"], rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.regression
@story("Peak attribution populates every ElectricPower source (kills PY-03)")
@severity(Severity.CRITICAL)
@given(
    p1=st.floats(min_value=100.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    p2=st.floats(min_value=100.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    area=st.floats(min_value=20.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_peak_attribution_populates_all_sources_and_signals(
    p1: float, p2: float, area: float
) -> None:
    """Peak attribution dict MUST include signals from EVERY ElectricPower source (kills PY-03)."""
    t = [0.0, 300.0, 600.0, 900.0]
    kpi_json = {"ElectricPower": ["fan_y", "coo_y"], "ElectricPowerSub": ["pump_y"]}
    tc = _FakeTestCase(
        area=area,
        kpi_json=kpi_json,
        y_store={
            "time": t,
            "fan_y": [p1] * 4,
            "coo_y": [p2] * 4,
            "pump_y": [p1] * 4,
        },
    )
    cal = KPI_Calculator(tc)
    # Register both sources cleanly via standard ElectricPower suffix if supported
    cal.sources_pele = ["ElectricPower", "ElectricPowerSub"]
    cal.pele_dict = OrderedDict({"fan_y": 0.0, "coo_y": 0.0, "pump_y": 0.0})
    peak = cal.get_peak_electricity()
    assert math.isclose(sum(tc.pele_dict.values()), peak, rel_tol=1e-9, abs_tol=1e-9), (
        f"Peak dict {tc.pele_dict} missed signals compared to total peak {peak}"
    )


@pytest.mark.differential
@pytest.mark.regression
@story(
    "Actuator travel equals exact total variation and stays finite on duplicate CVODE timestamps (kills PY-04)"
)
@severity(Severity.CRITICAL)
@given(
    vals=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=20,
    ),
    dup_idx=st.integers(min_value=1, max_value=18),
)
def test_actuator_travel_exact_tv_and_safe_on_duplicate_cvode_timestamps(
    vals: list[float], dup_idx: int
) -> None:
    """Actuator travel MUST equal exact total variation and never NaN on duplicate timestamps.

    Directly kills PY-04 (`np.gradient` divide-by-zero) and PY-01 (`atvl_dict_by_source` O(N^2)).
    """
    n = len(vals)
    idx = min(dup_idx, n - 1)
    t = [float(i * 60) for i in range(n)]
    # Inject a duplicate CVODE event timestamp at `idx`
    t_dup = [*t[:idx], t[idx], t[idx], *t[idx + 1 :]]
    y_dup = [*vals[:idx], vals[idx], vals[idx], *vals[idx + 1 :]]
    ref_tv = actuator_total_variation_ref(t_dup, y_dup)

    y_store = {"time": [t_dup[0]], "valve_y": [y_dup[0]]}
    tc = _FakeTestCase(
        area=100.0,
        kpi_json={"ActuatorTravel[1]": ["valve_y"]},
        y_store=y_store,
    )
    cal = KPI_Calculator(tc)
    for k in range(1, len(t_dup)):
        y_store["time"].append(t_dup[k])
        y_store["valve_y"].append(y_dup[k])
        got = cal.get_actuator_travel()
        assert math.isfinite(got)

    assert math.isclose(tc.atvl_tot, ref_tv, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
    assert math.isclose(
        tc.atvl_dict_by_source["1_valve_y"], ref_tv, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL
    )


@pytest.mark.differential
@story("Multi-zone thermal & IAQ discomfort match exact trapezoidal Golden Rulers")
@severity(Severity.CRITICAL)
@given(
    data=monotonic_time_and_series(),
    lo_k=st.floats(min_value=290.0, max_value=294.0, allow_nan=False, allow_infinity=False),
    band_k=st.floats(min_value=1.0, max_value=6.0, allow_nan=False, allow_infinity=False),
)
def test_thermal_and_iaq_discomfort_match_golden_ruler(data, lo_k: float, band_k: float) -> None:
    """Thermal and CO2 discomfort must match exact trapezoidal Golden Rulers across multi-zones."""
    t, raw1, raw2 = data
    hi_k = lo_k + band_k
    tz1 = 285.0 + (raw1 / 5000.0) * 20.0
    tz2 = 285.0 + (raw2 / 5000.0) * 20.0
    co2 = 400.0 + (raw1 / 5000.0) * 1600.0
    declare_regimes("below_lower", "in_comfort_band", "above_upper", "co2_exceeded")
    if np.any(tz1 < lo_k) or np.any(tz2 < lo_k):
        mark_regime("below_lower")
    if np.any((tz1 >= lo_k) & (tz1 <= hi_k)):
        mark_regime("in_comfort_band")
    if np.any(tz1 > hi_k) or np.any(tz2 > hi_k):
        mark_regime("above_upper")
    if np.any(co2 > 1000.0):
        mark_regime("co2_exceeded")

    def _data_fn(var: str, idx: np.ndarray) -> np.ndarray:
        if var.startswith("LowerSetp"):
            return np.full_like(idx, lo_k)
        if var.startswith("UpperSetp"):
            return np.full_like(idx, hi_k)
        if var.startswith("UpperCO2"):
            return np.full_like(idx, 1000.0)
        raise KeyError(var)

    kpi_json = {
        "AirZoneTemperature[1]": ["tz1_y"],
        "AirZoneTemperature[2]": ["tz2_y"],
        "CO2Concentration[1]": ["co2_y"],
    }
    tc = _FakeTestCase(
        area=48.0,
        kpi_json=kpi_json,
        y_store={
            "time": t.tolist(),
            "tz1_y": tz1.tolist(),
            "tz2_y": tz2.tolist(),
            "co2_y": co2.tolist(),
        },
        data_fn=_data_fn,
    )
    cal = KPI_Calculator(tc)
    ref_tdis, _ = thermal_discomfort_ref(
        t,
        {"1": tz1, "2": tz2},
        {"1": np.full_like(t, lo_k), "2": np.full_like(t, lo_k)},
        {"1": np.full_like(t, hi_k), "2": np.full_like(t, hi_k)},
    )
    ref_idis, _ = iaq_discomfort_ref(t, {"1": co2}, {"1": np.full_like(t, 1000.0)})
    assert math.isclose(
        cal.get_thermal_discomfort(), ref_tdis, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL
    )
    assert math.isclose(cal.get_iaq_discomfort(), ref_idis, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)


@pytest.mark.regression
@story("Zero-power load factor returns finite 0.0 instead of NaN/None")
@severity(Severity.NORMAL)
def test_load_factors_zero_power_does_not_return_none_silently() -> None:
    """All-zero power trajectory must yield finite 0.0 load factor rather than NaN/None."""
    tc = _FakeTestCase(
        area=50.0,
        kpi_json={"ElectricPower": ["fan_y"]},
        y_store={"time": [0.0, 900.0], "fan_y": [0.0, 0.0]},
    )
    cal = KPI_Calculator(tc)
    ldfs = cal.get_load_factors()
    assert ldfs is not None
    assert "fan_y" in ldfs
    assert ldfs["fan_y"] == 0.0


@pytest.mark.differential
@story(
    "All energy carriers (Electric, Gas, DistrictHeating, FreshWater), tariffs, load factors, and time ratio match oracles"
)
@severity(Severity.CRITICAL)
@given(
    p_ele=st.floats(min_value=100.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    p_gas=st.floats(min_value=200.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    p_dih=st.floats(min_value=150.0, max_value=4000.0, allow_nan=False, allow_infinity=False),
    area=st.floats(min_value=25.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    tariff=st.sampled_from(["Constant", "Dynamic", "HighlyDynamic"]),
)
def test_multicarrier_peaks_cost_tariffs_load_factors_and_time_ratio(
    p_ele: float, p_gas: float, p_dih: float, area: float, tariff: str
) -> None:
    """Verify ElectricPower, GasPower, DistrictHeatingPower, FreshWater, load factors, and time_rat."""
    declare_regimes("Constant", "Dynamic", "HighlyDynamic")
    mark_regime(tariff)
    t = np.array([0.0, 900.0, 1800.0, 2700.0], dtype=np.float64)
    ele_arr = np.array([p_ele, p_ele, 0.5 * p_ele, 0.5 * p_ele], dtype=np.float64)
    gas_arr = np.array([0.25 * p_gas, 0.25 * p_gas, p_gas, p_gas], dtype=np.float64)
    dih_arr = np.array([p_dih, p_dih, p_dih, p_dih], dtype=np.float64)
    wat_arr = np.array([0.001, 0.001, 0.001, 0.001], dtype=np.float64)

    rates = {
        "PriceElectricPowerConstant": 0.20,
        "PriceElectricPowerDynamic": 0.30,
        "PriceElectricPowerHighlyDynamic": 0.45,
        "PriceGasPower": 0.08,
        "PriceDistrictHeatingPower": 0.12,
        "PriceFreshWaterFlowRate": 0.05,
        "EmissionsElectricPower": 0.40,
        "EmissionsGasPower": 0.20,
        "EmissionsDistrictHeatingPower": 0.15,
    }

    kpi_json = {
        "ElectricPower": ["ele_y"],
        "GasPower": ["gas_y"],
        "DistrictHeatingPower": ["dih_y"],
        "FreshWaterFlowRate": ["wat_y"],
    }
    tc = _FakeTestCase(
        area=area,
        kpi_json=kpi_json,
        y_store={
            "time": t.tolist(),
            "ele_y": ele_arr.tolist(),
            "gas_y": gas_arr.tolist(),
            "dih_y": dih_arr.tolist(),
            "wat_y": wat_arr.tolist(),
        },
        data_fn=lambda v, idx: np.full_like(idx, rates[v], dtype=np.float64),
    )
    cal = KPI_Calculator(tc)

    # Peak demand across all three carriers
    ref_pele, ref_pele_d = time_weighted_bin_mean_peak_kw_per_m2_ref(
        t, {"ele_y": ele_arr}, area, 900.0
    )
    ref_pgas, ref_pgas_d = time_weighted_bin_mean_peak_kw_per_m2_ref(
        t, {"gas_y": gas_arr}, area, 900.0
    )
    ref_pdih, ref_pdih_d = time_weighted_bin_mean_peak_kw_per_m2_ref(
        t, {"dih_y": dih_arr}, area, 900.0
    )

    assert math.isclose(cal.get_peak_electricity(), ref_pele, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(tc.pele_dict["ele_y"], ref_pele_d["ele_y"], rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(cal.get_peak_gas(), ref_pgas, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(tc.pgas_dict["gas_y"], ref_pgas_d["gas_y"], rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(cal.get_peak_district_heating(), ref_pdih, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(tc.pdih_dict["dih_y"], ref_pdih_d["dih_y"], rel_tol=1e-6, abs_tol=1e-9)

    # Energy, Cost (under selected tariff), Emissions, Load Factors, Computational Time Ratio
    ener = cal.get_energy()
    assert ener > 0.0 and math.isfinite(ener)
    cost = cal.get_cost(scenario=tariff)
    assert cost > 0.0 and math.isfinite(cost)
    emis = cal.get_emissions()
    assert emis > 0.0 and math.isfinite(emis)

    ldfs = cal.get_load_factors()
    assert ldfs is not None and "ele_y" in ldfs
    assert 0.0 < ldfs["ele_y"] <= 1.0 + 1e-9
    ppks = cal.get_power_peaks()
    assert ppks is not None and math.isclose(ppks["ele_y"], p_ele, rel_tol=1e-9)

    time_rat = cal.get_computational_time_ratio()
    assert math.isclose(time_rat, 0.015, rel_tol=1e-12)

    # Empty-carrier testcase must return None cleanly for absent carriers
    tc_empty = _FakeTestCase(
        area=area,
        kpi_json={"AirZoneTemperature[1]": ["tz_y"]},
        y_store={"time": t.tolist(), "tz_y": [295.0] * 4},
    )
    cal_empty = KPI_Calculator(tc_empty)
    assert cal_empty.get_peak_electricity() is None and tc_empty.pele_dict is None
    assert cal_empty.get_peak_gas() is None and tc_empty.pgas_dict is None
    assert cal_empty.get_peak_district_heating() is None and tc_empty.pdih_dict is None


@pytest.mark.regression
@story(
    "Partial leading/trailing 15-min slivers never distort peak demand and mid-run peak is monotone"
)
@severity(Severity.CRITICAL)
def test_peak_demand_ignores_partial_slivers_and_is_monotone_after_first_complete_bin() -> None:
    """F-06 contract: partial leading/trailing slivers cannot beat complete 900 s bins,
    and once a complete bin exists, peak demand never decreases as more time elapses."""
    area = 1.0
    # Leading 30 s high-power sliver [870, 900] + complete bin [900, 1800] at 1000 W
    # + trailing 30 s high-power sliver [1800, 1830] at 10000 W.
    t_full = np.array([870.0, 900.0, 1350.0, 1800.0, 1830.0], dtype=np.float64)
    p_full = np.array([10000.0, 1000.0, 1000.0, 1000.0, 10000.0], dtype=np.float64)
    tc = _FakeTestCase(
        area=area,
        kpi_json={"ElectricPower": ["p_ele_y"]},
        y_store={"time": t_full.tolist(), "p_ele_y": p_full.tolist()},
    )
    cal = KPI_Calculator(tc)
    # Only the complete bin [900, 1800] (average 1000 W = 1.0 kW/m2) is eligible.
    assert math.isclose(cal.get_peak_electricity(), 1.0, rel_tol=1e-9, abs_tol=1e-12)

    # Mid-run monotonicity once the first complete bin [0, 900] finishes:
    # Step 1 finishes [0, 900] at 1000 W; step 2 adds a partial spike [900, 930] at 5000 W;
    # step 3 finishes [900, 1800] at 100 W -> peak must stay 1.0 throughout (never spike then drop!).
    y_prog: dict[str, list[float]] = {"time": [0.0, 900.0], "p_ele_y": [1000.0, 1000.0]}
    tc_prog = _FakeTestCase(area=area, kpi_json={"ElectricPower": ["p_ele_y"]}, y_store=y_prog)
    cal_prog = KPI_Calculator(tc_prog)
    p1 = cal_prog.get_peak_electricity()
    y_prog["time"].append(930.0)
    y_prog["p_ele_y"].append(5000.0)
    p2 = cal_prog.get_peak_electricity()
    y_prog["time"].extend([930.001, 1800.0])
    y_prog["p_ele_y"].extend([100.0, 100.0])
    p3 = cal_prog.get_peak_electricity()
    assert p2 >= p1 - 1e-12 and p3 >= p2 - 1e-12
    assert math.isclose(p1, 1.0, rel_tol=1e-9)
    assert math.isclose(p2, 1.0, rel_tol=1e-9)
    assert math.isclose(p3, 1.0, rel_tol=1e-9)


@pytest.mark.differential
@story(
    "Peak demand matches independent dense uniform-grid midpoint quadrature (kills transcription bias)"
)
@severity(Severity.CRITICAL)
@given(
    p_vals=st.lists(
        st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=12,
    ),
    area=st.floats(min_value=10.0, max_value=300.0, allow_nan=False, allow_infinity=False),
)
def test_peak_demand_matches_independent_dense_quadrature(p_vals: list[float], area: float) -> None:
    """Independently evaluate each complete 900 s bin by 1-second midpoint quadrature of the
    piecewise-linear interpolant — completely distinct algorithm from analytic bin splitting."""
    # Non-uniform timestamps spanning 3 complete 900 s bins [0, 2700]
    t = np.linspace(0.0, 2700.0, len(p_vals), dtype=np.float64)
    p = np.asarray(p_vals, dtype=np.float64)
    tc = _FakeTestCase(
        area=area,
        kpi_json={"ElectricPower": ["p_ele_y"]},
        y_store={"time": t.tolist(), "p_ele_y": p.tolist()},
    )
    got = KPI_Calculator(tc).get_peak_electricity()
    # Independent dense midpoint quadrature on 1 s grid over each complete bin [k*900, (k+1)*900]
    bin_means = []
    for k in range(3):
        grid = k * 900.0 + np.arange(900, dtype=np.float64) + 0.5
        bin_means.append(float(np.mean(np.interp(grid, t, p))) / area / 1000.0)
    assert math.isclose(got, max(bin_means), rel_tol=1e-4, abs_tol=1e-7)
