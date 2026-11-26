"""Hypothesis RuleBasedStateMachine proving KPI_Calculator matches Golden Rulers across any call order."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import strategies as st
from hypothesis.stateful import invariant, rule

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
from tests.support.stateful_observability import ObservableStateMachine

pytestmark = [
    pytest.mark.stateful,
    pytest.mark.differential,
    pytest.mark.kpis,
    epic("3. Stateful Lifecycle & Sequence Invariants"),
    feature("KPI_Calculator Incremental Equivalence FSM"),
]


class _FsmDataManager:
    def get_data(self, index=None, variables=None, **_kwargs):
        idx = np.asarray(index, dtype=np.float64)
        out = {"time": idx.tolist()}
        for v in variables or []:
            if v.startswith("LowerSetp"):
                out[v] = np.full_like(idx, 294.15).tolist()
            elif v.startswith("UpperSetp"):
                out[v] = np.full_like(idx, 297.15).tolist()
            elif v.startswith("UpperCO2"):
                out[v] = np.full_like(idx, 1000.0).tolist()
            elif v.startswith("PriceElectricPower"):
                out[v] = np.full_like(idx, 0.25).tolist()
            elif v.startswith("PriceGasPower"):
                out[v] = np.full_like(idx, 0.08).tolist()
            elif v.startswith("EmissionsElectricPower"):
                out[v] = np.full_like(idx, 0.45).tolist()
            elif v.startswith("EmissionsGasPower"):
                out[v] = np.full_like(idx, 0.20).tolist()
            else:
                out[v] = np.zeros_like(idx).tolist()
        return out


class _FsmCase:
    def __init__(self, area: float = 100.0) -> None:
        self.area = area
        self.initial_time = 0.0
        self.elapsed_control_time_ratio = [0.005]
        self.ener_dict_by_source: dict[str, float] = {}
        self.cost_dict_by_source: dict[str, float] = {}
        self.emis_dict_by_source: dict[str, float] = {}
        self.atvl_dict_by_source: dict[str, float] = {}
        self.kpi_json = {
            "AirZoneTemperature[1]": ["tz_y"],
            "CO2Concentration[1]": ["co2_y"],
            "ElectricPower": ["pe_y"],
            "GasPower": ["pg_y"],
            "ActuatorTravel[1]": ["v_y"],
        }
        self.y_store = {
            "time": [0.0],
            "tz_y": [295.0],
            "co2_y": [600.0],
            "pe_y": [500.0],
            "pg_y": [1000.0],
            "v_y": [0.2],
        }
        self.data_manager = _FsmDataManager()

    def _get_area(self) -> float:
        return self.area

    def _get_elapsed_control_time_ratio(self) -> list[float]:
        return self.elapsed_control_time_ratio


@story("Interleaved KPI queries, duplicate CVODE timestamps & resets always match Golden Rulers")
@severity(Severity.BLOCKER)
class KpiIncrementalStateMachine(ObservableStateMachine):
    """Drives interleaved simulation appends, duplicate CVODE timestamps, KPI queries, and resets."""

    def __init__(self) -> None:
        super().__init__()
        self.tc = _FsmCase(area=100.0)
        self.cal = KPI_Calculator(self.tc)
        self.t_cur = 0.0

    @rule(
        dt=st.floats(min_value=0.0, max_value=900.0, allow_nan=False, allow_infinity=False),
        tz=st.floats(min_value=286.0, max_value=304.0, allow_nan=False, allow_infinity=False),
        co2=st.floats(min_value=400.0, max_value=1600.0, allow_nan=False, allow_infinity=False),
        pe=st.floats(min_value=0.0, max_value=4000.0, allow_nan=False, allow_infinity=False),
        pg=st.floats(min_value=0.0, max_value=6000.0, allow_nan=False, allow_infinity=False),
        val=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def append_sample(
        self, dt: float, tz: float, co2: float, pe: float, pg: float, val: float
    ) -> None:
        """Append a new CVODE output row (including dt=0 duplicate event timestamps)."""
        self.t_cur += dt
        self.tc.y_store["time"].append(self.t_cur)
        self.tc.y_store["tz_y"].append(tz)
        self.tc.y_store["co2_y"].append(co2)
        self.tc.y_store["pe_y"].append(pe)
        self.tc.y_store["pg_y"].append(pg)
        self.tc.y_store["v_y"].append(val)

    @rule()
    def query_energy_and_verify(self) -> None:
        got = self.cal.get_energy()
        t = self.tc.y_store["time"]
        ref_tot, ref_d = energy_kwh_per_m2_ref(
            t, {"pe_y": self.tc.y_store["pe_y"], "pg_y": self.tc.y_store["pg_y"]}, self.tc.area
        )
        assert math.isclose(got, ref_tot, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isclose(
            self.tc.ener_dict_by_source["ElectricPower_pe_y"],
            ref_d["pe_y"],
            rel_tol=EXACT_RTOL,
            abs_tol=EXACT_ATOL,
        )
        assert math.isclose(
            self.tc.ener_dict_by_source["GasPower_pg_y"],
            ref_d["pg_y"],
            rel_tol=EXACT_RTOL,
            abs_tol=EXACT_ATOL,
        )

    @rule()
    def query_cost_and_emissions_and_verify(self) -> None:
        got_c = self.cal.get_cost("Constant")
        got_e = self.cal.get_emissions()
        t = self.tc.y_store["time"]
        n = len(t)
        ref_c, ref_cd = weighted_energy_ref(
            t,
            {"pe_y": self.tc.y_store["pe_y"], "pg_y": self.tc.y_store["pg_y"]},
            {"pe_y": [0.25] * n, "pg_y": [0.08] * n},
            self.tc.area,
        )
        ref_e, ref_ed = weighted_energy_ref(
            t,
            {"pe_y": self.tc.y_store["pe_y"], "pg_y": self.tc.y_store["pg_y"]},
            {"pe_y": [0.45] * n, "pg_y": [0.20] * n},
            self.tc.area,
        )
        assert math.isclose(got_c, ref_c, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isclose(got_e, ref_e, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isclose(
            self.tc.cost_dict_by_source["ElectricPower_pe_y"],
            ref_cd["pe_y"],
            rel_tol=EXACT_RTOL,
            abs_tol=EXACT_ATOL,
        )
        assert math.isclose(
            self.tc.emis_dict_by_source["GasPower_pg_y"],
            ref_ed["pg_y"],
            rel_tol=EXACT_RTOL,
            abs_tol=EXACT_ATOL,
        )

    @rule()
    def query_discomfort_and_actuator_travel(self) -> None:
        got_td = self.cal.get_thermal_discomfort()
        got_id = self.cal.get_iaq_discomfort()
        got_at = self.cal.get_actuator_travel()
        t = self.tc.y_store["time"]
        n = len(t)
        ref_td, _ = thermal_discomfort_ref(
            t, {"1": self.tc.y_store["tz_y"]}, {"1": [294.15] * n}, {"1": [297.15] * n}
        )
        ref_id, _ = iaq_discomfort_ref(t, {"1": self.tc.y_store["co2_y"]}, {"1": [1000.0] * n})
        ref_at = actuator_total_variation_ref(t, self.tc.y_store["v_y"])
        assert math.isclose(got_td, ref_td, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isclose(got_id, ref_id, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isfinite(got_at)
        assert math.isclose(got_at, ref_at, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL)
        assert math.isclose(
            self.tc.atvl_dict_by_source["1_v_y"], ref_at, rel_tol=EXACT_RTOL, abs_tol=EXACT_ATOL
        )

    @rule()
    def query_peak_electricity(self) -> None:
        got_p = self.cal.get_peak_electricity()
        ref_p, _ = time_weighted_bin_mean_peak_kw_per_m2_ref(
            self.tc.y_store["time"], {"pe_y": self.tc.y_store["pe_y"]}, self.tc.area, 900.0
        )
        assert math.isclose(got_p, ref_p, rel_tol=1e-6, abs_tol=1e-9)

    @rule()
    def reset_calculator(self) -> None:
        self.tc = _FsmCase(area=100.0)
        self.cal = KPI_Calculator(self.tc)
        self.t_cur = 0.0

    @invariant()
    def time_store_always_monotonic(self) -> None:
        ts = self.tc.y_store["time"]
        assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))


TestKpiIncrementalFSM = KpiIncrementalStateMachine.TestCase
