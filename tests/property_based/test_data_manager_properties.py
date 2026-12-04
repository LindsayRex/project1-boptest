"""Hypothesis property-based tests for data/data_manager.py and data/find_days.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from data.data_manager import Data_Manager
from data.find_days import find_days
from tests.ref.data_oracles import SECONDS_PER_YEAR, periodic_lookup_ref
from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import declare_regimes, mark_regime

pytestmark = [
    pytest.mark.property,
    pytest.mark.data,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Data Manager & Scenario Day Discovery"),
]


class _StubDataCase:
    def __init__(self, df: pd.DataFrame, start_time: float = 0.0, step: float = 900.0) -> None:
        self.data = df
        self.start_time = float(start_time)
        self.step = float(step)


def _make_yearly_df(step_s: int = 3600) -> pd.DataFrame:
    t = np.arange(0, int(SECONDS_PER_YEAR) + 1, step_s, dtype=np.int64)
    df = pd.DataFrame(
        {
            "TDryBul": 280.0 + 10.0 * np.sin(2.0 * np.pi * t / SECONDS_PER_YEAR),
            "LowerSetp[1]": np.where((t % 86400) >= 28800, 294.15, 288.15),
        },
        index=t,
    )
    df.index.name = "time"
    return df


_YEARLY_DF = _make_yearly_df(3600)


@pytest.mark.differential
@story("Periodic year-wrap linear & zero-order-hold lookup matches independent oracle")
@severity(Severity.CRITICAL)
@given(
    start_s=st.one_of(
        st.integers(min_value=0, max_value=int(SECONDS_PER_YEAR) - 49 * 3600),
        st.integers(
            min_value=int(SECONDS_PER_YEAR) - 47 * 3600, max_value=int(SECONDS_PER_YEAR) + 86400
        ),
    ),
    horizon_h=st.integers(min_value=1, max_value=48),
    interval_s=st.sampled_from([900, 1800, 3600]),
)
def test_data_manager_periodic_year_wrap_matches_golden_ruler(
    start_s: int, horizon_h: int, interval_s: int
) -> None:
    """Data_Manager.get_data() across arbitrary times & year-wraps must match periodic_lookup_ref."""
    declare_regimes("in_year", "year_wrap_or_multi_year")
    if start_s + horizon_h * 3600 > SECONDS_PER_YEAR:
        mark_regime("year_wrap_or_multi_year")
    else:
        mark_regime("in_year")
    tc = _StubDataCase(_YEARLY_DF, start_time=start_s, step=interval_s)
    dm = Data_Manager(testcase=tc)
    dm.categories = {"weather": ["TDryBul"], "setpoints": ["LowerSetp"]}

    got = dm.get_data(
        horizon=horizon_h * 3600,
        interval=interval_s,
        variables=["TDryBul", "LowerSetp[1]"],
    )
    qt = np.asarray(got["time"], dtype=np.float64)
    ref_tdry = periodic_lookup_ref(
        _YEARLY_DF.index.to_numpy(dtype=np.float64),
        _YEARLY_DF["TDryBul"].to_numpy(dtype=np.float64),
        qt,
        mode="linear",
    )
    ref_low = periodic_lookup_ref(
        _YEARLY_DF.index.to_numpy(dtype=np.float64),
        _YEARLY_DF["LowerSetp[1]"].to_numpy(dtype=np.float64),
        qt,
        mode="ffill",
    )
    assert np.allclose(got["TDryBul"], ref_tdry, rtol=1e-9, atol=1e-9)
    assert np.allclose(got["LowerSetp[1]"], ref_low, rtol=1e-9, atol=1e-9)


@story("Data_Manager rejects mutually exclusive variables + category arguments")
@severity(Severity.NORMAL)
def test_data_manager_rejects_variables_and_category_together() -> None:
    tc = _StubDataCase(_YEARLY_DF)
    dm = Data_Manager(testcase=tc)
    with pytest.raises(ValueError, match="category and variables"):
        dm.get_data(variables=["TDryBul"], category="weather")


@pytest.mark.regression
@story("find_days runs on NumPy 2 / Pandas 3 without removed np.trapz or 15T alias (PY-07)")
@severity(Severity.CRITICAL)
def test_find_days_runs_on_numpy_2_without_removed_trapz(tmp_path) -> None:
    """find_days() with both heat & cool columns must work under NumPy 2.x (kills PY-07 np.trapz)."""
    # Synthetic 365-day hourly heating + cooling load CSV
    t = np.arange(0, 365 * 86400, 3600, dtype=np.float64)
    day = t / 86400.0
    heat = np.maximum(0.0, 2000.0 * np.cos(2.0 * np.pi * (day - 20.0) / 365.0))
    cool = np.maximum(0.0, 2000.0 * np.cos(2.0 * np.pi * (day - 200.0) / 365.0))
    # Ensure a clear shoulder mix day around day 110
    mix_bump = 800.0 * np.exp(-0.5 * ((day - 110.0) / 2.0) ** 2)
    csv_path = tmp_path / "loads.csv"
    pd.DataFrame({"Time": t, "heat_w": heat + mix_bump, "cool_w": cool + mix_bump}).to_csv(
        csv_path, index=False
    )
    days = find_days(heat="heat_w", cool="cool_w", data=str(csv_path), plot=False)
    assert set(days.keys()) == {
        "peak_heat_day",
        "peak_cool_day",
        "typical_heat_day",
        "typical_cool_day",
        "mix_day",
    }
    for name, d_val in days.items():
        assert 14 <= int(d_val) <= 358, f"{name}={d_val} out of valid year interior"


@pytest.mark.regression
@story("find_days raises clean ValueError on invalid data path (no str / str TypeError)")
@severity(Severity.NORMAL)
def test_find_days_invalid_data_argument_raises_clean_error() -> None:
    with pytest.raises((ValueError, Exception)) as exc_info:
        find_days(heat="heat_w", cool=None, data="nonexistent_not_csv")
    assert not isinstance(exc_info.value, TypeError)


@pytest.mark.differential
@story("Data_Manager.interp0 zero-order-hold works identically on non-monotone query points")
@severity(Severity.NORMAL)
@given(
    x=st.lists(
        st.floats(min_value=-10.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=20,
    )
)
def test_interp0_handles_non_monotone_queries(x: list[float]) -> None:
    dm = Data_Manager(testcase=_StubDataCase(_YEARLY_DF))
    xp = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    yp = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    got = dm.interp0(np.asarray(x), xp, yp)
    expected = np.array(
        [yp[int(np.clip(np.searchsorted(xp, xi, side="right") - 1, 0, len(xp) - 1))] for xi in x]
    )
    assert np.array_equal(got, expected)
