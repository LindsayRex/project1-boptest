"""Hypothesis property-based tests for forecast/forecaster.py and forecast/error_emulator.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, strategies as st

from forecast.error_emulator import mean_filter, predict_solar_error_AR1, predict_temperature_error_AR1
from forecast.forecaster import Forecaster
from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import declare_regimes, mark_regime

REPO_ROOT = Path(__file__).resolve().parents[2]
UNCERTAINTY_JSON = REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"

pytestmark = [
    pytest.mark.property,
    pytest.mark.forecast,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Forecaster & AR(1) Error Emulator"),
]


class _FakeForecastDataManager:
    def __init__(self, tc) -> None:
        self._tc = tc

    def get_data(self, variables=None, horizon=86400, interval=3600, index=None, category=None):
        if index is None:
            start = self._tc.start_time
            idx = np.arange(start, start + horizon + 0.1, interval).astype(int)
        else:
            idx = np.asarray(index, dtype=int)
        out = {"time": idx.tolist()}
        for v in variables or []:
            if v == "TDryBul":
                out[v] = (285.0 + 5.0 * np.sin(2.0 * np.pi * idx / 86400.0)).tolist()
            elif v == "HGloHor":
                out[v] = np.maximum(0.0, 600.0 * np.sin(2.0 * np.pi * idx / 86400.0)).tolist()
            else:
                out[v] = np.zeros_like(idx, dtype=float).tolist()
        return out


class _FakeForecastCase:
    def __init__(self, start_time: float = 0.0) -> None:
        self.start_time = float(start_time)
        self.data_manager = _FakeForecastDataManager(self)


@pytest.mark.regression
@story("Uncertain forecasts are reproducible without mutating global np.random RNG (kills PY-06)")
@severity(Severity.CRITICAL)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    level=st.sampled_from(["low", "medium", "high"]),
    horizon_h=st.integers(min_value=6, max_value=48),
)
def test_forecaster_does_not_pollute_global_numpy_rng_and_is_reproducible(
    seed: int, level: str, horizon_h: int
) -> None:
    """Seeded uncertain forecast MUST be deterministic without mutating global np.random state (PY-06)."""
    declare_regimes("low", "medium", "high")
    mark_regime(level)
    np.random.seed(99991)
    expected_next = np.random.random()
    np.random.seed(99991)

    fc1 = Forecaster(_FakeForecastCase(start_time=7200.0), str(UNCERTAINTY_JSON))
    fc2 = Forecaster(_FakeForecastCase(start_time=7200.0), str(UNCERTAINTY_JSON))
    res1 = fc1.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=horizon_h * 3600,
        interval=1800,
        wea_tem_dry_bul=level,
        wea_sol_glo_hor=level,
        seed=seed,
    )
    after_next = np.random.random()
    assert after_next == expected_next, "Forecaster mutated global np.random state!"

    res2 = fc2.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=horizon_h * 3600,
        interval=1800,
        wea_tem_dry_bul=level,
        wea_sol_glo_hor=level,
        seed=seed,
    )
    assert res1["TDryBul"] == res2["TDryBul"]
    assert res1["HGloHor"] == res2["HGloHor"]
    assert all(math.isfinite(v) for v in res1["TDryBul"])
    assert all(math.isfinite(v) and v >= 0.0 for v in res1["HGloHor"])


@pytest.mark.regression
@story("First uncertain forecast call sets update_error=True without elif clobber (kills PY-05)")
@severity(Severity.CRITICAL)
def test_forecaster_first_call_sets_update_error_cleanly_even_with_preexisting_state() -> None:
    """First call in a fresh Forecaster must set update_error=True rather than clobbering it (PY-05)."""
    tc = _FakeForecastCase(start_time=0.0)
    fc = Forecaster(tc, str(UNCERTAINTY_JSON))
    # Simulate an existing cached error from prior usage before start_store was set
    fc.error_forecast_temp = np.full(26, 999.0)
    res = fc.get_forecast(
        ["TDryBul"],
        horizon=24 * 3600,
        interval=3600,
        wea_tem_dry_bul="medium",
        seed=42,
    )
    # If PY-05 clobbered update_error=False on first call, stale 999.0 error would leak into output!
    assert all(abs(v - 285.0) < 100.0 for v in res["TDryBul"]), (
        f"Stale cached error leaked on first call due to if/else PY-05 bug: {res['TDryBul'][:3]}"
    )


@given(
    vals=st.lists(
        st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=40,
    ),
    window=st.sampled_from([1, 3, 5]),
)
def test_mean_filter_preserves_length_zeros_and_bounds(vals: list[float], window: int) -> None:
    """mean_filter must preserve length, exact zeros, and [min, max] convex hull."""
    arr = np.asarray(vals, dtype=np.float64)
    out = mean_filter(arr, window_size=window)
    assert len(out) == len(arr)
    for i, v in enumerate(arr):
        if v == 0.0:
            assert out[i] == 0.0
    assert float(np.min(out)) >= float(np.min(arr)) - 1e-12
    assert float(np.max(out)) <= float(np.max(arr)) + 1e-12


def test_mean_filter_rejects_even_window() -> None:
    with pytest.raises(ValueError, match="odd"):
        mean_filter(np.array([1.0, 2.0, 3.0]), window_size=4)


def test_ar1_error_generators_shape_and_finiteness() -> None:
    params = json.loads(UNCERTAINTY_JSON.read_text(encoding="utf-8"))
    t_p = params["temperature"]["medium"]
    s_p = params["solar"]["medium"]
    e_t = predict_temperature_error_AR1(
        25, t_p["F0"], t_p["K0"], t_p["F"], t_p["K"], t_p["mu"], rng=np.random.default_rng(7)
    )
    e_s = predict_solar_error_AR1(
        25, s_p["ag0"], s_p["bg0"], s_p["phi"], s_p["ag"], s_p["bg"], rng=np.random.default_rng(7)
    )
    assert e_t.shape == (25,) and np.all(np.isfinite(e_t))
    assert e_s.shape == (25,) and np.all(np.isfinite(e_s))
    # Kills error[0] -> error[1] index-shift mutants (initial draw must populate index 0)
    assert e_t[0] != 0.0
    assert e_s[0] != 0.0
