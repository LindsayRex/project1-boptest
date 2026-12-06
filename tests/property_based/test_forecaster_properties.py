"""Property-based & differential proofs for forecast/forecaster.py and forecast/error_emulator.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from forecast.error_emulator import (
    mean_filter,
    predict_solar_error_AR1,
    predict_temperature_error_AR1,
)
from forecast.forecaster import Forecaster
from tests.ref.forecast_oracles import ar1_solar_ref, ar1_temperature_ref, mean_filter_ref
from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import declare_regimes, mark_regime

REPO_ROOT = Path(__file__).resolve().parents[2]
UNCERTAINTY_JSON = REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"

pytestmark = [
    pytest.mark.property,
    pytest.mark.forecast,
    epic("2. Pure-Python Mathematical Oracles & Properties"),
    feature("Forecasting & AR(1) Uncertainty Emulation"),
]


class _FakeDataManager:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def get_data(
        self,
        horizon: float = 24 * 3600,
        interval: float | None = None,
        index: np.ndarray | None = None,
        variables: list[str] | None = None,
        category: str | None = None,
    ) -> dict[str, list[float]]:
        if index is None:
            step = int(interval or 3600)
            index = np.arange(0, int(horizon) + 1, step, dtype=int)
        idx = np.asarray(index, dtype=float)
        out: dict[str, list[float]] = {"time": idx.tolist()}
        cols = variables if variables is not None else list(self._df.columns)
        for col in cols:
            vals = np.interp(
                idx % 86400.0,
                self._df.index.to_numpy(dtype=float),
                self._df[col].to_numpy(dtype=float),
            )
            out[col] = vals.tolist()
        return out


class _FakeForecastCase:
    def __init__(self, start_time: float = 0.0, step: float = 3600.0) -> None:
        self.start_time = start_time
        self.step = step
        t = np.arange(0, 86401, 3600, dtype=float)
        # Clear diurnal solar profile: exact 0 W/m2 at night, up to 600 W/m2 at noon
        solar = np.maximum(0.0, 600.0 * np.sin(np.pi * (t - 6 * 3600.0) / (12 * 3600.0)))
        solar[(t <= 6 * 3600.0) | (t >= 18 * 3600.0)] = 0.0
        temp = 285.0 + 4.0 * np.sin(2.0 * np.pi * t / 86400.0)
        df = pd.DataFrame({"TDryBul": temp, "HGloHor": solar}, index=t)
        self.data_manager: Any = _FakeDataManager(df)


@pytest.mark.regression
@story(
    "Seeded forecasts are deterministic, perturb ground truth, and never pollute global RNG (kills PY-06)"
)
@severity(Severity.CRITICAL)
@given(
    seed=st.integers(min_value=0, max_value=100_000),
    level=st.sampled_from(["low", "medium", "high"]),
    horizon_h=st.integers(min_value=6, max_value=48),
)
def test_forecaster_does_not_pollute_global_numpy_rng_and_is_reproducible(
    seed: int, level: str, horizon_h: int
) -> None:
    """Seeded uncertain forecast MUST be deterministic, actually perturb truth, and isolate RNG (PY-06)."""
    declare_regimes("low", "medium", "high")
    mark_regime(level)
    np.random.seed(99991)
    expected_next = np.random.random()
    np.random.seed(99991)

    fc_det = Forecaster(_FakeForecastCase(start_time=7200.0), str(UNCERTAINTY_JSON))
    det = fc_det.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=horizon_h * 3600,
        interval=1800,
        wea_tem_dry_bul=None,
        wea_sol_glo_hor=None,
        seed=seed,
    )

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
    # Uncertain forecasts MUST genuinely differ from deterministic ground truth
    assert any(
        not math.isclose(a, b, abs_tol=1e-12)
        for a, b in zip(res1["TDryBul"], det["TDryBul"], strict=True)
    ), "Temperature uncertainty had zero effect!"
    # Daytime solar (> 0) must be perturbed while nighttime zeros stay exactly 0.0
    daytime_pairs = [
        (a, b) for a, b in zip(res1["HGloHor"], det["HGloHor"], strict=True) if b > 1.0
    ]
    if daytime_pairs:
        assert any(not math.isclose(a, b, abs_tol=1e-12) for a, b in daytime_pairs)
    for a, b in zip(res1["HGloHor"], det["HGloHor"], strict=True):
        if b == 0.0:
            assert a == 0.0


@pytest.mark.regression
@story(
    "First uncertain forecast call sets update_error=True and caches identically on repeat window (kills PY-05)"
)
@severity(Severity.CRITICAL)
def test_forecaster_first_call_sets_update_error_cleanly_even_with_preexisting_state() -> None:
    """First call sets update_error=True; repeat same window reuses cache; shifted window refreshes (PY-05)."""
    tc = _FakeForecastCase(start_time=0.0)
    fc = Forecaster(tc, str(UNCERTAINTY_JSON))
    fc.error_forecast_temp = np.full(26, 999.0)
    res1 = fc.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=24 * 3600,
        interval=3600,
        wea_tem_dry_bul="medium",
        wea_sol_glo_hor="medium",
        seed=42,
    )
    assert all(abs(v - 285.0) < 100.0 for v in res1["TDryBul"]), (
        f"Stale cached error leaked on first call due to PY-05: {res1['TDryBul'][:3]}"
    )
    # Repeat identical window (even with a different seed) must hit cached error cleanly
    res_cached = fc.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=24 * 3600,
        interval=3600,
        wea_tem_dry_bul="medium",
        wea_sol_glo_hor="medium",
        seed=999,
    )
    assert res_cached["TDryBul"] == res1["TDryBul"]
    assert res_cached["HGloHor"] == res1["HGloHor"]

    # Advance start_time -> cache invalidated -> error regenerated
    tc.start_time = 7200.0
    res_shifted = fc.get_forecast(
        ["TDryBul", "HGloHor"],
        horizon=24 * 3600,
        interval=3600,
        wea_tem_dry_bul="medium",
        wea_sol_glo_hor="medium",
        seed=7,
    )
    assert res_shifted["TDryBul"] != res1["TDryBul"]


@pytest.mark.differential
@story("mean_filter matches independent Golden Ruler element-for-element across odd windows")
@severity(Severity.NORMAL)
@given(
    vals=st.lists(
        st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=40,
    ),
    window=st.sampled_from([1, 3, 5, 7]),
)
def test_mean_filter_preserves_length_zeros_and_bounds(vals: list[float], window: int) -> None:
    """mean_filter MUST match independent Golden Ruler element-for-element, preserving exact zeros."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.asarray(mean_filter(arr, window_size=window), dtype=np.float64)
    ref = mean_filter_ref(arr, window_size=window)
    assert out.shape == ref.shape
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)
    for i, v in enumerate(arr):
        if v == 0.0:
            assert out[i] == 0.0
    assert float(np.min(out)) >= float(np.min(arr)) - 1e-12
    assert float(np.max(out)) <= float(np.max(arr)) + 1e-12


def test_mean_filter_rejects_even_window() -> None:
    with pytest.raises(ValueError, match="odd"):
        mean_filter(np.array([1.0, 2.0, 3.0]), window_size=4)


@pytest.mark.differential
@story("AR(1) temperature and solar error generators match independent Golden Ruler recurrences")
@severity(Severity.NORMAL)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    hp=st.integers(min_value=3, max_value=36),
    level=st.sampled_from(["low", "medium", "high"]),
)
def test_ar1_error_generators_match_golden_ruler_recurrence(seed: int, hp: int, level: str) -> None:
    """AR(1) temperature & solar error generators MUST match independent step-by-step recurrence."""
    params = json.loads(UNCERTAINTY_JSON.read_text(encoding="utf-8"))
    t_p = params["temperature"][level]
    s_p = params["solar"][level]

    got_t = predict_temperature_error_AR1(
        hp, t_p["F0"], t_p["K0"], t_p["F"], t_p["K"], t_p["mu"], rng=np.random.default_rng(seed)
    )
    ref_t = ar1_temperature_ref(hp, t_p["F0"], t_p["K0"], t_p["F"], t_p["K"], t_p["mu"], seed=seed)
    assert got_t.shape == (hp,) and np.all(np.isfinite(got_t))
    assert np.allclose(got_t, ref_t, rtol=1e-12, atol=1e-12)
    assert got_t[0] != 0.0

    got_s = predict_solar_error_AR1(
        hp,
        s_p["ag0"],
        s_p["bg0"],
        s_p["phi"],
        s_p["ag"],
        s_p["bg"],
        rng=np.random.default_rng(seed),
    )
    ref_s = ar1_solar_ref(hp, s_p["ag0"], s_p["bg0"], s_p["phi"], s_p["ag"], s_p["bg"], seed=seed)
    assert got_s.shape == (hp,) and np.all(np.isfinite(got_s))
    assert np.allclose(got_s, ref_s, rtol=1e-12, atol=1e-12)
    assert got_s[0] != 0.0


@story(
    "Forecaster resolves default uncertainty params even when invoked from an isolated working directory"
)
@severity(Severity.CRITICAL)
def test_forecaster_loads_default_params_from_isolated_cwd(tmp_path, monkeypatch) -> None:
    """Running TestCase/Forecaster in a per-worker tmpdir MUST NOT require CWD symlinks."""
    monkeypatch.chdir(tmp_path)
    fc = Forecaster(testcase=object())
    assert "temperature" in fc.uncertainty_params
    assert "solar" in fc.uncertainty_params
    with pytest.raises(FileNotFoundError):
        fc.load_uncertainty_params("definitely_missing_params_file.json")
