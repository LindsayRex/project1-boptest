"""Acceptance tests for the bestest_air setpoint overrides on the compiled FMU.

The seam tests pin what the generic 12-FMU checks cannot see: the length of a control step, the
clipping of an out-of-range overwrite and the time base of the returned results.

The thermostat tests state what a thermostat must do while its setpoints are overwritten, over a
full day instead of the first 15 minutes: no gas heating without heating demand, a defined priority
when the cooling setpoint is below the heating setpoint, and no heating against cooling.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.allure_helpers import epic, feature

REPO_ROOT = Path(__file__).resolve().parents[2]
FMU = REPO_ROOT / "testcases" / "bestest_air" / "models" / "wrapped.fmu"

pytestmark = [
    pytest.mark.fmu_behavioral,
    pytest.mark.pyfmi,
    pytest.mark.regression,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("BESTEST Air 24-Hour Setpoint Override Acceptance (BOP-FMU-01 / F-02)"),
]

DAY = 86400.0
STEP = 900.0
T_ZONE, P_HEA, P_COO = "zon_reaTRooAir_y", "fcu_reaPHea_y", "fcu_reaPCoo_y"
ON_W = 1.0  # a coil is considered active above this thermal power [W]


@pytest.fixture
def bestest_air() -> Iterator[Any]:
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    tmp = Path(tempfile.mkdtemp(prefix="boptest_bair_acceptance_"))
    shutil.copy2(REPO_ROOT / "version.txt", tmp / "version.txt")
    shutil.copy2(FMU, tmp / "wrapped.fmu")
    previous = os.getcwd()
    os.chdir(tmp)
    try:
        yield TestCase(
            fmupath=str(tmp / "wrapped.fmu"),
            forecast_uncertainty_params_path=str(
                REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"
            ),
        )
    finally:
        os.chdir(previous)
        shutil.rmtree(tmp, ignore_errors=True)


def _start(tc, start_time: float) -> dict[str, float]:
    status, message, state = tc.initialize(start_time=start_time, warmup_period=DAY)
    assert status == 200, message
    assert tc.set_step(STEP)[0] == 200
    return state


def _run(tc, start_time: float, hours: float, u: dict[str, float]) -> dict[str, np.ndarray]:
    for _ in range(round(hours * 3600.0 / STEP)):
        status, message, _ = tc.advance(u)
        assert status == 200, message
    status, message, results = tc.get_results(
        [T_ZONE, P_HEA, P_COO], start_time, start_time + hours * 3600.0
    )
    assert status == 200, message
    return {name: np.asarray(values, dtype=float) for name, values in results.items()}


def _hourly_energy_wh(
    time_s: np.ndarray, power_w: np.ndarray, start_time: float, hours: int
) -> np.ndarray:
    energy = np.zeros(hours)
    step_energy = 0.5 * (power_w[1:] + power_w[:-1]) * np.diff(time_s) / 3600.0
    hour = np.minimum(
        ((0.5 * (time_s[1:] + time_s[:-1]) - start_time) // 3600.0).astype(int), hours - 1
    )
    np.add.at(energy, hour, step_energy)
    return energy


# ── TestCase <-> FMU seam ────────────────────────────────────────────────────────────────────


def test_advance_moves_the_model_clock_by_exactly_one_control_step(bestest_air) -> None:
    start = 200 * DAY
    _start(bestest_air, start)
    for n in (1, 2, 3):
        status, message, state = bestest_air.advance({})
        assert status == 200, message
        assert state["time"] == pytest.approx(start + n * STEP, abs=1e-6)
        assert bestest_air.start_time == pytest.approx(start + n * STEP, abs=1e-6)
    times = np.asarray(bestest_air.get_results([T_ZONE], start, start + 3 * STEP)[2]["time"])
    assert times[0] == pytest.approx(start, abs=1e-6)
    assert times[-1] == pytest.approx(start + 3 * STEP, abs=1e-6)
    assert np.all(np.diff(times) >= 0.0)


@pytest.mark.parametrize(("requested", "bound"), [(400.0, "Maximum"), (100.0, "Minimum")])
def test_out_of_range_setpoint_is_clipped_before_it_reaches_the_model(
    bestest_air, requested, bound
) -> None:
    start = 200 * DAY
    _start(bestest_air, start)
    limit = float(bestest_air.inputs_metadata["con_oveTSetCoo_u"][bound])
    status, message, _ = bestest_air.advance(
        {"con_oveTSetCoo_activate": 1, "con_oveTSetCoo_u": requested}
    )
    assert status == 200, message
    assert "con_oveTSetCoo_u" in message  # the caller is told that the value was changed
    received = bestest_air.get_results(["con_oveTSetCoo_u"], start, start + STEP)[2][
        "con_oveTSetCoo_u"
    ]
    assert received[-1] == pytest.approx(limit, abs=1e-9)


# ── thermostat behaviour while the setpoints are overwritten ─────────────────────────────────


def test_raised_cooling_setpoint_stops_cooling(bestest_air) -> None:
    start = 200 * DAY + 5 * 3600.0
    _start(bestest_air, start)
    setpoint = 308.15  # 35 degC
    res = _run(bestest_air, start, 24, {"con_oveTSetCoo_activate": 1, "con_oveTSetCoo_u": setpoint})
    below = res[T_ZONE] < setpoint - 0.5
    assert below.any()
    assert float(np.max(res[P_COO][below])) < ON_W


def test_lowered_cooling_setpoint_cools_without_gas_heating_for_a_full_day(bestest_air) -> None:
    """Heating setpoint 7 degC: there is never heating demand, so the gas furnace must stay off."""
    start = 130 * DAY + 5 * 3600.0
    zone_0 = float(_start(bestest_air, start)[T_ZONE])
    u = {
        "con_oveTSetCoo_activate": 1,
        "con_oveTSetCoo_u": max(283.15, zone_0 - 3.0),
        "con_oveTSetHea_activate": 1,
        "con_oveTSetHea_u": 280.15,
    }
    res = _run(bestest_air, start, 24, u)
    assert float(np.min(res[T_ZONE])) > 280.15 + 0.5  # confirms that heating was never demanded
    assert float(np.max(res[P_COO])) > 10.0
    worst = int(np.argmax(res[P_HEA]))
    assert float(res[P_HEA][worst]) < ON_W, (
        f"gas heating of {res[P_HEA][worst]:.1f} W {(res['time'][worst] - start) / 3600.0:.2f} h after "
        f"the override started, zone at {res[T_ZONE][worst] - 273.15:.2f} degC"
    )


def test_crossed_setpoints_fall_back_to_the_heating_setpoint(bestest_air) -> None:
    """A cooling setpoint 3 K below the heating setpoint must not replace the heating setpoint.

    Heating has priority: the zone is heated to the heating setpoint and the cooling setpoint is
    treated as if it were just above it.
    """
    start = (bestest_air.days_json["peak_heat_day"] - 7) * DAY
    _start(bestest_air, start)
    heating_setpoint, cooling_setpoint = 296.15, 293.15
    u = {
        "con_oveTSetHea_activate": 1,
        "con_oveTSetHea_u": heating_setpoint,
        "con_oveTSetCoo_activate": 1,
        "con_oveTSetCoo_u": cooling_setpoint,
    }
    res = _run(bestest_air, start, 24, u)
    settled = res["time"] >= start + 12 * 3600.0
    mean_zone = float(np.mean(res[T_ZONE][settled]))
    assert abs(mean_zone - heating_setpoint) < 0.5, (
        f"zone held at {mean_zone - 273.15:.2f} degC with the heating setpoint at "
        f"{heating_setpoint - 273.15:.2f} degC and the cooling setpoint at {cooling_setpoint - 273.15:.2f} degC"
    )


@pytest.mark.parametrize(
    ("heating_setpoint", "cooling_setpoint"),
    [(296.15, 293.15), (295.15, 295.15)],
    ids=["crossed", "equal"],
)
def test_overlapping_setpoints_do_not_heat_and_cool_against_each_other(
    bestest_air, heating_setpoint, cooling_setpoint
) -> None:
    start = (bestest_air.days_json["mix_day"] - 7) * DAY
    _start(bestest_air, start)
    u = {
        "con_oveTSetHea_activate": 1,
        "con_oveTSetHea_u": heating_setpoint,
        "con_oveTSetCoo_activate": 1,
        "con_oveTSetCoo_u": cooling_setpoint,
    }
    hours = 24
    res = _run(bestest_air, start, hours, u)
    heating = _hourly_energy_wh(res["time"], res[P_HEA], start, hours)
    cooling = _hourly_energy_wh(res["time"], res[P_COO], start, hours)
    assert float(np.max(np.minimum(res[P_HEA], res[P_COO]))) < ON_W  # never both coils at once
    # energy that heating and cooling spend against each other within the same hour
    assert float(np.minimum(heating, cooling).sum()) < 100.0
