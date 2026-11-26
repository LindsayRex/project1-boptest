"""Dynamic PyFMI directional actuation & monotonicity laws across compiled BOPTEST FMUs.

Includes the exact minimal reproducer for bestest_air Thermostat_T.mo:109 (split-brain
cooling override firing the fan/heating coil instead of cooling during pre-cooling).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_FMUS = sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))

pytestmark = [
    pytest.mark.fmu_behavioral,
    pytest.mark.pyfmi,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("Actuator Sign & Directional Monotonicity"),
]


def _open_isolated_testcase(fmu_path: Path):
    """Instantiate TestCase in a clean temp directory (parallel xdist / RunPod safe)."""
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    tmp = Path(tempfile.mkdtemp(prefix=f"boptest_beh_{fmu_path.parents[1].name}_"))
    shutil.copy2(REPO_ROOT / "version.txt", tmp / "version.txt")
    local_fmu = tmp / "wrapped.fmu"
    shutil.copy2(fmu_path, local_fmu)
    prev_cwd = os.getcwd()
    os.chdir(tmp)
    try:
        tc = TestCase(
            fmupath=str(local_fmu),
            forecast_uncertainty_params_path=str(
                REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"
            ),
        )
        return tc, tmp, prev_cwd
    except Exception:
        os.chdir(prev_cwd)
        shutil.rmtree(tmp, ignore_errors=True)
        raise


@pytest.mark.regression
@story("bestest_air pre-cooling override engages cooling coil rather than heating (BOP-FMU-01)")
@severity(Severity.BLOCKER)
def test_bestest_air_precooling_before_occupancy_engages_cooling_not_heating() -> None:
    """Lowering con_oveTSetCoo_u before 08:00 on a warm morning MUST engage cooling, not heating.

    Directly reproduces the Thermostat_T.mo:109 bug: on unpatched BOPTEST master, setting
    con_oveTSetCoo_u=293.15 K (20 C) at 06:00 on peak_cool_day (when internal TSetCoo=30 C)
    spins up the supply fan (fcu_reaPFan_y > 0) while hysCoo stays FALSE (heating mode),
    yielding fcu_reaPCoo_y == 0 or even gas heating fcu_reaPHea_y > 0 when TZon < 21 C!
    """
    fmu = REPO_ROOT / "testcases" / "bestest_air" / "models" / "wrapped.fmu"
    tc, tmp, prev_cwd = _open_isolated_testcase(fmu)
    try:
        # Peak cooling day 289 (approx Oct 16 in Denver dry-cold summer/fall -> warm afternoon);
        # Initialize directly at day 200 (mid-July) 05:00 with 1-day warmup so morning TZon ~ 24-27 C
        # while unoccupied internal cooling schedule TSetCoo.y[1] == 30 C (303.15 K).
        start_s = 200 * 86400 + 5 * 3600
        status, msg, init_y = tc.initialize(start_time=start_s, warmup_period=86400)
        assert status == 200, msg
        tc.set_step(900)

        tz0 = float(init_y["zon_reaTRooAir_y"])
        # Request strong pre-cooling 4 K below current zone temperature (heating setpoint dropped to 12 C)
        target_cool = max(283.15, tz0 - 4.0)
        u = {
            "con_oveTSetCoo_activate": 1,
            "con_oveTSetCoo_u": target_cool,
            "con_oveTSetHea_activate": 1,
            "con_oveTSetHea_u": 285.15,
        }
        p_coo_samples = []
        p_hea_samples = []
        tz_samples = []
        for _ in range(4):  # 1 hour of unoccupied pre-cooling (05:00 -> 06:00)
            st, msg, y = tc.advance(u)
            assert st == 200, msg
            p_coo_samples.append(float(y["fcu_reaPCoo_y"]))
            p_hea_samples.append(float(y["fcu_reaPHea_y"]))
            tz_samples.append(float(y["zon_reaTRooAir_y"]))

        # Physical law 1: Gas furnace MUST NOT fire while requesting cooling with TSetHea = 12 C!
        assert max(p_hea_samples) < 1.0, (
            f"Gas heating fired ({max(p_hea_samples):.1f} W) during unoccupied pre-cooling! "
            f"(Thermostat_T.mo:109 split-brain bug)"
        )
        # Physical law 2: Cooling electric power MUST engage strongly and zone temp MUST drop below 21 C
        # (if swi is locked to heaTem=21 C, supply air cannot drop below 21 C!)
        assert max(p_coo_samples) > 50.0, (
            f"Cooling coil failed to engage ({max(p_coo_samples):.1f} W) during unoccupied pre-cooling"
        )
        assert min(tz_samples) < min(tz0 - 0.5, 293.8), (
            f"Zone temp failed to pre-cool below 20.65 C (tz0={tz0-273.15:.2f} C, "
            f"min_tz={min(tz_samples)-273.15:.2f} C); coil locked to heaTem=21 C!"
        )
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.regression
@story("bestest_air cooling override below 21 C never triggers gas heating (BOP-FMU-01)")
@severity(Severity.BLOCKER)
def test_bestest_air_precooling_below_21c_never_triggers_gas_boiler() -> None:
    """Requesting cooling to 18 C when TZon ~ 20 C at 06:00 MUST cool and NEVER fire gas heating."""
    fmu = REPO_ROOT / "testcases" / "bestest_air" / "models" / "wrapped.fmu"
    tc, tmp, prev_cwd = _open_isolated_testcase(fmu)
    try:
        # Mild morning where TZon ~ 19-21 C before 08:00 (unoccupied TSetCoo = 30 C)
        start_s = 130 * 86400 + 5 * 3600
        status, msg, init_y = tc.initialize(start_time=start_s, warmup_period=86400)
        assert status == 200, msg
        tc.set_step(900)
        tz0 = float(init_y["zon_reaTRooAir_y"])
        u = {
            "con_oveTSetCoo_activate": 1,
            "con_oveTSetCoo_u": max(283.15, tz0 - 3.0),
            "con_oveTSetHea_activate": 1,
            "con_oveTSetHea_u": 280.15,
        }
        st, msg, y = tc.advance(u)
        assert st == 200, msg
        assert float(y["fcu_reaPHea_y"]) < 1.0, (
            f"Cooling override fired GAS HEATING ({y['fcu_reaPHea_y']:.1f} W) at tz0={tz0-273.15:.2f} C!"
        )
        assert float(y["fcu_reaPCoo_y"]) > 10.0, (
            f"Cooling override failed to produce cooling ({y['fcu_reaPCoo_y']:.1f} W)!"
        )
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.slow
@story("Raising heating setpoint warms >= lowering heating setpoint across all 15 FMUs")
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_all_fmus_supervisory_heating_cooling_directionality(fmu_path: Path) -> None:
    """On every testcase exposing zone temperature setpoints, raising TSetHea warms >= lowering it."""
    tc, tmp, prev_cwd = _open_isolated_testcase(fmu_path)
    try:
        hea_u = [k for k in tc.input_names if k.endswith("_u") and "TSet" in k and "Hea" in k]
        tz_y = [k for k in tc.output_names if "TRoo" in k or "TZon" in k]
        if not hea_u or not tz_y:
            pytest.skip(f"{fmu_path.parents[1].name} has no zone heating setpoint override")

        tc.initialize(start_time=30 * 86400 + 6 * 3600, warmup_period=86400)
        tc.set_step(900)
        # Run 4 steps low heating setpoint
        u_low = {}
        for k in hea_u:
            u_low[k] = 285.15
            u_low[k[:-2] + "_activate"] = 1
        for _ in range(4):
            st, msg, y_lo = tc.advance(u_low)
            assert st == 200, msg
        tz_lo = sum(float(y_lo[k]) for k in tz_y) / len(tz_y)

        # Re-initialize identically and run 4 steps high heating setpoint
        tc.initialize(start_time=30 * 86400 + 6 * 3600, warmup_period=86400)
        tc.set_step(900)
        u_hi = {}
        for k in hea_u:
            hi = min(299.15, float(tc.inputs_metadata[k]["Maximum"]))
            u_hi[k] = hi
            u_hi[k[:-2] + "_activate"] = 1
        for _ in range(4):
            st, msg, y_hi = tc.advance(u_hi)
            assert st == 200, msg
        tz_hi = sum(float(y_hi[k]) for k in tz_y) / len(tz_y)

        assert tz_hi >= tz_lo - 1e-3, (
            f"{fmu_path.parents[1].name}: higher heating setpoint yielded colder room "
            f"({tz_hi - 273.15:.2f} C < {tz_lo - 273.15:.2f} C)"
        )
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(tmp, ignore_errors=True)
