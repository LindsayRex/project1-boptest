"""Dynamic PyFMI physical bounds, power non-negativity, and NaN rejection across all 12 compiled FMUs."""

from __future__ import annotations

import gc
import math
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.fmu_behavioral._isolation import run_fmu_test_in_subprocess
from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_FMUS = sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))

pytestmark = [
    pytest.mark.fmu_behavioral,
    pytest.mark.pyfmi,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("Energy Non-Negativity & Input Bounds Safety"),
]


def _open_isolated_testcase(fmu_path: Path):
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    tmp = Path(tempfile.mkdtemp(prefix=f"boptest_bnd_{fmu_path.parents[1].name}_"))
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


@pytest.mark.slow
@story(
    "All KPI power outputs stay non-negative & finite under midpoint active overrides across all 12 compiled FMUs"
)
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_fmu_power_nonnegative_and_kpis_finite_under_midpoint_override(fmu_path: Path) -> None:
    """Every KPI power signal must remain >= -1e-3 W and finite under midpoint active control."""
    if run_fmu_test_in_subprocess(
        "tests.fmu_behavioral.test_energy_and_bounds",
        "test_fmu_power_nonnegative_and_kpis_finite_under_midpoint_override",
        fmu_path,
    ):
        return
    tc, tmp, prev_cwd = _open_isolated_testcase(fmu_path)
    try:
        st_init, msg_init, _ = tc.initialize(start_time=20 * 86400, warmup_period=3600)
        assert st_init == 200, f"{fmu_path.parents[1].name} initialize failed: {msg_init}"
        tc.set_step(900)

        # Build safe midpoint command for all _u inputs
        u_mid = {}
        for k in tc.input_names:
            if k.endswith("_u"):
                mn = float(tc.inputs_metadata[k]["Minimum"])
                mx = float(tc.inputs_metadata[k]["Maximum"])
                u_mid[k] = 0.5 * (mn + mx)
                u_mid[k[:-2] + "_activate"] = 1

        power_signals = []
        for cat, sigs in tc.kpi_json.items():
            if "Power" in cat:
                power_signals.extend(sigs)

        for _ in range(4):
            st, msg, y = tc.advance(u_mid)
            assert st == 200, msg
            for p_sig in power_signals:
                val = float(y[p_sig])
                assert math.isfinite(val) and val >= -1e-3, (
                    f"{fmu_path.parents[1].name}: negative/non-finite power {p_sig}={val} W"
                )

        st, msg, kpis = tc.get_kpis()
        assert st == 200, msg
        for k in ("tdis_tot", "idis_tot", "ener_tot", "cost_tot", "emis_tot"):
            if kpis[k] is not None:
                assert math.isfinite(float(kpis[k])) and float(kpis[k]) >= -1e-9
    finally:
        os.chdir(prev_cwd)
        del tc
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
