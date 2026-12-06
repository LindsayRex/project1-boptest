"""Dynamic PyFMI communication step-size invariance test (300 s vs 900 s vs 3600 s)."""

from __future__ import annotations

import gc
import math
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.fmu_behavioral,
    pytest.mark.pyfmi,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("Control-Step Size Invariance"),
]


@story("Baseline (activate=0) energy & discomfort match across 300s / 900s / 3600s control steps")
@severity(Severity.CRITICAL)
def test_bestest_air_baseline_kpis_invariant_to_step_size() -> None:
    """Baseline (activate=0) energy and discomfort over 12 h must match across 300/900/3600 s."""
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    fmu = REPO_ROOT / "testcases" / "bestest_air" / "models" / "wrapped.fmu"
    results = {}
    for step_s in (300, 900, 3600):
        tmp = Path(tempfile.mkdtemp(prefix=f"boptest_step_{step_s}_"))
        shutil.copy2(REPO_ROOT / "version.txt", tmp / "version.txt")
        local_fmu = tmp / "wrapped.fmu"
        shutil.copy2(fmu, local_fmu)
        prev_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            tc = TestCase(
                fmupath=str(local_fmu),
                forecast_uncertainty_params_path=str(
                    REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"
                ),
            )
            tc.initialize(start_time=341 * 86400, warmup_period=3600)
            tc.set_step(step_s)
            for _ in range(12 * 3600 // step_s):
                st, msg, _ = tc.advance({})
                assert st == 200, msg
            st, msg, kpi = tc.get_kpis()
            assert st == 200, msg
            results[step_s] = kpi
        finally:
            os.chdir(prev_cwd)
            tc = None
            gc.collect()
            shutil.rmtree(tmp, ignore_errors=True)

    ref = results[900]
    for step_s in (300, 3600):
        for k in ("ener_tot", "emis_tot", "tdis_tot"):
            assert math.isclose(
                float(results[step_s][k]), float(ref[k]), rel_tol=2e-2, abs_tol=1e-3
            ), f"Step-size drift on {k}: step={step_s}s got {results[step_s][k]} vs 900s {ref[k]}"
