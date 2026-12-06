"""Every override that a controller sends must arrive, unchanged, in the compiled model.

The generic FMU checks only look at KPI or zone-temperature outputs, which also stay plausible
when an override is silently dropped or altered on its way into the model. This test closes that
gap for every input of every compiled test case: it commands a value that is not the midpoint of
the declared range (so that a mirrored value is noticed as well) and reads the value and the
activation flag back from the simulation results.
"""

from __future__ import annotations

import gc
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
    pytest.mark.regression,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("Override Delivery & Release Integrity"),
]

START_TIME = 20 * 86400.0
STEP = 300.0
FRACTION_OF_RANGE = 0.4  # deliberately not 0.5: a value mirrored inside its range must differ


def _last(tc, name: str, start: float, final: float) -> float:
    status, message, results = tc.get_results([name], start, final)
    assert status == 200, message
    return float(results[name][-1])


@pytest.mark.slow
@story("Every override value and activation flag reaches the compiled FMU and releases cleanly")
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_every_override_value_and_activation_reaches_the_model(fmu_path: Path) -> None:
    if run_fmu_test_in_subprocess(
        "tests.fmu_behavioral.test_overrides_reach_the_model",
        "test_every_override_value_and_activation_reaches_the_model",
        fmu_path,
    ):
        return
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    case = fmu_path.parents[1].name
    tmp = Path(tempfile.mkdtemp(prefix=f"boptest_reach_{case}_"))
    shutil.copy2(REPO_ROOT / "version.txt", tmp / "version.txt")
    shutil.copy2(fmu_path, tmp / "wrapped.fmu")
    previous = os.getcwd()
    os.chdir(tmp)
    tc = None
    try:
        tc = TestCase(
            fmupath=str(tmp / "wrapped.fmu"),
            forecast_uncertainty_params_path=str(
                REPO_ROOT / "forecast" / "forecast_uncertainty_params.json"
            ),
        )
        status, message, _ = tc.initialize(start_time=START_TIME, warmup_period=0)
        assert status == 200, message
        assert tc.set_step(STEP)[0] == 200

        values = [name for name in tc.input_names if name.endswith("_u")]
        assert values, f"{case} declares no overridable input"
        command: dict[str, float] = {}
        for name in values:
            low = float(tc.inputs_metadata[name]["Minimum"])
            high = float(tc.inputs_metadata[name]["Maximum"])
            command[name] = low + FRACTION_OF_RANGE * (high - low)
            command[name[:-2] + "_activate"] = 1

        status, message, _ = tc.advance(command)
        assert status == 200, message
        end = START_TIME + STEP
        wrong = {}
        for name in values:
            flag = name[:-2] + "_activate"
            received = _last(tc, name, START_TIME, end)
            active = _last(tc, flag, START_TIME, end)
            if received != pytest.approx(command[name], rel=1e-9, abs=1e-9) or active != 1.0:
                wrong[name] = {"sent": command[name], "received": received, "activate": active}
        assert not wrong, (
            f"{case}: {len(wrong)} of {len(values)} overrides did not reach the model: {wrong}"
        )

        # releasing an override must be visible in the model as well
        release = {name[:-2] + "_activate": 0 for name in values}
        status, message, _ = tc.advance(release)
        assert status == 200, message
        still_active = [
            name for name in values if _last(tc, name[:-2] + "_activate", end, end + STEP) != 0.0
        ]
        assert not still_active, f"{case}: overrides still active after release: {still_active}"
    finally:
        os.chdir(previous)
        # free the FMU before the next test case is loaded (two dead instances of a
        # co-simulation FMU collected in one pass have been seen to crash the interpreter)
        del tc
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
