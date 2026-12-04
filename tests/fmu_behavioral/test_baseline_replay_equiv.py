"""Dynamic PyFMI cold re-initialization determinism law across all compiled BOPTEST FMUs.

Law:
    Cold re-initialization with ``activate=0`` (native baseline) over 8 steps must reproduce
    consistent finite KPIs within ``rel_tol=1e-6, abs_tol=1e-9`` across all 12 compiled FMUs.
    (Active override delivery with ``activate=1`` is verified separately by
    ``test_overrides_reach_the_model.py``.)
"""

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
    feature("Baseline Replay Determinism & Equivalence"),
]


def _open_isolated_testcase(fmu_path: Path):
    pytest.importorskip("pyfmi")
    from testcase import TestCase

    tmp = Path(tempfile.mkdtemp(prefix=f"boptest_rep_{fmu_path.parents[1].name}_"))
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
    "Cold re-initialization with activate=0 reproduces identical finite KPIs across all 12 compiled FMUs"
)
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_baseline_zero_activate_replay_is_deterministic_and_finite(fmu_path: Path) -> None:
    """Cold re-initialization with activate=0 must reproduce consistent finite KPIs."""
    if run_fmu_test_in_subprocess(
        "tests.fmu_behavioral.test_baseline_replay_equiv",
        "test_baseline_zero_activate_replay_is_deterministic_and_finite",
        fmu_path,
    ):
        return
    tc, tmp, prev_cwd = _open_isolated_testcase(fmu_path)
    try:
        start_s = 15 * 86400
        st_init1, msg_init1, _ = tc.initialize(start_time=start_s, warmup_period=3600)
        assert st_init1 == 200, f"{fmu_path.parents[1].name} initialize #1 failed: {msg_init1}"
        tc.set_step(900)
        for _ in range(8):
            st, msg, y = tc.advance({})
            assert st == 200, msg
            for k, v in y.items():
                assert math.isfinite(float(v)), f"Non-finite output {k}={v}"
        st1, _, kpi1 = tc.get_kpis()
        assert st1 == 200

        # Cold repeat
        st_init2, msg_init2, _ = tc.initialize(start_time=start_s, warmup_period=3600)
        assert st_init2 == 200, f"{fmu_path.parents[1].name} initialize #2 failed: {msg_init2}"
        tc.set_step(900)
        for _ in range(8):
            st, msg, _ = tc.advance({})
            assert st == 200, msg
        st2, _, kpi2 = tc.get_kpis()
        assert st2 == 200

        for k in ("tdis_tot", "idis_tot", "ener_tot", "cost_tot", "emis_tot"):
            v1, v2 = kpi1[k], kpi2[k]
            if v1 is None:
                assert v2 is None
            else:
                assert math.isclose(float(v1), float(v2), rel_tol=1e-6, abs_tol=1e-9), (
                    f"{fmu_path.parents[1].name} non-deterministic {k}: {v1} vs {v2}"
                )
    finally:
        os.chdir(prev_cwd)
        del tc
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
