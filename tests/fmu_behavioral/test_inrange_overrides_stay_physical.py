"""An overwrite inside its declared range must leave the emulator usable and its KPI powers physical.

Every case commands one documented control input at a value inside the ``[min, max]`` range that the
test case publishes, and checks three things the generic midpoint test cannot see: every ``advance``
answers 200, the run finishes within a wall-clock limit, and the KPI power signal stays below a
bound that follows from the documented size of the plant.

Each case runs in its own interpreter. A command that stalls the solver then fails the test instead
of blocking the session, and no two FMU instances are ever finalised by the same process.

The four cases are known defects of unmodified upstream emulator models. They are recorded as strict
expected failures: once a model is repaired, its case passes and the marker must be removed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from tests.support.allure_helpers import epic, feature

REPO_ROOT = Path(__file__).resolve().parents[2]
DAY, HOUR = 86400.0, 3600.0

pytestmark = [
    pytest.mark.fmu_behavioral,
    pytest.mark.pyfmi,
    pytest.mark.slow,
    epic("4. Live FMU Closed-Loop Physics"),
    feature("Upstream Modelica In-Range Override Physicality Pins (F-04, F-05, F-17, F-18)"),
]

_CHILD = textwrap.dedent(
    """
    import contextlib, io, json, os, sys
    import numpy as np

    repo, case, signal = sys.argv[1], sys.argv[2], sys.argv[3]
    start, warmup, step, steps = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
    command = json.loads(sys.argv[8])
    sys.path.insert(0, repo)
    from testcase import TestCase

    report = {}
    with contextlib.redirect_stdout(io.StringIO()):
        tc = TestCase(
            fmupath=os.path.join(repo, "testcases", case, "models", "wrapped.fmu"),
            forecast_uncertainty_params_path=os.path.join(repo, "forecast", "forecast_uncertainty_params.json"),
        )
        for label, u in (("baseline", {}), ("override", command)):
            status, message, _ = tc.initialize(start, warmup)
            assert status == 200, message
            assert tc.set_step(step)[0] == 200
            codes = []
            for _ in range(steps):
                codes.append(tc.advance(dict(u))[0])
                if codes[-1] != 200:
                    break
            time = np.asarray(tc.y_store["time"])
            power = np.asarray(tc.y_store[signal])[time >= start]
            report[label] = {"codes": codes, "peak_w": float(np.max(power)) if power.size else None}
            sys.__stdout__.write("PARTIAL " + json.dumps(report) + "\\n")
            sys.__stdout__.flush()
    sys.__stdout__.write("RESULT " + json.dumps(report) + "\\n")
    sys.__stdout__.flush()
    os._exit(0)  # skip interpreter teardown: the FMU is not finalised by a garbage collection
    """
)


def _run_case(
    tmp_path: Path,
    case: str,
    signal: str,
    start: float,
    warmup: float,
    step: float,
    steps: int,
    command: dict[str, float],
    wall_limit_s: float,
) -> dict[str, Any]:
    pytest.importorskip("pyfmi")
    arguments = [
        sys.executable,
        "-c",
        _CHILD,
        str(REPO_ROOT),
        case,
        signal,
        str(start),
        str(warmup),
        str(step),
        str(steps),
        json.dumps(command),
    ]
    try:
        done = subprocess.run(
            arguments,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=wall_limit_s,
            check=False,
        )
    except subprocess.TimeoutExpired as stalled:
        seen = (
            stalled.stdout.decode() if isinstance(stalled.stdout, bytes) else (stalled.stdout or "")
        )
        finished = [line for line in seen.splitlines() if line.startswith("PARTIAL ")]
        pytest.fail(
            f"{case}: the run did not finish within {wall_limit_s:.0f} s of wall-clock time "
            f"with {command}; completed parts: {finished[-1] if finished else 'none'}"
        )
    results = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert results, f"{case}: the child interpreter ended without a result\n{done.stderr[-2000:]}"
    return json.loads(results[-1][len("RESULT ") :])


_KNOWN_DEFECT = "known defect of the unmodified upstream emulator model: "

CASES = [
    pytest.param(
        "twozone_apartment_hydronic",
        "hydronicSystem_reaPPum_y",
        315 * DAY + 9 * HOUR,
        6 * HOUR,
        900.0,
        4,
        {"hydronicSystem_oveMpumCon_u": 700.0 / 3600.0, "hydronicSystem_oveMpumCon_activate": 1},
        # nominal hydraulic power = 0.194 kg/s / 995 kg/m3 * 12.5 kPa = 2.4 W; 1 kW is 400 times that
        1.0e3,
        120.0,
        id="twozone-pump-at-nominal-flow",
        marks=pytest.mark.xfail(
            strict=True,
            reason=_KNOWN_DEFECT + "the ideal flow-controlled pump is "
            "forced against closed zone valves and reports megawatts of electric power",
        ),
    ),
    pytest.param(
        "multizone_office_simple_hydronic",
        "heating_cooling_reaPProCoo_y",
        213 * DAY,
        12 * HOUR,
        3600.0,
        24,
        {"bms_oveTProCoo_u": 273.15, "bms_oveTProCoo_activate": 1},
        # documented nominal cooling capacity 302.5 kW; a chiller does not draw more electricity than that
        302.5e3,
        300.0,
        id="simple-hydronic-chilled-water-setpoint-at-declared-minimum",
        marks=pytest.mark.xfail(
            strict=True,
            reason=_KNOWN_DEFECT + "the linear EER crosses zero inside the "
            "declared setpoint range and P = |Q/EER| has a pole",
        ),
    ),
    pytest.param(
        "multizone_residential_hydronic",
        "boi_reaGasBoi_y",
        37 * DAY + 9 * HOUR,
        6 * HOUR,
        300.0,
        30,
        {"boi_oveBoi_u": 0.25, "boi_oveBoi_activate": 1},
        # nominal boiler power 7 kW at an efficiency of 0.9
        7000.0 / 0.9 * 1.01,
        180.0,
        id="residential-boiler-part-load-override",
        marks=pytest.mark.xfail(
            strict=True,
            reason=_KNOWN_DEFECT + "the overwrite bypasses the flow interlock "
            "and the safety controller; the boiler fires without flow until the solver stalls",
        ),
    ),
    pytest.param(
        "multizone_residential_hydronic",
        "boi_reaPpum_y",
        37 * DAY + 9 * HOUR,
        6 * HOUR,
        900.0,
        8,
        {"oveEmiPum_u": 1.0, "oveEmiPum_activate": 1},
        # largest value of the pump power table (105 W) plus fan, gas valves, DHW pump and standby
        200.0,
        180.0,
        id="residential-emission-pump-at-declared-maximum",
        marks=pytest.mark.xfail(
            strict=True,
            reason=_KNOWN_DEFECT + "the input is declared as a 0-1 control "
            "signal but is a mass flow rate in kg/s with a nominal value of 0.25",
        ),
    ),
]


@pytest.mark.parametrize(
    ("case", "signal", "start", "warmup", "step", "steps", "command", "cap_w", "wall_limit_s"),
    CASES,
)
def test_inrange_override_keeps_the_emulator_usable_and_its_kpi_power_physical(
    tmp_path: Path,
    case: str,
    signal: str,
    start: float,
    warmup: float,
    step: float,
    steps: int,
    command: dict[str, float],
    cap_w: float,
    wall_limit_s: float,
) -> None:
    report = _run_case(tmp_path, case, signal, start, warmup, step, steps, command, wall_limit_s)

    assert report["baseline"]["codes"] == [200] * steps, (
        f"{case}: the baseline itself failed: {report['baseline']}"
    )
    assert report["baseline"]["peak_w"] <= cap_w, (
        f"{case}: the bound of {cap_w:.0f} W is too tight, the baseline reaches {report['baseline']['peak_w']:.1f} W"
    )

    assert report["override"]["codes"] == [200] * steps, (
        f"{case}: advance answered {report['override']['codes'][-1]} at step {len(report['override']['codes'])} "
        f"of {steps} with {command}"
    )
    assert report["override"]["peak_w"] <= cap_w, (
        f"{case}: {signal} reaches {report['override']['peak_w']:.4g} W with {command}; "
        f"physical bound {cap_w:.4g} W, baseline peak {report['baseline']['peak_w']:.4g} W"
    )
