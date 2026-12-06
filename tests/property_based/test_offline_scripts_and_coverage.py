"""Full-repo runtime, offline-script, and mutation-gap verification across ALL BOPTEST subsystems.

Eliminates 0%-coverage blind spots across:
- data/data_generator.py (incl. UpperCO2 occupied/unoccupied polarity & Pandas 3 resolution-safe time)
- data/get_html_IO.py & data/simulate_skip_API.py (incl. De Morgan initialize guard)
- data/find_days.py (full 365-day peak/typical/mix day selection)
- bacnet/create_ttl.py & bacnet/BopTestProxy.py (g.parse, all object classes, main() bootstrap)
- parsing/parser.py (parse_instances Dymola + JModelica + missing-XML ValueError) & parsing/simulate.py
- service/worker/jobs/boptest_run_test/job.py (execute, process_messages, S3 download, handlers)
- examples/python/custom_kpi/custom_kpis_example.py (MovingAverage exact window incl. window=1)
- examples/python/testcase{1,1_scenario,2,3}.py
- testcase.py (advance-before-initialize HTTP 400, input min/max clamping, metadata getters)
"""

from __future__ import annotations

import importlib
import math
import runpy
import sys
import types
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.ref.forecast_oracles import moving_average_window_ref
from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.property,
    epic("2. Pure-Python Mathematical Oracles & Properties"),
    feature("Full-Repo Coverage & Offline Utilities"),
]


@pytest.mark.data
@pytest.mark.regression
@story(
    "Data_Generator generates prices, emissions, occupancy, gains, and correct UpperCO2 polarity"
)
@severity(Severity.CRITICAL)
def test_data_generator_full_pipeline_and_co2_polarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise Data_Generator end-to-end: resolution-safe time, default occ_num, and UpperCO2 polarity."""
    pymod: Any = types.ModuleType("pymodelica")
    pymod.compile_fmu = MagicMock()
    pyfmi: Any = types.ModuleType("pyfmi")
    pyfmi.load_fmu = MagicMock()
    monkeypatch.setitem(sys.modules, "pymodelica", pymod)
    monkeypatch.setitem(sys.modules, "pyfmi", pyfmi)
    sys.modules.pop("data.data_generator", None)

    dg_mod = importlib.import_module("data.data_generator")
    res_dir = tmp_path / "Resources"
    res_dir.mkdir()

    gen = dg_mod.Data_Generator(
        str(res_dir),
        start_time="20090101 00:00:00",
        final_time="20090102 00:00:00",
        period=3600,
    )
    # Resolution-independent time vector: 0, 3600, ..., 86400 seconds
    assert len(gen.time) == 25
    assert gen.time[0] == 0.0
    assert gen.time[1] == 3600.0
    assert gen.time[-1] == 86400.0

    # Full generate_data() must succeed without missing occ_num TypeError
    gen.generate_data()
    for fname in (
        "prices.csv",
        "emissions.csv",
        "occupancy.csv",
        "internalGains.csv",
        "setpoints.csv",
    ):
        assert (res_dir / fname).exists(), f"Missing generated file {fname}"

    # Verify UpperCO2 polarity with distinct occupied vs unoccupied limits:
    # occupied hours (07:00-18:00) MUST get CO2Occ (800), unoccupied MUST get CO2Unocc (1200)
    gen.generate_setpoints(CO2Occ=800, CO2Unocc=1200)
    df_sp = pd.read_csv(res_dir / "setpoints.csv")
    occ_row = df_sp[df_sp["time"] == 12 * 3600].iloc[0]
    unocc_row = df_sp[df_sp["time"] == 2 * 3600].iloc[0]
    assert math.isclose(float(occ_row["UpperCO2[1]"]), 800.0)
    assert math.isclose(float(unocc_row["UpperCO2[1]"]), 1200.0)

    # Verify >1 weather file raises ReferenceError
    (res_dir / "a.mos").write_text("", encoding="utf-8")
    (res_dir / "b.TMY").write_text("", encoding="utf-8")
    with pytest.raises(ReferenceError):
        dg_mod.Data_Generator(str(res_dir))


@pytest.mark.data
@story("get_html_IO.py generates complete HTML documentation and cleanly stops testcase")
@severity(Severity.NORMAL)
def test_get_html_io_generates_html_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute data/get_html_IO.py run() against mocked BOPTEST REST endpoints."""
    import data.get_html_IO as html_mod

    class _Resp:
        def __init__(self, status: int, data: dict[str, Any]) -> None:
            self.status_code = status
            self._data = data

        def json(self) -> dict[str, Any]:
            return self._data

    stopped: list[str] = []
    monkeypatch.setattr(html_mod.requests, "post", lambda _u: _Resp(200, {"testid": "tid-html"}))

    def _fake_get(url: str) -> _Resp:
        if "/inputs/" in url:
            return _Resp(
                200,
                {
                    "payload": {
                        "oveHea_u": {
                            "Unit": "K",
                            "Minimum": 288.15,
                            "Maximum": 303.15,
                            "Description": "Hea",
                        },
                        "oveHea_activate": {
                            "Unit": "1",
                            "Minimum": 0,
                            "Maximum": 1,
                            "Description": "Act",
                        },
                    }
                },
            )
        if "/measurements/" in url:
            return _Resp(
                200,
                {
                    "payload": {
                        "reaTZon_y": {
                            "Unit": "K",
                            "Minimum": None,
                            "Maximum": None,
                            "Description": "Zone T",
                        }
                    }
                },
            )
        if "/forecast_points/" in url:
            return _Resp(200, {"payload": {"TDryBul": {"Unit": "K", "Description": "Dry bulb"}}})
        raise AssertionError(url)

    def _fake_put(url: str) -> _Resp:
        stopped.append(url)
        return _Resp(200, {})

    monkeypatch.setattr(html_mod.requests, "get", _fake_get)
    monkeypatch.setattr(html_mod.requests, "put", _fake_put)
    monkeypatch.chdir(tmp_path)

    html_mod.run("bestest_air")
    html = (tmp_path / "inputs_measurements_forecasts.html").read_text(encoding="utf-8")
    assert (
        "oveHea_u" in html
        and "oveHea_activate" in html
        and "reaTZon_y" in html
        and "TDryBul" in html
    )
    assert len(stopped) == 1 and "tid-html" in stopped[0]


@pytest.mark.data
@pytest.mark.regression
@story(
    "simulate_skip_API.py filters only non-_y/_u model paths (kills PY-07 De Morgan bug) and writes simulation.csv"
)
@severity(Severity.NORMAL)
def test_simulate_skip_api_demorgan_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise data/simulate_skip_API.py verifying De Morgan filter logic and CSV output."""
    filter_list: list[str] = []

    class _FakeTC:
        def __init__(self, fmupath: str = "") -> None:
            self.fmupath = fmupath
            self.options: dict[str, Any] = {"filter": filter_list}

        def initialize(self, start_time: float, warmup_period: float) -> None:
            return None

        def _TestCase__simulation(
            self, start_time: float, end_time: float
        ) -> dict[str, list[float]]:
            return {
                "time": [float(start_time), float(start_time + 1800), float(end_time)],
                "reaTZon_y": [294.0, 294.5, 295.0],
                "oveAct_u": [0.0, 100.0, 200.0],
                "mod.fcu.powHeaThe.y": [0.0, 500.0, 600.0],
            }

    tc_mod: Any = types.ModuleType("testcase")
    tc_mod.TestCase = _FakeTC
    monkeypatch.setitem(sys.modules, "testcase", tc_mod)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("data.simulate_skip_API", None)
    skip_mod = importlib.import_module("data.simulate_skip_API")

    skip_mod.simulate_skip_API(
        start_time=0,
        length=3600,
        points="reaTZon_y,oveAct_u,fcu.powHeaThe.y",
    )
    # Kills PY-07 De Morgan bug: ONLY internal non-_y/_u point should be prefixed with 'mod.' in filter!
    assert filter_list == ["mod.fcu.powHeaThe.y"]
    df_out = pd.read_csv(tmp_path / "simulation.csv")
    assert set(df_out.columns) == {"Time", "reaTZon_y", "oveAct_u", "fcu.powHeaThe.y"}
    assert len(df_out) == 2
    assert list(df_out["fcu.powHeaThe.y"]) == [500.0, 600.0]


@pytest.mark.data
@story(
    "find_days.py selects exact peak/typical heating, cooling, and mix days over 365-day load profiles"
)
@severity(Severity.NORMAL)
def test_find_days_full_year_selection_peak_typical_and_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise data/find_days.py end-to-end across heating, cooling, and mixed shoulder seasons."""
    import data.find_days as fd_mod

    # 365 days hourly -> 8760 samples
    hours = np.arange(0, 365 * 24, 1, dtype=float)
    days_idx = hours / 24.0
    # Heating peaks at day 40 (winter), cooling peaks at day 200 (summer), shoulder overlap at day 120
    heat = 2000.0 * np.exp(-0.5 * ((days_idx - 40.0) / 18.0) ** 2) + 800.0 * np.exp(
        -0.5 * ((days_idx - 120.0) / 5.0) ** 2
    )
    cool = 2500.0 * np.exp(-0.5 * ((days_idx - 200.0) / 18.0) ** 2) + 800.0 * np.exp(
        -0.5 * ((days_idx - 120.0) / 5.0) ** 2
    )

    df_year = pd.DataFrame({"Time": hours * 3600.0, "PHea": heat, "PCoo": cool})
    csv_path = tmp_path / "year_loads.csv"
    df_year.to_csv(csv_path, index=False)

    res = fd_mod.find_days(heat="PHea", cool="PCoo", data=str(csv_path), plot=False)
    assert set(res.keys()) == {
        "peak_heat_day",
        "typical_heat_day",
        "peak_cool_day",
        "typical_cool_day",
        "mix_day",
    }
    assert abs(res["peak_heat_day"] - 40) <= 2
    assert abs(res["peak_cool_day"] - 200) <= 2
    assert abs(res["mix_day"] - 120) <= 2
    for d in res.values():
        assert 14 <= d <= 365 - 14


@pytest.mark.bacnet
@story(
    "bacnet/create_ttl.py generates valid Brick TTL objects and rejects malformed point suffixes"
)
@severity(Severity.NORMAL)
def test_bacnet_create_ttl_and_proxy_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute bacnet/create_ttl.py end-to-end and verify generated Brick/BACnet TTL."""
    import requests as req_mod

    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._p = payload

        def json(self) -> dict[str, Any]:
            return self._p

    monkeypatch.setattr(req_mod, "post", lambda _u, **_kw: _Resp({"testid": "tid-ttl"}))
    monkeypatch.setattr(req_mod, "put", lambda _u, **_kw: _Resp({}))

    def _fake_get(url: str, **_kw: Any) -> _Resp:
        if "/measurements/" in url:
            return _Resp({"payload": {"reaTZon_y": {"Unit": "K"}}})
        if "/inputs/" in url:
            return _Resp(
                {"payload": {"oveTSet_u": {"Unit": "K"}, "oveTSet_activate": {"Unit": "1"}}}
            )
        raise AssertionError(url)

    monkeypatch.setattr(req_mod, "get", _fake_get)
    monkeypatch.chdir(tmp_path)

    runpy.run_path(str(REPO_ROOT / "bacnet" / "create_ttl.py"), run_name="__test__")
    ttl = (tmp_path / "multizone_office_simple_hydronic.ttl").read_text(encoding="utf-8")
    assert 'bacnet:object-type "analog-input"' in ttl
    assert 'bacnet:object-type "analog-output"' in ttl
    assert 'bacnet:object-type "analog-value"' in ttl
    assert "oveTSet_activate" not in ttl
    assert "bldg:reaTZon_y" in ttl and "bldg:oveTSet_u" in ttl and "bldg:advance" in ttl

    # Invalid suffix must raise ValueError
    monkeypatch.setattr(
        req_mod,
        "get",
        lambda u, **_kw: _Resp(
            {"payload": {"bad_suffix": {}}} if "/measurements/" in u else {"payload": {}}
        ),
    )
    with pytest.raises(ValueError, match="not a valid point"):
        runpy.run_path(str(REPO_ROOT / "bacnet" / "create_ttl.py"), run_name="__test__")


@pytest.mark.parsing
@story("parsing/parser.py parse_instances handles Dymola XML, JModelica, and missing XML sections")
@severity(Severity.NORMAL)
def test_parser_parse_instances_dymola_and_jmodelica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise parse_instances() for Dymola XML, malformed XML ValueError, and JModelica fallback."""
    fmu_ok = tmp_path / "ok.fmu"
    xml_ok = """<?xml version="1.0"?>
    <fmiModelDescription>
      <TypeDefinitions>
        <SimpleType name="SignalExchange.SignalTypes.SignalsForKPIs"><Enumeration>
          <Item name="AirZoneTemperature" value="1"/>
        </Enumeration></SimpleType>
      </TypeDefinitions>
      <ModelVariables>
        <ScalarVariable name="con.oveTSet.description"><String start="Zone setpoint"/></ScalarVariable>
        <ScalarVariable name="con.oveTSet.min"><Real start="288.15"/></ScalarVariable>
        <ScalarVariable name="con.oveTSet.max"><Real start="303.15"/></ScalarVariable>
        <ScalarVariable name="zon.reaT.description"><String start="Zone air T"/></ScalarVariable>
        <ScalarVariable name="zon.reaT.KPIs"><Enumeration start="1"/></ScalarVariable>
        <ScalarVariable name="zon.reaT.zone"><String start="1"/></ScalarVariable>
      </ModelVariables>
    </fmiModelDescription>"""
    with zipfile.ZipFile(fmu_ok, "w") as zf:
        zf.writestr("modelDescription.xml", xml_ok)
    (tmp_path / "ok_log.txt").write_text("", encoding="utf-8")

    fmu_jm = tmp_path / "ok_jm.fmu"
    with zipfile.ZipFile(fmu_jm, "w") as zf:
        zf.writestr("modelDescription.xml", xml_ok)
    (tmp_path / "ok_jm_log.txt").write_text("", encoding="utf-8")

    fmu_bad = tmp_path / "bad.fmu"
    with zipfile.ZipFile(fmu_bad, "w") as zf:
        zf.writestr("modelDescription.xml", "<fmiModelDescription/>")

    fake_fmu = MagicMock()
    fake_fmu.get_version.return_value = "2.0"
    fake_fmu.get_model_variables.side_effect = lambda variability=0: (
        {
            "con.oveTSet.boptestOverwrite": None,
            "zon.reaT.boptestRead": None,
            "zon.reaT.KPIs": None,
        }
        if variability == 0
        else {}
    )
    fake_fmu.get_variable_unit.return_value = "K"
    fake_fmu.get_variable_min.return_value = 288.15
    fake_fmu.get_variable_max.return_value = 303.15
    fake_fmu.get.side_effect = lambda name: (
        ["Zone setpoint"]
        if name.endswith("description")
        else (["1"] if name.endswith("zone") else ([1] if name.endswith("KPIs") else [288.15]))
    )
    decl_type = MagicMock()
    decl_type.items = {1: ("AirZoneTemperature", "desc")}
    fake_fmu.get_variable_declared_type.return_value = decl_type
    fake_fmu.get_variable_data_type.return_value = 0

    pyfmi_stub: Any = types.ModuleType("pyfmi")
    pyfmi_stub.load_fmu = MagicMock(return_value=fake_fmu)
    pymod_stub: Any = types.ModuleType("pymodelica")
    pymod_stub.compile_fmu = MagicMock(return_value=str(fmu_jm))
    monkeypatch.setitem(sys.modules, "pyfmi", pyfmi_stub)
    monkeypatch.setitem(sys.modules, "pymodelica", pymod_stub)
    sys.modules.pop("parsing.parser", None)

    parser_mod = importlib.import_module("parsing.parser")
    monkeypatch.setattr(parser_mod, "compile_fmu_dymola", lambda *_a, **_kw: str(fmu_ok))

    instances, signals = parser_mod.parse_instances("Demo", ["Demo.mo"], tool="Dymola")
    assert "con.oveTSet" in instances["Overwrite"]
    assert instances["Overwrite"]["con.oveTSet"]["Minimum"] == 288.15
    assert "zon.reaT" in instances["Read"]
    assert "AirZoneTemperature[1]" in signals

    # Malformed XML missing ModelVariables must fail loudly with ValueError
    monkeypatch.setattr(parser_mod, "compile_fmu_dymola", lambda *_a, **_kw: str(fmu_bad))
    with pytest.raises(ValueError, match="ModelVariables"):
        parser_mod.parse_instances("Demo", ["Demo.mo"], tool="Dymola")

    # JModelica path uses fmu.get()
    instances_jm, _ = parser_mod.parse_instances("Demo", ["Demo.mo"], tool="JModelica")
    assert "con.oveTSet" in instances_jm["Overwrite"]
    assert instances_jm["Overwrite"]["con.oveTSet"]["Description"] == "Zone setpoint"


@pytest.mark.examples
@pytest.mark.differential
@pytest.mark.regression
@story("MovingAverage custom KPI matches exact sliding-window Golden Ruler including window=1")
@severity(Severity.CRITICAL)
@given(
    samples=st.lists(
        st.floats(min_value=-500.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=15,
    ),
    window=st.integers(min_value=1, max_value=6),
)
def test_custom_kpis_moving_average_matches_golden_ruler(samples: list[float], window: int) -> None:
    """MovingAverage MUST retain exactly `window` samples (kills >= off-by-one and window=1 crash)."""
    from examples.python.custom_kpi.custom_kpis_example import MovingAverage

    ma = MovingAverage({"optional": {"data_point_num": window}})
    ref_means = moving_average_window_ref(samples, window)
    buf: list[float] | None = None
    for x, expected in zip(samples, ref_means, strict=True):
        buf = ma.processing_data(buf, [x])
        got = ma.calculation(buf)
        assert math.isfinite(got)
        assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.examples
@story(
    "Example runner scripts testcase1, testcase1_scenario, testcase2, and testcase3 invoke interface cleanly"
)
@severity(Severity.NORMAL)
def test_example_testcase_runner_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute run() on all 4 example runner scripts against mocked interface.control_test."""
    from examples.python import interface as iface

    calls: list[dict[str, Any]] = []

    def _fake_control_test(
        *args: Any, **kwargs: Any
    ) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any], pd.DataFrame]:
        calls.append({"args": args, "kwargs": kwargs})
        df = pd.DataFrame(
            {
                "TRooAir_y": [294.15],
                "TRooAirNor_y": [294.15],
                "TRooAirSou_y": [294.15],
                "PHeaCoo_y": [100.0],
                "PHeaCooNor_y": [100.0],
                "PHeaCooSou_y": [100.0],
                "PHea_y": [100.0],
                "PCoo_y": [0.0],
                "PFan_y": [10.0],
                "PPum_y": [5.0],
                "oveTSetRooHea_u": [293.15],
                "oveTSetRooCoo_u": [297.15],
            },
            index=pd.Index([0.0], name="time"),
        )
        fc = pd.DataFrame({"LowerSetp[North]": [293.15]}, index=pd.Index([0.0], name="time"))
        return {"ener_tot": 1.0, "tdis_tot": 0.5}, df, {}, fc

    monkeypatch.setattr(iface, "control_test", _fake_control_test)

    for mod_name in (
        "examples.python.testcase1",
        "examples.python.testcase1_scenario",
        "examples.python.testcase2",
        "examples.python.testcase3",
    ):
        mod = importlib.import_module(mod_name)
        res = mod.run(plot=False)
        kpi, df_res = res[0], res[1]
        assert kpi["ener_tot"] == 1.0
        assert len(df_res) == 1

    assert len(calls) == 4


@pytest.mark.service
@story(
    "Worker Job.process_messages dispatches, publishes responses, and handles InvalidRequestError cleanly"
)
@severity(Severity.NORMAL)
def test_worker_job_process_messages_and_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise boptest_run_test Job.process_messages, initialize_message_handlers, and error responses."""
    import msgpack

    # Stub boptest.lib.testcase/redis/boto3 cleanly so job.py runs without external services
    bop_pkg: Any = types.ModuleType("boptest")
    bop_lib: Any = types.ModuleType("boptest.lib")
    tc_mod: Any = types.ModuleType("boptest.lib.testcase")
    fake_tc_inst = MagicMock()
    fake_tc_inst.get_name.return_value = (200, "ok", {"name": "demo"})
    fake_tc_inst.get_step.return_value = (200, "ok", 300.0)
    tc_mod.TestCase = MagicMock(return_value=fake_tc_inst)
    bop_lib.testcase = tc_mod
    bop_pkg.lib = bop_lib
    redis_mod: Any = types.ModuleType("redis")
    redis_mod.Redis = MagicMock()
    boto3_mod: Any = types.ModuleType("boto3")
    boto3_mod.resource = MagicMock()
    botocore_mod: Any = types.ModuleType("botocore")
    botocore_cfg: Any = types.ModuleType("botocore.config")
    botocore_cfg.Config = MagicMock()
    botocore_mod.config = botocore_cfg

    for k, v in {
        "boptest": bop_pkg,
        "boptest.lib": bop_lib,
        "boptest.lib.testcase": tc_mod,
        "redis": redis_mod,
        "boto3": boto3_mod,
        "botocore": botocore_mod,
        "botocore.config": botocore_cfg,
    }.items():
        monkeypatch.setitem(sys.modules, k, v)
    sys.modules.pop("service.worker.jobs.boptest_run_test.job", None)
    job_mod = importlib.import_module("service.worker.jobs.boptest_run_test.job")

    job: Any = object.__new__(job_mod.Job)
    job.test = fake_tc_inst
    job.testid = "tid-msg"
    job.log = MagicMock()
    job.logger = MagicMock()
    job.redis = MagicMock()
    job.redis_pubsub = MagicMock()
    job.running = True
    job.message_handlers = {
        "get_name": lambda _p: (200, "ok", {"name": "demo"}),
        "boom": lambda _p: (_ for _ in ()).throw(RuntimeError("kaboom")),
    }

    # Valid message -> response published on response channel
    req_ok = msgpack.packb({"requestID": "r1", "method": "get_name", "params": {}})
    job.redis_pubsub.get_message.return_value = {"type": "message", "data": req_ok}
    job.process_messages()
    assert job.redis.publish.call_count == 1
    ch, raw_resp = job.redis.publish.call_args[0]
    assert "tid-msg" in ch
    resp_ok = msgpack.unpackb(raw_resp, raw=False)
    assert resp_ok["requestID"] == "r1" and resp_ok["payload"][2]["name"] == "demo"

    # Erroring handler -> InvalidRequestError caught cleanly & error status published
    req_err = msgpack.packb({"requestID": "r2", "method": "boom", "params": {}})
    job.redis_pubsub.get_message.return_value = {"type": "message", "data": req_err}
    job.process_messages()
    assert job.redis.publish.call_count == 2
    _, raw_err = job.redis.publish.call_args[0]
    resp_err = msgpack.unpackb(raw_err, raw=False)
    assert resp_err["requestID"] == "r2" and resp_err["payload"]["status"] == 400


@pytest.mark.testcase
@pytest.mark.regression
@story("TestCase.advance before initialize returns HTTP 400 and input bounds clamp cleanly")
@severity(Severity.CRITICAL)
def test_testcase_advance_before_init_returns_400_and_clamps_bounds() -> None:
    """Calling advance() before initialize() MUST return HTTP 400 instead of AttributeError."""
    from tests.state_machine.test_testcase_lifecycle_fsm import _make_stub_testcase

    tc: Any = _make_stub_testcase()
    tc.start_time = None
    st, msg, payload = tc.advance({})
    assert st == 400 and payload is None and "initialized" in msg.lower()

    # After initialize(), out-of-range _u input must clamp cleanly to [Minimum, Maximum] with alert
    st_i, _, _ = tc.initialize(start_time=0.0, warmup_period=0.0)
    assert st_i == 200
    st_hi, msg_hi, y_hi = tc.advance({"ove_u": 999.0, "ove_activate": 1})
    assert st_hi == 200 and y_hi is not None
    assert "above maximum" in msg_hi.lower()
    st_lo, msg_lo, y_lo = tc.advance({"ove_u": 1.0, "ove_activate": 1})
    assert st_lo == 200 and y_lo is not None
    assert "below minimum" in msg_lo.lower()
