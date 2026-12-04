"""Executable runtime verification across service/, data/, parsing/, and examples/.

Exercises live code paths (not just AST inspection) so branch coverage and pytestmut
mutation testing actively verify every non-FMU subsystem of BOPTEST:
- service/worker/worker.py & service/worker/logger.py
- service/provision/boptest_submit/boptest_submit.py
- data/data_manager.py (zip save/load round-trip, zone IDs, metadata, error paths)
- parsing/simulate.py & parsing/parser.py (overwrite helpers, Dymola XML parsing, write_wrapper)
- examples/python/custom_kpi/, controllers/controller.py, and interface.py
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import types
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from data.data_manager import Data_Manager
from examples.python.controllers.controller import Controller
from examples.python.custom_kpi.custom_kpi_calculator import CustomKPI
from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.property,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Full-Repo Runtime Coverage (Service, Data, Parsing, Examples)"),
]


@pytest.mark.service
@pytest.mark.regression
@story("Worker handles K8s ApiException cleanly and propagates KeyboardInterrupt")
@severity(Severity.CRITICAL)
def test_worker_runtime_process_job_k8s_and_interrupt(monkeypatch) -> None:
    """Exercise Worker.process_job, _update_k8s_pod_cost (ApiException), and run() exit."""

    class _FakeApiException(Exception):
        pass

    k8s_mod: Any = types.ModuleType("kubernetes")
    k8s_client = MagicMock()
    k8s_client.exceptions.ApiException = _FakeApiException
    k8s_api = MagicMock()
    k8s_api.read_namespaced_pod.side_effect = _FakeApiException("forbidden")
    k8s_client.CoreV1Api.return_value = k8s_api
    k8s_config = MagicMock()
    k8s_mod.client = k8s_client
    k8s_mod.config = k8s_config

    redis_mod: Any = types.ModuleType("redis")
    fake_redis = MagicMock()
    fake_redis.blpop.side_effect = [
        (b"jobs", json.dumps({"jobtype": "demo.job", "params": {"x": 1}}).encode()),
        RuntimeError("transient redis error"),
        KeyboardInterrupt(),
    ]
    redis_mod.Redis = MagicMock(return_value=fake_redis)

    monkeypatch.setitem(sys.modules, "kubernetes", k8s_mod)
    monkeypatch.setitem(sys.modules, "redis", redis_mod)
    monkeypatch.setenv("BOPTEST_REDIS_HOST", "localhost")
    monkeypatch.setenv("HOSTNAME", "worker-pod-1")
    monkeypatch.setenv("K8S_ENVIRONMENT", "1")
    sys.modules.pop("service.worker.worker", None)

    worker_mod = importlib.import_module("service.worker.worker")
    calls = []
    monkeypatch.setattr(worker_mod.subprocess, "call", lambda cmd: calls.append(cmd) or 0)

    w = worker_mod.Worker()
    with pytest.raises(KeyboardInterrupt):
        w.run()

    assert len(calls) == 1
    assert calls[0][:3] == ["python", "-m", "demo.job"]
    assert k8s_api.read_namespaced_pod.call_count >= 2


@pytest.mark.service
@story("BoptestSubmit uploads FMUs cleanly, closes file handles, and checks existence")
@severity(Severity.NORMAL)
def test_boptest_submit_attempt_and_exists(tmp_path: Path, monkeypatch) -> None:
    fmu = tmp_path / "demo_case" / "models" / "wrapped.fmu"
    fmu.parent.mkdir(parents=True)
    fmu.write_bytes(b"PK\x03\x04dummyfmu")

    stub_rt: Any = types.ModuleType("requests_toolbelt")

    class _FakeEncoder:
        content_type = "multipart/form-data; boundary=test"

        def __init__(self, fields):
            self.fields = fields

    stub_rt.MultipartEncoder = _FakeEncoder
    monkeypatch.setitem(sys.modules, "requests_toolbelt", stub_rt)
    sys.modules.pop("service.provision.boptest_submit.boptest_submit", None)
    sub_mod = importlib.import_module("service.provision.boptest_submit.boptest_submit")

    def _fake_get(url, headers=None):
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/post-form"):
            resp.json.return_value = {"url": "http://s3/upload", "fields": {"key": "demo"}}
        else:
            resp.json.return_value = [{"testcaseid": "demo_case"}]
        return resp

    def _fake_post(_url, data=None, headers=None, json=None):
        resp = MagicMock()
        resp.status_code = 204
        return resp

    monkeypatch.setattr(sub_mod.requests, "get", _fake_get)
    monkeypatch.setattr(sub_mod.requests, "post", _fake_post)
    monkeypatch.setenv("BOPTEST_SERVER", "http://boptest.local")

    sub = sub_mod.BoptestSubmit()
    assert sub.server == "http://boptest.local"
    assert sub._attempt_submit(str(fmu), "demo_case", "tok", shared=True) == "demo_case"
    assert sub._exists("/testcases/", "demo_case", "tok") is True
    assert sub._exists("/testcases/", "missing_case", "tok") is False


@pytest.mark.data
@pytest.mark.regression
@story("Data_Manager save_data_and_jsons -> load_data_and_jsons round-trip & zone metadata")
@severity(Severity.CRITICAL)
def test_data_manager_zip_save_load_roundtrip_and_metadata(tmp_path: Path) -> None:
    """Exercise full FMU zip resource packing, loading, zone ID parsing, and metadata."""
    models_dir = tmp_path / "models"
    res_dir = models_dir / "Resources"
    res_dir.mkdir(parents=True)

    fmu_path = models_dir / "wrapped.fmu"
    with zipfile.ZipFile(fmu_path, "w") as zf:
        zf.writestr("modelDescription.xml", "<fmiModelDescription/>")

    (models_dir / "kpis.json").write_text(
        json.dumps({"AirZoneTemperature[zoneA]": ["tz_y"], "ElectricPower": ["pe_y"]}),
        encoding="utf-8",
    )
    (models_dir / "days.json").write_text(json.dumps({"peak_heat_day": 16}), encoding="utf-8")
    (models_dir / "config.json").write_text(
        json.dumps({"name": "synthetic", "area": 100.0, "step": 900.0}),
        encoding="utf-8",
    )

    t = np.arange(0, 31536000 + 1, 3600, dtype=int)
    pd.DataFrame({"time": t, "TDryBul": 285.0 + 5.0 * np.sin(2.0 * np.pi * t / 86400.0)}).to_csv(
        res_dir / "weather.csv", index=False
    )
    pd.DataFrame(
        {
            "time": t,
            "LowerSetp[zoneA]": np.full_like(t, 293.15, dtype=float),
            "UpperSetp[zoneA]": np.full_like(t, 297.15, dtype=float),
            "PriceElectricPowerConstant": np.full_like(t, 0.2, dtype=float),
        }
    ).to_csv(res_dir / "schedules.csv", index=False)

    saver = Data_Manager()
    saver.save_data_and_jsons(str(fmu_path))

    class _LoadCase:
        fmupath = str(fmu_path)
        start_time = 0.0
        step = 3600.0
        data: Any = None
        kpi_json: Any = None
        days_json: Any = None
        config_json: Any = None

    case = _LoadCase()
    loader = Data_Manager(testcase=case)
    loader.load_data_and_jsons()

    assert loader._get_zone_identifiers() == ["zoneA"]
    meta = loader.get_data_metadata()
    assert "TDryBul" in meta and "LowerSetp[zoneA]" in meta
    assert "time" not in case.data.columns
    assert int(case.data.index[0]) == 0
    assert int(case.data.index[-1]) == 31536000
    assert np.allclose(case.data["LowerSetp[zoneA]"].to_numpy(), 293.15)
    assert math.isclose(float(case.data["TDryBul"].iloc[0]), 285.0, abs_tol=1e-9)


@pytest.mark.parsing
@pytest.mark.regression
@story(
    "parsing/simulate.py and parsing/parser.py runtime overwrite, Dymola XML, and wrapper generation"
)
@severity(Severity.NORMAL)
def test_parsing_simulate_and_parser_runtime(tmp_path: Path, monkeypatch) -> None:
    """Execute simulate(), overwrite_set/act, get_parameter_dymola, get_signal_types_dymola, write_wrapper."""
    pyfmi_stub: Any = types.ModuleType("pyfmi")
    fake_fmu = MagicMock()
    fake_fmu.get_model_variables.side_effect = lambda causality: (
        {"oveSet_u": None, "oveSet_activate": None, "oveAct_u": None, "oveAct_activate": None}
        if causality == 2
        else {"TZone_y": None}
    )
    fake_fmu.simulate_options.return_value = {}
    fake_fmu.simulate.return_value = {"time": [0.0, 1.0]}
    pyfmi_stub.load_fmu = MagicMock(return_value=fake_fmu)

    monkeypatch.setitem(sys.modules, "pyfmi", pyfmi_stub)
    sys.modules.pop("parsing.simulate", None)
    sys.modules.pop("parsing.parser", None)

    sim_mod = importlib.import_module("parsing.simulate")
    parser_mod = importlib.import_module("parsing.parser")

    assert sim_mod.simulate(overwrite=None) == {"time": [0.0, 1.0]}
    assert sim_mod.simulate(overwrite="set") == {"time": [0.0, 1.0]}
    assert sim_mod.simulate(overwrite="act") == {"time": [0.0, 1.0]}
    with pytest.raises(ValueError, match="bad_mode"):
        sim_mod.simulate(overwrite="bad_mode")

    xml = ET.fromstring(
        """
        <fmiModelDescription>
          <TypeDefinitions>
            <SimpleType name="Buildings.Utilities.IO.SignalExchange.SignalTypes.SignalsForKPIs">
              <Enumeration>
                <Item name="AirZoneTemperature" value="1"/>
                <Item name="ElectricPower" value="2"/>
              </Enumeration>
            </SimpleType>
          </TypeDefinitions>
          <ModelVariables>
            <ScalarVariable name="con.oveTSet.description">
              <String start="Zone setpoint"/>
            </ScalarVariable>
          </ModelVariables>
        </fmiModelDescription>
        """
    )
    td_node = xml.find("TypeDefinitions")
    mv_node = xml.find("ModelVariables")
    assert td_node is not None and mv_node is not None
    stypes = parser_mod.get_signal_types_dymola(td_node.findall("SimpleType"))
    assert stypes == {"1": "AirZoneTemperature", "2": "ElectricPower"}
    desc = parser_mod.get_parameter_dymola(
        mv_node.findall("ScalarVariable"),
        "con.oveTSet",
        "description",
        "String",
    )
    assert desc == "Zone setpoint"

    # Exercise write_wrapper up to modelica file generation with mocked pymodelica
    pymod_stub: Any = types.ModuleType("pymodelica")
    pymod_stub.compile_fmu = MagicMock(return_value=str(tmp_path / "wrapped.fmu"))
    monkeypatch.setitem(sys.modules, "pymodelica", pymod_stub)
    monkeypatch.chdir(tmp_path)
    instances = {
        "Overwrite": {
            "con.oveTSet": {
                "Unit": "K",
                "Description": "Zone setpoint",
                "Minimum": 288.15,
                "Maximum": 303.15,
            }
        },
        "Read": {
            "zon.reaT": {
                "Unit": "K",
                "Description": "Zone air temp",
                "Minimum": None,
                "Maximum": None,
            }
        },
    }
    fmu_out, wrapped_mo = parser_mod.write_wrapper("DemoModel", ["DemoModel.mo"], instances)
    assert fmu_out.endswith("wrapped.fmu")
    assert wrapped_mo == "wrapped.mo"
    mo_text = (tmp_path / "wrapped.mo").read_text(encoding="utf-8")
    assert (
        "con_oveTSet_u" in mo_text and "con_oveTSet_activate" in mo_text and "zon_reaT_y" in mo_text
    )


@pytest.mark.examples
@story(
    "Example Controller wrapper, CustomKPI calculators, and interface.control_test execute cleanly"
)
@severity(Severity.NORMAL)
def test_examples_controller_custom_kpi_and_interface_runtime(tmp_path: Path, monkeypatch) -> None:
    """Exercise Controller, CustomKPI/MovingAverage/Deviation, and interface.control_test."""
    ctrl = Controller("examples.python.controllers.pid", use_forecast=False)
    u0 = ctrl.initialize()
    assert u0["oveAct_activate"] == 1 and u0["oveAct_u"] == 0
    u1 = ctrl.compute_control({"TRooAir_y": 290.15})
    assert u1["oveAct_activate"] == 1 and u1["oveAct_u"] > 0.0

    cfg_path = tmp_path / "custom_kpi.json"
    cfg = {
        "ma": {
            "required": {
                "name": "ma_power",
                "kpi_file": "examples.python.custom_kpi.custom_kpis_example",
                "kpi_class": "MovingAverage",
                "data_points": {"p1": "PHea_y"},
            },
            "optional": {"data_point_num": 3},
        },
        "dev": {
            "required": {
                "name": "temp_dev",
                "kpi_file": "examples.python.custom_kpi.custom_kpis_example",
                "kpi_class": "Deviation",
                "data_points": {"t1": "TRooAir_y"},
            },
            "optional": {"setpoint": 294},
        },
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    ma = CustomKPI(cfg["ma"])
    ma.processing_data({"PHea_y": 100.0})
    ma.processing_data({"PHea_y": 200.0})
    assert ma.calculation() == pytest.approx(150.0)

    dev = CustomKPI(cfg["dev"])
    dev.processing_data({"TRooAir_y": 296.0})
    assert dev.calculation() == pytest.approx(2.0)

    # Exercise examples.python.interface.control_test against a mocked REST server
    import requests
    from examples.python import interface as iface

    class _FakeResp(requests.Response):
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            super().__init__()
            self.status_code = status_code
            self._payload = payload

        def json(self, **_kwargs: Any) -> dict[str, Any]:
            return self._payload

    step_i = {"n": 0}

    def _fake_post(url, json=None, **_kw):
        if url.endswith("/select"):
            return _FakeResp(200, {"testid": "tid-1"})
        step_i["n"] += 1
        return _FakeResp(
            200, {"payload": {"time": step_i["n"] * 300.0, "TRooAir_y": 294.15, "PHea_y": 100.0}}
        )

    def _fake_get(url, **_kw):
        if "/name/" in url:
            return _FakeResp(200, {"payload": {"name": "testcase1"}})
        if "/inputs/" in url:
            return _FakeResp(200, {"payload": {"oveAct_u": {}, "oveAct_activate": {}}})
        if "/measurements/" in url:
            return _FakeResp(200, {"payload": {"TRooAir_y": {}, "PHea_y": {}}})
        if "/scenario/" in url:
            return _FakeResp(200, {"payload": {"electricity_price": "constant"}})
        if "/kpi/" in url:
            return _FakeResp(
                200,
                {
                    "payload": {
                        "ener_tot": 1.0,
                        "pele_tot": 0.1,
                        "pgas_tot": 0.0,
                        "pdih_tot": 0.0,
                        "tdis_tot": 0.0,
                        "idis_tot": 0.0,
                        "cost_tot": 0.2,
                        "emis_tot": 0.3,
                        "time_rat": 0.01,
                    }
                },
            )
        raise AssertionError(f"Unexpected GET {url}")

    def _fake_put(url, json=None, **_kw):
        if "/initialize/" in url:
            return _FakeResp(200, {"payload": {"time": 0.0, "TRooAir_y": 294.15}})
        if "/step/" in url:
            return _FakeResp(200, {"payload": {"step": 300}})
        if "/results/" in url:
            return _FakeResp(
                200,
                {
                    "payload": {
                        "time": [0.0, 300.0],
                        "TRooAir_y": [294.15, 294.15],
                        "PHea_y": [100.0, 100.0],
                        "oveAct_u": [0.0, 0.0],
                        "oveAct_activate": [0, 1],
                    }
                },
            )
        if "/stop/" in url:
            return _FakeResp(200, {"payload": None})
        raise AssertionError(f"Unexpected PUT {url}")

    monkeypatch.setattr(iface.requests, "post", _fake_post)
    monkeypatch.setattr(iface.requests, "get", _fake_get)
    monkeypatch.setattr(iface.requests, "put", _fake_put)

    kpi, df_res, custom_res, forecasts = iface.control_test(
        "testcase1",
        control_module="examples.python.controllers.pid",
        length=600,
        step=300,
        customized_kpi_config=str(cfg_path),
    )
    assert kpi["ener_tot"] == 1.0
    assert len(df_res) == 2
    assert len(custom_res["ma_power"]) == 2
    assert forecasts is None
