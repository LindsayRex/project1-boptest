"""Hypothesis RuleBasedStateMachine fuzzing service/worker Job dispatch and payload offloading."""

from __future__ import annotations

import sys
import types
from typing import Any
from datetime import datetime
from unittest.mock import MagicMock

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import rule

from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import ObservableStateMachine

pytestmark = [
    pytest.mark.stateful,
    pytest.mark.service,
    epic("3. Stateful Lifecycle & Sequence Invariants"),
    feature("Worker Job RPC Dispatch & S3 Offload FSM"),
]


def _load_job_class():
    saved = {}
    for name in ("boto3", "redis", "msgpack", "boptest", "boptest.lib", "boptest.lib.testcase"):
        saved[name] = sys.modules.get(name)
        if name not in sys.modules:
            m: Any = types.ModuleType(name)
            if name == "boptest.lib.testcase":
                m.TestCase = MagicMock()
            elif name == "msgpack":
                m.packb = lambda x: repr(x).encode("utf-8")
                m.unpackb = lambda b: b
            sys.modules[name] = m
    try:
        from service.worker.jobs.boptest_run_test.job import Job

        return Job
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


@story("Worker Job dispatch preserves inline vs S3 offload integrity and partial scenario defaults")
@severity(Severity.CRITICAL)
class WorkerJobDispatchStateMachine(ObservableStateMachine):
    """Fuzzes arbitrary sequences of worker Job RPCs including inline vs S3 offload boundary."""

    def __init__(self) -> None:
        super().__init__()
        Job = _load_job_class()
        self.job = object.__new__(Job)
        self.job.testid = "test-fsm-001"
        self.job.s3_bucket_name = "boptest-bucket"
        self.job.max_inline_result_bytes = 256
        self.job.keep_running = True
        self.job.abort = False
        self.job.last_message_time = datetime.now()
        self.job.timeout = 900.0
        self.job.logger = MagicMock()
        self.s3_objects: dict[str, bytes] = {}

        class _FakeBucket:
            def put_object(_s, Key, Body, ContentType):
                self.s3_objects[Key] = Body

        self.job.s3_bucket = _FakeBucket()
        self.job.tc = MagicMock()
        self.job.tc.initialize.return_value = (200, "ok", {"time": 0.0})
        self.job.tc.set_scenario.return_value = (200, "ok", {"electricity_price": "constant"})
        self.job.tc.get_kpis.return_value = (200, "ok", {"ener_tot": 0.0})
        self.job.message_handlers = {
            "initialize": self.job.initialize,
            "set_scenario": self.job.set_scenario,
            "get_results": self.job.get_results,
            "get_kpis": self.job.get_kpis,
        }

    @rule(n_points=st.integers(min_value=1, max_value=120))
    def get_results_inline_or_s3(self, n_points: int) -> None:
        self.job.tc.get_results.return_value = (
            200,
            "ok",
            {"time": list(range(n_points)), "tz_y": [294.15] * n_points},
        )
        res = self.job.call_message_handler(
            "get_results",
            {"point_names": ["tz_y"], "start_time": 0, "final_time": n_points},
        )
        assert res["status"] == 200
        if isinstance(res["payload"], dict) and res["payload"].get("storage") == "s3":
            assert res["payload"]["key"] in self.s3_objects
        else:
            assert len(res["payload"]["time"]) == n_points

    @rule(
        price=st.sampled_from([None, "constant", "dynamic", "highly_dynamic"]),
        seed=st.one_of(st.none(), st.integers(min_value=0, max_value=9999)),
    )
    def set_scenario_partial_params(self, price, seed) -> None:
        params = {}
        if price is not None:
            params["electricity_price"] = price
        if seed is not None:
            params["seed"] = seed
        res = self.job.call_message_handler("set_scenario", params)
        assert res["status"] == 200
        # All 5 scenario keys must be defaulted cleanly without KeyError
        called_arg = self.job.tc.set_scenario.call_args[0][0]
        assert {
            "electricity_price",
            "time_period",
            "temperature_uncertainty",
            "solar_uncertainty",
            "seed",
        }.issubset(called_arg.keys())

    @rule(
        bad_method=st.text(min_size=1, max_size=12).filter(
            lambda s: s not in {"initialize", "set_scenario", "get_results", "get_kpis"}
        )
    )
    def unknown_method_raises_invalid_request(self, bad_method: str) -> None:
        try:
            self.job.call_message_handler(bad_method, {})
            raise AssertionError("Expected InvalidRequestError")
        except self.job.InvalidRequestError:
            pass


TestWorkerJobDispatchFSM = WorkerJobDispatchStateMachine.TestCase
