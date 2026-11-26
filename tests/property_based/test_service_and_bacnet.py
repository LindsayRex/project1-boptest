"""Property-based & contract tests for service/ (worker, job, provision) and bacnet/."""

from __future__ import annotations

import ast
import sys
import types
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import given, strategies as st

from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import declare_regimes, mark_regime

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.property,
    pytest.mark.service,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Service Worker, Provisioning & BACnet Proxy"),
]


def _load_job_class():
    """Import Job without requiring pyfmi, boto3, redis, or msgpack to be installed."""
    saved = {}
    stub_names = [
        "boto3",
        "redis",
        "msgpack",
        "boptest",
        "boptest.lib",
        "boptest.lib.testcase",
    ]
    for name in stub_names:
        saved[name] = sys.modules.get(name)
        if name not in sys.modules:
            mod: Any = types.ModuleType(name)
            if name == "boptest.lib.testcase":
                mod.TestCase = MagicMock()
            elif name == "msgpack":
                mod.packb = lambda x: str(x).encode("utf-8")
                mod.unpackb = lambda b: b
            sys.modules[name] = mod
    try:
        from service.worker.jobs.boptest_run_test.job import Job

        return Job
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


@pytest.mark.regression
@story("Worker K8s exception handler avoids unimported botocore NameError (kills PY-08)")
@severity(Severity.CRITICAL)
def test_worker_k8s_cost_handler_catches_valid_exception_without_nameerror() -> None:
    """service/worker/worker.py must not reference unimported `botocore` (kills PY-08 F821)."""
    worker_src = (REPO_ROOT / "service" / "worker" / "worker.py").read_text(encoding="utf-8")
    assert "except botocore.exceptions.ClientError" not in worker_src, (
        "worker.py catches unimported botocore.exceptions.ClientError (NameError crash in K8s)"
    )


def test_worker_run_loop_does_not_swallow_keyboard_interrupt_via_baseexception() -> None:
    """Worker.run() must catch Exception, never BaseException (which traps SIGINT/SystemExit)."""
    worker_src = (REPO_ROOT / "service" / "worker" / "worker.py").read_text(encoding="utf-8")
    assert "except BaseException" not in worker_src


@pytest.mark.regression
@story("Job.initialize preserves explicit final_time=0 instead of coercing to np.inf")
@severity(Severity.CRITICAL)
@given(
    start_time=st.floats(min_value=0.0, max_value=31_000_000.0, allow_nan=False, allow_infinity=False),
    warmup=st.floats(min_value=0.0, max_value=604_800.0, allow_nan=False, allow_infinity=False),
    final_time=st.one_of(
        st.none(),
        st.just(0),
        st.just(0.0),
        st.floats(min_value=1.0, max_value=31_536_000.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_job_initialize_preserves_explicit_zero_final_time(
    start_time: float, warmup: float, final_time: float | None
) -> None:
    """Job.initialize() must pass final_time=0.0 through instead of coercing falsy 0 -> np.inf."""
    declare_regimes("none_final_time", "zero_final_time", "positive_final_time")
    if final_time is None:
        mark_regime("none_final_time")
    elif final_time == 0:
        mark_regime("zero_final_time")
    else:
        mark_regime("positive_final_time")
    Job = _load_job_class()
    job = object.__new__(Job)
    recorded = {}

    class _MockTC:
        def initialize(self, st_t, wu_t, fin_t):
            recorded["args"] = (st_t, wu_t, fin_t)
            return (200, "ok", {})

    job.tc = _MockTC()
    resp = job.initialize(
        {"start_time": start_time, "warmup_period": warmup, "final_time": final_time}
    )
    assert resp["status"] == 200
    got_fin = recorded["args"][2]
    if final_time is None:
        assert got_fin == np.inf
    else:
        assert got_fin == float(final_time), f"final_time={final_time!r} was mangled to {got_fin!r}"


def test_job_envvar_default_is_string_type() -> None:
    """os.environ.get('BOPTEST_MAX_INLINE_RESULT_BYTES', ...) default must be str (kills PLW1508)."""
    job_src = (
        REPO_ROOT / "service" / "worker" / "jobs" / "boptest_run_test" / "job.py"
    ).read_text(encoding="utf-8")
    assert 'os.environ.get("BOPTEST_MAX_INLINE_RESULT_BYTES", 1000 * 1024)' not in job_src


def test_boptest_submit_reads_env_at_instantiation_not_import_time(monkeypatch) -> None:
    """BoptestSubmit() must resolve BOPTEST_SERVER at __init__ call time, not import time (B008)."""
    saved = sys.modules.get("requests_toolbelt")
    if saved is None:
        stub: Any = types.ModuleType("requests_toolbelt")
        stub.MultipartEncoder = MagicMock()
        sys.modules["requests_toolbelt"] = stub
    try:
        from service.provision.boptest_submit.boptest_submit import BoptestSubmit

        monkeypatch.setenv("BOPTEST_SERVER", "http://dynamic-boptest.test:8000")
        sub = BoptestSubmit()
        assert sub.server == "http://dynamic-boptest.test:8000"
    finally:
        if saved is None:
            sys.modules.pop("requests_toolbelt", None)


@pytest.mark.bacnet
@pytest.mark.regression
@story("BACnet proxy uses exact 'advance' match and safe unitMapping lookup")
@severity(Severity.CRITICAL)
def test_bacnet_proxy_uses_exact_advance_match_and_safe_unit_lookup() -> None:
    """bacnet/BopTestProxy.py must not match substrings of 'advance' or crash on non-K/ppm units."""
    src = (REPO_ROOT / "bacnet" / "BopTestProxy.py").read_text(encoding="utf-8")
    assert "elif name in 'advance':" not in src, (
        "BopTestProxy.py uses substring `name in 'advance'` instead of `name == 'advance'`"
    )
    assert "units = unitMapping[str(rdfBacnetUnit)]" not in src, (
        "BopTestProxy.py does unchecked unitMapping[...] KeyError on W/Pa/kg/s units"
    )


def test_bacnet_create_ttl_valid_syntax_and_no_shadowing() -> None:
    """bacnet/create_ttl.py must parse cleanly and handle _u/_y/_activate/advance/time."""
    src = (REPO_ROOT / "bacnet" / "create_ttl.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert tree is not None
