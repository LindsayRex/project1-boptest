"""Hypothesis ObservableStateMachine exercising bacnet/BopTestProxy.py end-to-end.

Runs real `create_objects()` and `BOPTESTUpdater.process_task()` against lightweight
in-memory stubs for `bacpypes`, `rdflib`, and `requests`, proving:
- Non-K/ppm Brick units (e.g. `W`, `Pa`, `m3/s`) never crash `create_objects()` with KeyError.
- Point names that are substrings of `'advance'` (e.g. `'a'`, `'van'`, `'adv'`) are NEVER
  misclassified as the simulation advance trigger.
- Sticky BOPTEST `_activate` flags always reset to 0.0 when no priority-array override is present
  and turn to 1.0 iff a commandable input carries an active priority-array write.
- On-command stepping advances BOPTEST iff the BACnet `advance` counter strictly increases.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any
from typing import ClassVar
from unittest.mock import MagicMock

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import invariant, rule

from tests.support.allure_helpers import Severity, epic, feature, severity, story
from tests.support.stateful_observability import ObservableStateMachine

pytestmark = [
    pytest.mark.stateful,
    pytest.mark.bacnet,
    pytest.mark.regression,
    epic("3. Stateful Lifecycle & Sequence Invariants"),
    feature("BACnet Proxy Object Mapping & Advance Loop FSM"),
]


class _FakeBacnetObject:
    objectType = "analogValue"

    def __init__(self, **kwargs) -> None:
        self.objectName = kwargs.get("objectName")
        self.objectIdentifier = kwargs.get("objectIdentifier")
        self.presentValue = kwargs.get("presentValue", 0.0)
        self.relinquishDefault = kwargs.get("relinquishDefault", 0.0)
        self.statusFlags = kwargs.get("statusFlags", [0])
        self.units = None
        self._override: tuple[float, int | None] = (self.presentValue, None)

    def _highest_priority_value(self):
        return self._override


class _FakeAnalogInput(_FakeBacnetObject):
    objectType = "analogInput"


class _FakeAnalogOutput(_FakeBacnetObject):
    objectType = "analogOutput"


class _FakeAnalogValueCmd(_FakeBacnetObject):
    objectType = "analogValue"


class _FakeRecurringTask:
    def __init__(self, interval) -> None:
        self.interval = interval
        self.installed = False

    def install_task(self) -> None:
        self.installed = True


def _load_bacnet_proxy_module():
    """Import bacnet.BopTestProxy with minimal in-memory bacpypes/rdflib stubs."""
    stub_tree: dict[str, types.ModuleType] = {}

    def _mod(name: str) -> Any:
        m: Any = types.ModuleType(name)
        stub_tree[name] = m
        return m

    bac = _mod("bacpypes")
    dbg = _mod("bacpypes.debugging")
    dbg.bacpypes_debugging = lambda obj: obj
    dbg.ModuleLogger = lambda _g: MagicMock()
    _mod("bacpypes.consolelogging").ConfigArgumentParser = MagicMock()
    _mod("bacpypes.core").run = MagicMock()
    _mod("bacpypes.task").RecurringTask = _FakeRecurringTask
    _mod("bacpypes.basetypes").DateTime = object
    _mod("bacpypes.primitivedata").Real = float
    obj_mod = _mod("bacpypes.object")
    obj_mod.AnalogValueObject = _FakeBacnetObject
    obj_mod.DateTimeValueObject = _FakeBacnetObject
    obj_mod.AnalogInputObject = _FakeAnalogInput
    obj_mod.register_object_type = lambda **_kw: lambda cls: cls
    _mod("bacpypes.app").BIPSimpleApplication = type("_BIPApp", (), {})
    svc = _mod("bacpypes.service")
    _mod("bacpypes.service.device").DeviceCommunicationControlServices = type("_DevComm", (), {})
    _mod("bacpypes.service.object").ReadWritePropertyMultipleServices = type("_ReadWrite", (), {})
    loc = _mod("bacpypes.local")
    _mod("bacpypes.local.device").LocalDeviceObject = object
    loc_obj = _mod("bacpypes.local.object")
    loc_obj.AnalogValueCmdObject = _FakeAnalogValueCmd
    loc_obj.Commandable = lambda _t: type("_CommandableMixin", (), {})
    loc_obj.AnalogOutputCmdObject = _FakeAnalogOutput

    # Attach submodules to parent packages cleanly
    bac.debugging = dbg
    bac.service = svc
    bac.local = loc

    rdflib_mod = _mod("rdflib")

    class _FakeGraph:
        rows: ClassVar[list[tuple[str, str, str, str, str | None]]] = []
        parsed_files: ClassVar[list[str]] = []

        def parse(self, cfg: str):
            _FakeGraph.parsed_files.append(cfg)
            return self

        def query(self, _q: str):
            return list(_FakeGraph.rows)

    rdflib_mod.Graph = _FakeGraph

    saved = {k: sys.modules.get(k) for k in [*stub_tree, "bacnet.BopTestProxy"]}
    sys.modules.update(stub_tree)
    sys.modules.pop("bacnet.BopTestProxy", None)
    try:
        mod = importlib.import_module("bacnet.BopTestProxy")
        return mod, _FakeGraph
    finally:
        for k, orig in saved.items():
            if k == "bacnet.BopTestProxy":
                continue
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


@story(
    "BACnet proxy maps points, handles unknown units, and advances cleanly with sticky _activate resets"
)
@severity(Severity.CRITICAL)
class BacnetProxyStateMachine(ObservableStateMachine):
    """Fuzzes BACnet object creation, priority writes, unknown units, and on-command stepping."""

    def __init__(self) -> None:
        super().__init__()
        self.mod, self.graph_cls = _load_bacnet_proxy_module()
        self.mod.objects = {}
        self.mod.inputs = {}
        self.mod.activation_signal = {}
        self.mod.advance_counter = 0
        self.mod.testid = "bac-fsm-01"
        self.mod.baseurl = "http://mock-boptest"
        self.mod.boptest_inputs = {"payload": {"oveTSet_u": {"Unit": "K"}}}
        self.mod.nextState = {"payload": {"tz_y": 294.15, "oveTSet_u": 295.15, "p_y": 100.0}}

        self.graph_cls.parsed_files.clear()
        self.graph_cls.rows = [
            ("p1", "tz_y", "analog-input,1", "0", "K"),
            ("p2", "p_y", "analog-input,2", "0", "W"),
            ("p3", "oveTSet_u", "analog-output,3", "0", "K"),
            ("p4", "advance", "analog-output,4", "0", None),
            # Deliberate substring of 'advance' to catch `name in 'advance'` regression:
            ("p5", "van", "analog-input,5", "0", "ppm"),
            ("p6", "time", "analog-value,6", "0", None),
        ]
        self.app_objs: list[object] = []

        class _FakeApp:
            def add_object(_s, o):
                self.app_objs.append(o)

        self.mod.create_objects(_FakeApp(), "fake.ttl", oncommand=True)
        assert self.graph_cls.parsed_files == ["fake.ttl"]
        assert self.mod.objects["tz_y"].presentValue == 294.15
        assert self.mod.objects["van"].presentValue == 0.0
        assert "time" in self.mod.objects and "time" not in self.mod.inputs
        self.updater = self.mod.BOPTESTUpdater(interval=1000, oncommand=True)
        self.advance_posts: list[dict[str, float]] = []
        self.step_count = 0

        def _fake_post(_url, json=None, **_kw):
            self.advance_posts.append(dict(json or {}))
            self.step_count += 1
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "payload": {
                    "tz_y": 294.15 + 0.1 * self.step_count,
                    "oveTSet_u": float((json or {}).get("oveTSet_u", 295.15)),
                    "p_y": 150.0,
                }
            }
            return resp

        self.mod.requests.post = _fake_post
        self.cmd_counter = 0

    @rule(
        val=st.floats(min_value=288.15, max_value=303.15, allow_nan=False, allow_infinity=False),
        active=st.booleans(),
    )
    def write_setpoint_priority(self, val: float, active: bool) -> None:
        obj = self.mod.objects["oveTSet_u"]
        obj._override = (val, 16 if active else None)

    @rule(bump=st.booleans())
    def tick_updater(self, bump: bool) -> None:
        prev_posts = len(self.advance_posts)
        if bump:
            self.cmd_counter += 1
            self.mod.objects["advance"]._override = (float(self.cmd_counter), 16)
        self.updater.process_task()
        if bump:
            assert len(self.advance_posts) == prev_posts + 1
            sent = self.advance_posts[-1]
            override_val, prio = self.mod.objects["oveTSet_u"]._override
            if prio is not None:
                assert sent["oveTSet_activate"] == 1.0
                assert sent["oveTSet_u"] == override_val
            else:
                assert sent["oveTSet_activate"] == 0.0
                assert "oveTSet_u" not in sent
        else:
            assert len(self.advance_posts) == prev_posts

    @invariant()
    def substring_point_never_in_inputs_and_units_safe(self) -> None:
        assert "van" not in self.mod.inputs
        assert "advance" in self.mod.inputs
        assert self.mod.objects["tz_y"].units == "degreesKelvin"
        assert self.mod.objects["van"].units == "partsPerMillion"
        assert self.mod.objects["p_y"].units is None


TestBacnetProxyFSM = BacnetProxyStateMachine.TestCase
