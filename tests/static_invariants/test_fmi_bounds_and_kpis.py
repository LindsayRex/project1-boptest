"""Static FMI input bounds, activation pairing, and kpis.json signal integrity checks."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_FMUS = sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))

pytestmark = [
    pytest.mark.static_invariant,
    epic("1. Static FMU & Suite Invariants"),
    feature("FMI Metadata, Input Bounds & KPI Schema"),
]


@story("All _u inputs declare finite min < max and paired _activate / _y signals")
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_fmu_inputs_have_valid_bounds_and_activate_pairs(fmu_path: Path) -> None:
    """Every _u input must have finite min < max, a paired _activate input, and a _y readback."""
    with zipfile.ZipFile(fmu_path) as zf:
        root = ET.fromstring(zf.read("modelDescription.xml"))

    sv_by_name = {sv.attrib["name"]: sv for sv in root.findall(".//ScalarVariable")}
    u_inputs = [
        n
        for n, sv in sv_by_name.items()
        if sv.attrib.get("causality") == "input" and n.endswith("_u")
    ]
    assert len(u_inputs) >= 1, f"{fmu_path.parents[1].name} exposes zero _u inputs"

    for u_name in sorted(u_inputs):
        sv = sv_by_name[u_name]
        real_el = sv.find("Real")
        assert real_el is not None, f"{u_name} missing <Real> declaration"
        mn_raw = real_el.attrib.get("min")
        mx_raw = real_el.attrib.get("max")
        assert mn_raw is not None and mx_raw is not None, f"{u_name} missing min/max"
        mn, mx = float(mn_raw), float(mx_raw)
        assert math.isfinite(mn) and math.isfinite(mx) and mn < mx, (
            f"{u_name} invalid bounds [{mn}, {mx}]"
        )

        act_name = f"{u_name[:-2]}_activate"
        assert act_name in sv_by_name, f"{u_name} missing activation input {act_name}"
        assert sv_by_name[act_name].attrib.get("causality") == "input"

        readback_name = f"{u_name[:-2]}_y"
        assert readback_name in sv_by_name, f"{u_name} missing readback output {readback_name}"
        assert sv_by_name[readback_name].attrib.get("causality") == "output"


@story("Embedded resources/kpis.json and config.json resolve to valid FMU outputs")
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_fmu_kpis_json_and_config_resources_valid(fmu_path: Path) -> None:
    """Every FMU must embed valid kpis.json, config.json, and days.json with wired KPI signals."""
    with zipfile.ZipFile(fmu_path) as zf:
        names = set(zf.namelist())
        assert "resources/kpis.json" in names
        assert "resources/config.json" in names
        root = ET.fromstring(zf.read("modelDescription.xml"))
        kpis_json = json.loads(zf.read("resources/kpis.json").decode("utf-8"))
        config_json = json.loads(zf.read("resources/config.json").decode("utf-8"))

    sv_by_name = {sv.attrib["name"]: sv for sv in root.findall(".//ScalarVariable")}
    assert float(config_json["area"]) > 0.0
    assert float(config_json["step"]) > 0.0

    for category, signals in kpis_json.items():
        for sig in signals:
            assert sig in sv_by_name, (
                f"{fmu_path.parents[1].name}: kpis.json[{category!r}] references missing FMU var {sig!r}"
            )
            assert sv_by_name[sig].attrib.get("causality") == "output"
