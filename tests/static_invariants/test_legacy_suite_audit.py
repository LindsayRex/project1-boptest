"""Reproducible AST vacuousness & coverage census of BOPTEST's legacy testing/ suite.

This test module documents (without modifying legacy testing/) the structural blind spots
that motivate the new tests/ verification pyramid.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from tests.support.allure_helpers import Severity, attach_json, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_TESTING_DIR = REPO_ROOT / "testing"
# `'x_activate': 1`, `"x_activate":1`, `'x_activate': True` - with or without a space after the colon.
ACTIVATION = re.compile(r"""(\w+_activate)['"]\s*:\s*(?:1(?![\d.])|True\b)""")
# Legacy files that switch an override on, and the overrides they switch on.
LEGACY_ACTIVATIONS = {
    "test_bestest_hydronic_heat_pump.py": ["ovePum_activate"],
    "test_singlezone_commercial_hydronic.py": ["ovePum_activate"],
    "test_testcase.py": ["fcu_oveFan_activate"],
    "test_testcase1.py": ["oveAct_activate"],
    "test_testcase2.py": ["oveTSetRooHea_activate"],
}

pytestmark = [
    pytest.mark.static_invariant,
    epic("1. Static FMU & Suite Invariants"),
    feature("Legacy testing/ Structural Audit"),
]


def audit_legacy_testing_suite() -> dict[str, Any]:
    """Compute AST statistics over legacy testing/test_*.py files."""
    files = sorted(LEGACY_TESTING_DIR.glob("test_*.py"))
    per_file: list[dict[str, object]] = []
    total_tests = 0
    total_direct_asserts = 0
    activated: dict[str, list[str]] = {}

    for fp in files:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
        n_tests = 0
        n_asserts = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                n_tests += 1
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assert):
                        n_asserts += 1
                    elif isinstance(sub, ast.Call):
                        attr = getattr(sub.func, "attr", "")
                        if attr.startswith(("assert", "check_")):
                            n_asserts += 1
        # Overrides this file ever switches on (sets *_activate to 1 / True).
        overrides = sorted(set(ACTIVATION.findall(src)))
        has_activate_1 = bool(overrides)
        if has_activate_1:
            activated[fp.name] = overrides
        total_tests += n_tests
        total_direct_asserts += n_asserts
        per_file.append(
            {
                "file": fp.name,
                "test_methods": n_tests,
                "direct_asserts": n_asserts,
                "activates_override": has_activate_1,
            }
        )

    return {
        "n_files": len(files),
        "total_tests": total_tests,
        "total_direct_asserts": total_direct_asserts,
        "files_with_activate_one": sorted(activated),
        "activated_overrides": activated,
        "per_file": per_file,
    }


@story("Legacy testing/ remains untouched and its override-activation blind spots are documented")
@severity(Severity.NORMAL)
def test_legacy_testing_dir_intact_and_auditable() -> None:
    """Confirm legacy testing/ remains untouched and record its structural blind spots."""
    report = audit_legacy_testing_suite()
    attach_json(report, "legacy_testing_ast_audit")
    assert report["n_files"] >= 15
    assert report["total_tests"] >= 80
    # Five legacy files switch an override on; none of them is a setpoint of the bestest_air
    # thermostat, which is why BOP-FMU-01 was invisible to the legacy suite.
    assert report["activated_overrides"] == LEGACY_ACTIVATIONS
    b1_row = next(r for r in report["per_file"] if r["file"] == "test_bestest_air.py")
    assert b1_row["activates_override"] is False
    thermostat = {
        name
        for names in report["activated_overrides"].values()
        for name in names
        if "TSetCoo" in name
    }
    assert thermostat == set()
