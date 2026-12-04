"""Hypothesis property-based tests for parsing/parser.py and parsing/simulate.py."""

from __future__ import annotations

import ast
import sys
import types
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from hypothesis import given, strategies as st

from tests.support.allure_helpers import Severity, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.property,
    pytest.mark.parsing,
    epic("2. Mathematical Properties & Differential Oracles"),
    feature("Modelica Signal-Exchange Parser"),
]


def _load_parser_module():
    saved = sys.modules.get("pyfmi")
    if saved is None:
        stub: Any = types.ModuleType("pyfmi")
        stub.load_fmu = MagicMock()
        sys.modules["pyfmi"] = stub
    try:
        from parsing import parser

        return parser
    finally:
        if saved is None:
            sys.modules.pop("pyfmi", None)


@given(
    parts=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            min_size=1,
            max_size=8,
        ),
        min_size=1,
        max_size=4,
    ),
    style=st.sampled_from(["input_signal", "input_activate", "output"]),
)
def test_make_var_name_produces_valid_modelica_identifier(parts: list[str], style: str) -> None:
    """Generated wrapper variable names must end with exact suffix and contain zero dots."""
    parser = _load_parser_module()
    block = ".".join(parts)
    got = parser._make_var_name(block, style=style)
    assert "." not in got
    expected_suffix = {
        "input_signal": "_u",
        "input_activate": "_activate",
        "output": "_y",
    }[style]
    assert got.endswith(expected_suffix)


@pytest.mark.regression
@story("parsing/simulate.py compares string literals with == never is (kills PY-09)")
@severity(Severity.NORMAL)
def test_simulate_py_uses_equality_not_identity_for_string_literals() -> None:
    """parsing/simulate.py must compare strings with `==`, never `is` (kills PY-09 F632)."""
    sim_path = REPO_ROOT / "parsing" / "simulate.py"
    tree = ast.parse(sim_path.read_text(encoding="utf-8"))
    bad_is_comparisons = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(comp, ast.Constant):
                    if isinstance(comp.value, (str, bytes, int, float)) and not isinstance(
                        comp.value, bool
                    ):
                        bad_is_comparisons.append((node.lineno, comp.value))
    assert bad_is_comparisons == [], (
        f"parsing/simulate.py uses `is` with literal(s): {bad_is_comparisons}"
    )


def test_parser_write_wrapper_has_no_unused_format_args() -> None:
    """parsing/parser.py .format() calls must match placeholder count (kills F523)."""
    p_path = REPO_ROOT / "parsing" / "parser.py"
    src = p_path.read_text(encoding="utf-8")
    assert "RealInput {0};\\n'.format(input_signals_w_info[block], block)" not in src
    assert "BooleanInput {0};\\n'.format(input_activate_w_info[block], block)" not in src
