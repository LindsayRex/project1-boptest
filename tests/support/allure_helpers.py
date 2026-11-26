"""Graceful Allure decorator and attachment helpers for the BOPTEST verification pyramid.

When ``allure-pytest`` is installed, every helper delegates directly to the real ``allure``
module so ``pytest --alluredir=outputs/allure-results`` captures full Epic -> Feature -> Story
hierarchies, severity tags, descriptions, step timelines, and attached observability/coverage
artifacts.

When ``allure-pytest`` is NOT installed (e.g., a minimal contributor venv running plain pytest),
every decorator degrades cleanly to an identity no-op so tests still execute without error.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, TypeVar

try:
    import allure as _allure  # type: ignore[import-untyped]

    ALLURE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _allure = None
    ALLURE_AVAILABLE = False

_F = TypeVar("_F", bound=Callable[..., Any])


class Severity:
    """Standardized Allure severity levels with zero import failure if allure is absent."""

    BLOCKER = _allure.severity_level.BLOCKER if _allure is not None else "blocker"
    CRITICAL = _allure.severity_level.CRITICAL if _allure is not None else "critical"
    NORMAL = _allure.severity_level.NORMAL if _allure is not None else "normal"
    MINOR = _allure.severity_level.MINOR if _allure is not None else "minor"
    TRIVIAL = _allure.severity_level.TRIVIAL if _allure is not None else "trivial"


def _noop_decorator(*_args: Any, **_kwargs: Any) -> Callable[[_F], _F]:
    def _wrap(fn: _F) -> _F:
        return fn

    return _wrap


def epic(name: str) -> Callable[[_F], _F]:
    """Tag a test or class with an Allure Epic (top-level verification layer)."""
    return _allure.epic(name) if _allure is not None else _noop_decorator(name)


def feature(name: str) -> Callable[[_F], _F]:
    """Tag a test or class with an Allure Feature (BOPTEST subsystem)."""
    return _allure.feature(name) if _allure is not None else _noop_decorator(name)


def story(name: str) -> Callable[[_F], _F]:
    """Tag a test or class with an Allure Story (mathematical law or defect class)."""
    return _allure.story(name) if _allure is not None else _noop_decorator(name)


def severity(level: Any) -> Callable[[_F], _F]:
    """Tag a test or class with an Allure Severity (BLOCKER / CRITICAL / NORMAL / MINOR)."""
    return _allure.severity(level) if _allure is not None else _noop_decorator(level)


def description(text: str) -> Callable[[_F], _F]:
    """Attach a plain-language Allure description to a test."""
    return _allure.description(text) if _allure is not None else _noop_decorator(text)


def step(title: str):
    """Context manager for named Allure execution steps."""
    if _allure is not None:
        return _allure.step(title)
    return nullcontext()


def attach_text(body: str, name: str) -> None:
    """Attach plain text evidence to the active Allure test result (no-op if absent)."""
    if _allure is not None:
        _allure.attach(body, name=name, attachment_type=_allure.attachment_type.TEXT)


def attach_json(payload: Any, name: str) -> None:
    """Attach pretty-printed JSON evidence to the active Allure test result."""
    if _allure is not None:
        _allure.attach(
            json.dumps(payload, indent=2, sort_keys=True),
            name=name,
            attachment_type=_allure.attachment_type.JSON,
        )


def write_allure_environment(allure_dir: Path, props: dict[str, str]) -> None:
    """Write ``environment.properties`` into ``allure_dir`` for Allure's Environment widget."""
    allure_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}" for k, v in sorted(props.items())]
    (allure_dir / "environment.properties").write_text("\n".join(lines) + "\n", encoding="utf-8")
