"""Rule-firing observability for Hypothesis ``RuleBasedStateMachine`` tests.

Closes the state-machine blind spot of "green is not tested": a passing state machine
proves invariants held across the orderings Hypothesis actually explored, but does NOT
by itself prove that every declared rule fired. A rule gated behind an unsatisfiable
``@precondition`` or unreachable state transition is silently dead unless instrumented.

Usage:
    from tests.support.stateful_observability import ObservableStateMachine

    class MyLifecycleMachine(ObservableStateMachine):
        @rule(...)
        def step(self, ...):
            ...

Every ``@rule`` and ``@initialize`` automatically emits ``rule:fired:<name>`` when
executed and ``rule:declared:<name>`` per run so ``tests/support/observability_report.py``
computes exact rule coverage and flags any ``NEVER FIRED`` rule.

Zero overhead when ``HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY`` is not enabled.
"""

from __future__ import annotations

from typing import Any, TypeVar

from hypothesis import event
from hypothesis.stateful import (
    INITIALIZE_RULE_MARKER,
    RULE_MARKER,
    RuleBasedStateMachine,
    _current_build_context,
)

_WRAPPED_FLAG = "_boptest_rule_fired_wrapped"
_INIT_FLAG = "_boptest_init_declared_wrapped"
_DECLARED_ATTR = "_boptest_declared_rule_names"

_T = TypeVar("_T", bound=type)


def _emit(label: str) -> None:
    """Emit a Hypothesis observability event iff an active build context exists."""
    if _current_build_context.value is not None:
        event(label)


def declare_regimes(*names: str) -> None:
    """Declare the named mathematical regimes a property test is expected to explore."""
    for name in names:
        _emit(f"regime:declared:{name}")


def mark_regime(name: str) -> None:
    """Record that a generated test case actually exercised named regime ``name``."""
    _emit(f"regime:seen:{name}")


def _rule_definitions(func: object):
    for marker in (RULE_MARKER, INITIALIZE_RULE_MARKER):
        rule_def = getattr(func, marker, None)
        if rule_def is not None and hasattr(rule_def, "function"):
            yield rule_def


def instrument_state_machine(cls: _T) -> _T:
    """Auto-emit ``rule:fired:<name>`` and ``rule:declared:<name>`` for every rule."""
    declared: list[str] = []
    seen: set[str] = set()
    for klass in cls.__mro__:
        for name, attr in vars(klass).items():
            if name in seen:
                continue
            wrapped_any = False
            for rule_def in _rule_definitions(attr):
                wrapped_any = True
                original = rule_def.function
                if getattr(original, _WRAPPED_FLAG, False):
                    continue

                def fired(self, *args, _orig=original, _rname=name, **kwargs):
                    _emit(f"rule:fired:{_rname}")
                    return _orig(self, *args, **kwargs)

                setattr(fired, _WRAPPED_FLAG, True)
                object.__setattr__(rule_def, "function", fired)
            if wrapped_any:
                seen.add(name)
                declared.append(name)

    setattr(cls, _DECLARED_ATTR, tuple(sorted(declared)))

    if not cls.__dict__.get(_INIT_FLAG, False):
        base_init = cls.__init__

        def _declaring_init(self, *args, **kwargs) -> None:
            base_init(self, *args, **kwargs)
            for rule_name in getattr(type(self), _DECLARED_ATTR, ()):
                _emit(f"rule:declared:{rule_name}")

        cls_any: Any = cls
        cls_any.__init__ = _declaring_init
        setattr(cls, _INIT_FLAG, True)

    return cls


class ObservableStateMachine(RuleBasedStateMachine):
    """``RuleBasedStateMachine`` subclass that attests which rules actually fired."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        instrument_state_machine(cls)
