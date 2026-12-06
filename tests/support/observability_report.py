#!/usr/bin/env python3
"""Hypothesis Observability Census & Vacuous-Contract Detector for BOPTEST.

Reads per-case JSONL emitted by pytest under ``HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY=1``
(``.hypothesis/observed/*_testcases.jsonl``) and attests whether the property and
state-machine suites genuinely exercised their mathematical domains:

1. **Vacuous-contract detector:** flags properties with 0 completed cases or
   ``gave_up_generate / cases_generate > 0.5`` (shrink/target-phase give-ups are normal).
2. **Stateful RULE COVERAGE:** compares ``rule:declared:<name>`` vs ``rule:fired:<name>``
   emitted by ``ObservableStateMachine`` and flags any ``NEVER FIRED`` rule.
3. **REGIME COVERAGE:** compares ``regime:declared:<r>`` vs ``regime:seen:<r>`` and
   computes ``q = |seen ∩ U| / |U|``, flagging any unseen declared regime.

Usage:
    ./tests/support/run_observability.sh
    python tests/support/observability_report.py --strict
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VACUOUS_GAVE_UP_SHARE = 0.5
GENERATE = "generate"
_PHASE_RE = re.compile(r"^during (\w+) phase")
_MACHINE_RE = re.compile(r"^state = (\w+)\(")
_INTERNAL_EVENT_PREFIXES = ("Retried draw from ", "Aborted test because ")
_LABEL_SEP = re.compile(r"[=:]")
_REGIME_DECLARED = "regime:declared:"
_REGIME_SEEN = "regime:seen:"
_RULE_DECLARED = "rule:declared:"
_RULE_FIRED = "rule:fired:"

DEFAULT_GLOB = ".hypothesis/observed/*_testcases.jsonl"
DEFAULT_TEXT_OUT = Path("outputs/hypothesis-obs.txt")
DEFAULT_JSON_OUT = Path("outputs/hypothesis-obs.json")


class ObservabilityInputError(RuntimeError):
    """Raised when Hypothesis observability JSONL input is missing or malformed."""


@dataclass(frozen=True)
class PropertySummary:
    """Structured per-property observability census summary."""

    test_id: str
    cases: int
    passed: int
    failed: int
    gave_up: int
    cases_generate: int
    gave_up_generate: int
    never_fired: int
    vacuous: bool
    regimes_declared: list[str]
    regimes_seen: list[str]
    regimes_unseen: list[str]
    never_fired_rules: list[str] = field(default_factory=list)
    q: float | None = None

    @property
    def status(self) -> str:
        if self.vacuous:
            return "vacuous"
        if self.never_fired > 0:
            return "never_fired"
        if self.regimes_unseen:
            return "unseen_regime"
        return "ok"


def load_testcases(glob_pat: str) -> list[dict[str, Any]]:
    """Load all ``type == 'test_case'`` JSONL records matching ``glob_pat``."""
    files = sorted(glob.glob(glob_pat))
    if not files:
        raise ObservabilityInputError(
            f"no observability files matched {glob_pat!r} — run pytest with "
            "HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY=1 first"
        )
    rows: list[dict[str, Any]] = []
    for path_str in files:
        with Path(path_str).open(encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("type") == "test_case":
                    rows.append(obj)
    if not rows:
        raise ObservabilityInputError(f"no test_case records found in {files}")
    return rows


def _phase(case: dict[str, Any]) -> str:
    how = case.get("how_generated")
    if not isinstance(how, str) or not how:
        raise ObservabilityInputError(
            f"observed record has no how_generated (property={case.get('property')!r})"
        )
    match = _PHASE_RE.match(how)
    return match.group(1) if match else how


def _group_by_test(
    rows: list[dict[str, Any]], prop_filter: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[tuple[str, float | None], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        prop = str(row.get("property", "?"))
        if "::" in prop:
            buckets[(prop, None)].append(row)
            continue
        if "run_start" not in row:
            raise ObservabilityInputError(f"bare property {prop!r} has no run_start")
        buckets[(prop, float(row["run_start"]))].append(row)

    def _machine_of(cases: list[dict[str, Any]]) -> str | None:
        match = _MACHINE_RE.match(str(cases[0].get("representation") or ""))
        return match.group(1) if match else None

    labelled: dict[tuple[str, float | None], str] = {}
    for key, cases in buckets.items():
        prop, run_start = key
        machine = _machine_of(cases) if run_start is not None else None
        labelled[key] = f"{prop}[{machine}]" if machine else prop

    by_label: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    for key, label in labelled.items():
        by_label[label].append(key)

    out: dict[str, list[dict[str, Any]]] = {}
    for label, keys in by_label.items():
        keys.sort(key=lambda item: (item[1] is None, item[1] or 0.0))
        for idx, key in enumerate(keys, start=1):
            name = label if len(keys) == 1 else f"{label}#{idx}"
            if prop_filter and prop_filter not in name:
                continue
            out[name] = buckets[key]
    return out


def _event_family(label: str, payload: object) -> tuple[str, str]:
    match = _LABEL_SEP.search(label)
    family, rest = (label[: match.start()], label[match.end() :]) if match else (label, "")
    pay = str(payload) if payload not in ("", None) else ""
    value = f"{rest}|{pay}" if rest and pay else (rest or pay)
    return family, value


def _regime_tally(cases: list[dict[str, Any]]) -> tuple[list[str], Counter[str], list[str]]:
    declared: set[str] = set()
    seen: Counter[str] = Counter()
    for case in cases:
        for raw_key in case.get("features") or {}:
            label = str(raw_key).removeprefix("event:")
            if label.startswith(_REGIME_DECLARED):
                declared.add(label[len(_REGIME_DECLARED) :])
            elif label.startswith(_REGIME_SEEN):
                seen[label[len(_REGIME_SEEN) :]] += 1
    return sorted(declared), seen, sorted(r for r in declared if not seen[r])


def _rule_tally(cases: list[dict[str, Any]]) -> tuple[list[str], Counter[str], list[str]]:
    declared: set[str] = set()
    fired: Counter[str] = Counter()
    for case in cases:
        for raw_key in case.get("features") or {}:
            label = str(raw_key).removeprefix("event:")
            if label.startswith(_RULE_DECLARED):
                declared.add(label[len(_RULE_DECLARED) :])
            elif label.startswith(_RULE_FIRED):
                fired[label[len(_RULE_FIRED) :]] += 1
    return sorted(declared), fired, sorted(r for r in declared if not fired[r])


def _fmt_stats(vals: list[float]) -> str:
    if not vals:
        return "-"
    return (
        f"min={min(vals):.4g} mean={statistics.fmean(vals):.4g} max={max(vals):.4g} n={len(vals)}"
    )


def summarize(
    rows: list[dict[str, Any]],
    prop_filter: str | None = None,
    max_gave_up_share: float = VACUOUS_GAVE_UP_SHARE,
) -> list[PropertySummary]:
    by_prop = _group_by_test(rows, prop_filter)
    if not by_prop:
        raise ObservabilityInputError("no test_case observations matched the filter")

    summaries: list[PropertySummary] = []
    for prop in sorted(by_prop):
        cases = by_prop[prop]
        status_counts: Counter[str] = Counter(str(c.get("status", "")) for c in cases)
        generated = [c for c in cases if _phase(c) == GENERATE]
        gave_up_generate = sum(1 for c in generated if c.get("status") == "gave_up")
        passed = status_counts.get("passed", 0)
        failed = status_counts.get("failed", 0)
        gave_up = status_counts.get("gave_up", 0)
        completed = passed + failed

        _decl_rules, _fired_rules, never_fired_rules = _rule_tally(cases)
        regimes, _seen_counts, unseen_regimes = _regime_tally(cases)
        vacuous = completed == 0 or (
            len(generated) > 0 and gave_up_generate > max_gave_up_share * len(generated)
        )
        summaries.append(
            PropertySummary(
                test_id=prop,
                cases=len(cases),
                passed=passed,
                failed=failed,
                gave_up=gave_up,
                cases_generate=len(generated),
                gave_up_generate=gave_up_generate,
                never_fired=len(never_fired_rules),
                never_fired_rules=never_fired_rules,
                vacuous=vacuous,
                regimes_declared=regimes,
                regimes_seen=[r for r in regimes if r not in unseen_regimes],
                regimes_unseen=unseen_regimes,
                q=(len(regimes) - len(unseen_regimes)) / len(regimes) if regimes else None,
            )
        )
    return summaries


def render_report(
    rows: list[dict[str, Any]],
    prop_filter: str | None = None,
    max_gave_up_share: float = VACUOUS_GAVE_UP_SHARE,
) -> tuple[str, list[PropertySummary]]:
    by_prop = _group_by_test(rows, prop_filter)
    summaries = summarize(rows, prop_filter=prop_filter, max_gave_up_share=max_gave_up_share)
    lines: list[str] = []

    for prop in sorted(by_prop):
        cases = by_prop[prop]
        status_counts: Counter[str] = Counter(str(c.get("status", "")) for c in cases)
        phase_counts: Counter[str] = Counter(_phase(c) for c in cases)
        gave_up_by_phase: Counter[str] = Counter(
            _phase(c) for c in cases if c.get("status") == "gave_up"
        )
        events: dict[str, Counter[str]] = defaultdict(Counter)
        declared_rules, fired_rules, never_fired = _rule_tally(cases)
        exec_ms: list[float] = []

        for case in cases:
            for raw_k, raw_v in (case.get("features") or {}).items():
                key = str(raw_k)
                label = key.removeprefix("event:")
                if label.startswith((_RULE_DECLARED, _RULE_FIRED, _REGIME_DECLARED, _REGIME_SEEN)):
                    continue
                if label.startswith(_INTERNAL_EVENT_PREFIXES):
                    continue
                family, value = _event_family(label, raw_v)
                events[family][value] += 1
            t_exec = (case.get("timing") or {}).get("execute:test")
            if isinstance(t_exec, int | float):
                exec_ms.append(float(t_exec) * 1000.0)

        lines.append("=" * 78)
        lines.append(prop)
        lines.append("-" * 78)
        st_str = "  ".join(f"{k}={n}" for k, n in status_counts.most_common())
        lines.append(f"  cases: {len(cases)}   status: {st_str}")
        lines.append("  phases: " + ", ".join(f"{k}={n}" for k, n in phase_counts.most_common()))
        if exec_ms:
            lines.append(f"  execute(ms): {_fmt_stats(exec_ms)}")
        gave_gen = gave_up_by_phase.get(GENERATE, 0)
        if gave_gen:
            lines.append(
                f"  WARNING: {gave_gen} gave_up in generate phase (filter/assume too aggressive)"
            )
        for family, payloads in sorted(events.items()):
            dist = ", ".join(f"{k or '-'}x{n}" for k, n in payloads.most_common(8))
            lines.append(f"  event[{family}]: {dist}")
        if declared_rules:
            fired_n = len(declared_rules) - len(never_fired)
            lines.append(
                f"  rule coverage: {fired_n}/{len(declared_rules)} rules fired ({len(cases)} cases)"
            )
            for rname, count in sorted(fired_rules.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"    rule[{rname}]: fired in {count} cases")
            if never_fired:
                lines.append(
                    f"  WARNING NEVER FIRED ({len(never_fired)}): {', '.join(never_fired)}"
                )

    lines.append("")
    lines.append("=" * 78)
    lines.append("REGIME COVERAGE  (q = |seen ∩ U| / |U|)")
    lines.append("-" * 78)
    for prop in sorted(by_prop):
        declared, seen_counts, unseen = _regime_tally(by_prop[prop])
        if not declared:
            continue
        hit = len(declared) - len(unseen)
        lines.append(f"{prop}: q = {hit}/{len(declared)} = {hit / len(declared):.3f}")
        for r in declared:
            lines.append(f"  regime[{r}]: seen in {seen_counts[r]} cases")
        if unseen:
            lines.append(f"  WARNING REGIME UNSEEN: {', '.join(unseen)}")

    findings = [s for s in summaries if s.status != "ok"]
    total_cases = sum(s.cases for s in summaries)
    total_passed = sum(s.passed for s in summaries)
    total_gave_up_gen = sum(s.gave_up_generate for s in summaries)
    declared_q = [s.q for s in summaries if s.q is not None]
    q_str = (
        f", regime_universes={len(declared_q)} (min_q={min(declared_q):.3f})" if declared_q else ""
    )

    lines.append("")
    lines.append("=" * 78)
    if findings:
        lines.append(
            f"CENSUS FAILED: {len(findings)} finding(s) across {len(summaries)} properties "
            f"(cases={total_cases}, passed={total_passed}, gave_up_generate={total_gave_up_gen}{q_str})."
        )
        for item in findings:
            lines.append(
                f"  - {item.test_id}: status={item.status} never_fired={item.never_fired_rules} "
                f"unseen={item.regimes_unseen}"
            )
    else:
        lines.append(
            f"CENSUS PASSED: {len(summaries)} properties, cases={total_cases}, "
            f"passed={total_passed}, gave_up_generate={total_gave_up_gen}{q_str}."
        )
    return "\n".join(lines) + "\n", summaries


def build_json_payload(summaries: Sequence[PropertySummary]) -> dict[str, Any]:
    findings = [s for s in summaries if s.status != "ok"]
    declared_q = [s.q for s in summaries if s.q is not None]
    return {
        "schema": 1,
        "passed": len(findings) == 0,
        "totals": {
            "properties": len(summaries),
            "cases": sum(s.cases for s in summaries),
            "passed": sum(s.passed for s in summaries),
            "failed": sum(s.failed for s in summaries),
            "gave_up": sum(s.gave_up for s in summaries),
            "cases_generate": sum(s.cases_generate for s in summaries),
            "gave_up_generate": sum(s.gave_up_generate for s in summaries),
            "vacuous": sum(1 for s in summaries if s.vacuous),
            "never_fired_properties": sum(1 for s in summaries if s.never_fired > 0),
            "unseen_regime_properties": sum(1 for s in summaries if s.regimes_unseen),
            "regime_universes": len(declared_q),
            "min_q": min(declared_q) if declared_q else None,
        },
        "properties": [{**asdict(s), "status": s.status} for s in summaries],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Roll up Hypothesis Observability JSONL into text + JSON census reports."
    )
    parser.add_argument("--glob", default=DEFAULT_GLOB)
    parser.add_argument("--property", default=None)
    parser.add_argument("--max-gave-up-share", type=float, default=VACUOUS_GAVE_UP_SHARE)
    parser.add_argument("--strict", dest="strict", action="store_true", default=True)
    parser.add_argument("--no-strict", dest="strict", action="store_false")
    parser.add_argument("--text-out", type=Path, default=DEFAULT_TEXT_OUT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    try:
        rows = load_testcases(args.glob)
        text, summaries = render_report(
            rows, prop_filter=args.property, max_gave_up_share=args.max_gave_up_share
        )
    except ObservabilityInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = build_json_payload(summaries)
    if not args.no_write:
        args.text_out.parent.mkdir(parents=True, exist_ok=True)
        args.text_out.write_text(text, encoding="utf-8")
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    sys.stdout.write(text)
    if args.strict and not payload["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
