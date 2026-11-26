#!/usr/bin/env python3
"""Parallel full-repo / slice pytestmut runner for BOPTEST verification benchmarking.

Supports comparing legacy testing/ vs the new tests/ pyramid on identical target files and
exporting structured JSON summaries for SURVIVOR_TRIAGE.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_TARGETS: list[str] = [
    "kpis/kpi_calculator.py",
    "forecast/forecaster.py",
    "forecast/error_emulator.py",
    "data/data_manager.py",
    "data/find_days.py",
    "parsing/parser.py",
    "parsing/simulate.py",
    "testcase.py",
    "service/worker/worker.py",
    "service/worker/jobs/boptest_run_test/job.py",
    "service/provision/boptest_submit/boptest_submit.py",
    "bacnet/BopTestProxy.py",
    "examples/python/controllers/pid.py",
    "examples/python/controllers/pidTwoZones.py",
    "examples/python/controllers/sup.py",
    "examples/python/controllers/baseline.py",
]

DEFAULT_TESTS: list[str] = [
    "tests/static_invariants",
    "tests/property_based",
    "tests/state_machine",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run pytestmut over BOPTEST Python targets.")
    ap.add_argument("--paths", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--tests", nargs="+", default=DEFAULT_TESTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-per-file", type=int, default=0, help="0 = uncapped full-file sweep")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "mutation_summary.json")
    args = ap.parse_args()

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--mutate",
        f"--mutate-workers={args.workers}",
    ]
    for p in args.paths:
        cmd.append(f"--mutate-path={p}")
    if args.cap_per_file > 0:
        cmd.append(f"--mutate-max-per-file={args.cap_per_file}")
    cmd.extend(args.tests)

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    report_path = REPO_ROOT / ".pytestmut" / "report.json"
    summary: dict[str, object] = {"exit_code": proc.returncode, "paths": args.paths, "tests": args.tests}
    if report_path.exists():
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        summary["report_found"] = True
        summary["raw_keys"] = sorted(raw.keys())
    else:
        summary["report_found"] = False
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
