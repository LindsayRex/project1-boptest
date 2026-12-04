"""Subprocess isolation helper for Spawn-of-EnergyPlus FMUs (prevents F-20 GC segfaults).

Destroying a second instance of a Spawn-coupled co-simulation FMU (such as
``multizone_office_complex_air``) inside the same Python process can trigger a
segmentation fault during interpreter GC. Running those test cases in a child
interpreter that terminates via ``os._exit(0)`` after passing guarantees that
the entire ``tests/fmu_behavioral/`` suite runs cleanly in one pytest session.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SPAWN_ISOLATED_CASES: frozenset[str] = frozenset({"multizone_office_complex_air"})
REPO_ROOT = Path(__file__).resolve().parents[2]


def run_fmu_test_in_subprocess(
    module_import: str, fn_name: str, fmu_path: Path, timeout_s: float = 300.0
) -> bool:
    """If ``fmu_path`` needs process isolation and we are in the parent process,
    execute ``module_import:fn_name(fmu_path)`` in a clean subprocess and return True.

    Returns False when the caller should execute the test directly in-process.
    """
    case_name = fmu_path.parents[1].name
    if case_name not in SPAWN_ISOLATED_CASES or os.environ.get("BOPTEST_IN_SUBPROC") == "1":
        return False

    runner = textwrap.dedent(
        """
        import importlib, os, sys
        from pathlib import Path

        repo, mod_name, fn_name, fmu_str = sys.argv[1:5]
        sys.path.insert(0, repo)
        mod = importlib.import_module(mod_name)
        getattr(mod, fn_name)(Path(fmu_str))
        os._exit(0)
        """
    )
    env = dict(os.environ)
    env["BOPTEST_IN_SUBPROC"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", runner, str(REPO_ROOT), module_import, fn_name, str(fmu_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated subprocess for {case_name} ({module_import}:{fn_name}) failed "
            f"with exit code {proc.returncode}:\nSTDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
    return True
