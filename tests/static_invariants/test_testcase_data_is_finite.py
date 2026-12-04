"""Every boundary-condition file packaged in a test case FMU must be complete and finite.

A blank or non-numeric field becomes NaN in ``Data_Manager`` and is then served by
``/forecast`` as ``NaN`` (Python interface) or ``null`` (REST interface) without any error.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRA_ROOTS = [
    Path(p) for p in os.environ.get("BOPTEST_EXTRA_TESTCASES", "").split(os.pathsep) if p
]
ALL_FMUS = sorted(
    {
        fmu.parents[1].name: fmu
        for root in [*reversed(EXTRA_ROOTS), REPO_ROOT / "testcases"]
        for fmu in root.glob("*/models/wrapped.fmu")
    }.values()
)

pytestmark = [pytest.mark.static_invariant, pytest.mark.data]


def _resource_tables(fmu: Path) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(fmu) as archive:
        names = [n for n in archive.namelist() if n.startswith("resources/") and n.endswith(".csv")]
        return {n: pd.read_csv(io.BytesIO(archive.read(n)), comment="#") for n in names}


@pytest.mark.parametrize(
    "fmu",
    [
        pytest.param(
            p,
            id=p.parents[1].name,
            marks=(
                pytest.mark.xfail(
                    strict=True,
                    reason=(
                        "Known upstream data defect (F-14): multizone_office_simple_hydronic "
                        "resources/occupancy.csv contains 94 NaN rows in Occupancy[nZ] and Occupancy[sZ]."
                    ),
                )
                if p.parents[1].name == "multizone_office_simple_hydronic"
                else ()
            ),
        )
        for p in ALL_FMUS
    ],
)
def test_packaged_boundary_data_has_no_missing_or_non_finite_value(fmu: Path) -> None:
    tables = _resource_tables(fmu)
    assert tables, "the FMU packages no boundary-condition data"
    defects = {}
    for name, table in tables.items():
        numeric = table.apply(pd.to_numeric, errors="coerce")
        bad = ~np.isfinite(numeric.to_numpy(dtype=float))
        if bad.any():
            defects[name] = {
                str(column): int(count)
                for column, count in zip(table.columns, bad.sum(axis=0), strict=True)
                if count
            }
    assert defects == {}, f"missing or non-finite values per file and column: {defects}"


@pytest.mark.parametrize("fmu", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_packaged_boundary_data_has_a_non_decreasing_time_column(fmu: Path) -> None:
    for name, table in _resource_tables(fmu).items():
        assert "time" in table.columns, f"{name} has no time column"
        steps = np.diff(table["time"].to_numpy(dtype=float))
        assert steps.size > 0, f"{name} holds a single row"
        # Repeated time stamps are legitimate (event rows of the generating simulation).
        assert (steps >= 0).all(), f"{name}: time decreases"
        assert steps.max() > 0, f"{name}: time never advances"
