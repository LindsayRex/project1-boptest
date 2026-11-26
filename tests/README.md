# BOPTEST Verification Pyramid (`tests/`)

This directory contains an independent, layered verification suite for `ibpsa/project1-boptest`, kept strictly separate from the legacy snapshot regression suite in [`testing/`](../testing/README.md).

## Why a Separate Verification Pyramid?

BOPTEST's legacy `testing/` suite executes baseline (`activate=0`) scenarios and compares outputs against self-recorded CSV/JSON snapshots. While useful for catching accidental baseline drift, snapshot-only tests suffer from two structural blind spots:

1. **Zero independent oracle (circularity):** If the KPI calculator or model has a defect on day 1, the snapshot records the buggy output as "reference truth."
2. **Baseline blindness (`activate=0`):** Overwrite-wiring bugs (such as `bestest_air`'s `Thermostat_T.mo:109` bypassing `oveTSetCoo.y`) are invisible when `activate=0` because the internal schedule and the overwrite output carry the same value.

This `tests/` tree fixes both gaps using six delineated, composable verification layers — each in its own folder with its own `README.md`:

| Folder | Verification Discipline | What It Proves | Typical Runtime |
|---|---|---|---|
| [`ref/`](ref/README.md) | **Independent Golden Rulers** | Pure-Python/NumPy mathematical reference implementations (zero BOPTEST imports; never mutated). | Library only |
| [`static_invariants/`](static_invariants/README.md) | **Static FMI Graph & Code Invariants** | Mechanically checks every compiled `wrapped.fmu` (`modelDescription.xml`) for pre-overwrite bypasses, dead overwrites, invalid bounds, and KPI wiring; audits legacy `testing/` coverage. | `< 5 s` |
| [`property_based/`](property_based/README.md) | **Hypothesis Property-Based Testing** | Randomized mathematical & contract laws across 100% of BOPTEST's Python surface (`kpis`, `forecast`, `data`, `parsing`, `testcase`, `service`, `bacnet`, `examples`). | `5–30 s` |
| [`state_machine/`](state_machine/README.md) | **Stateful Model Checking (`RuleBasedStateMachine`)** | Arbitrary multi-step API call sequences (`initialize`, `set_step`, `set_scenario`, `advance`, `get_kpis`, `get_results`, `get_forecast`, worker/BACnet sessions) verifying invariants hold after every transition. | `10–60 s` |
| [`fmu_behavioral/`](fmu_behavioral/README.md) | **Dynamic PyFMI Physical-Law Fuzzing** | Runs every compiled `wrapped.fmu` in PyFMI to verify baseline-replay equivalence (`activate=0` vs replaying baseline with `activate=1`), directional heating/cooling actuation monotonicity, power non-negativity, and step-size consistency. | `2–15 min` (parallel) |
| [`mutation/`](mutation/README.md) | **Mutation Testing (`pytestmut`)** | Plants single-line defects across BOPTEST's Python codebase and measures mutant-kill rate — comparing **legacy `testing/` alone** vs **this `tests/` pyramid**. | `10–30 min` (32+ cores) |

## Quick Start

Install optional verification dependencies (never required for runtime BOPTEST deployment):

```bash
pip install pytest hypothesis pytest-xdist ruff
```

Run fast zero-FMU layers locally (`< 30 s`):

```bash
pytest tests/static_invariants tests/property_based tests/state_machine
```

Run dynamic PyFMI physical-law tests (inside a PyFMI-enabled Python environment):

```bash
pytest -m fmu tests/fmu_behavioral -n auto
```

Run with deeper Hypothesis fuzzing budgets (`dev`, `ci`, or `runpod` profiles):

```bash
HYPOTHESIS_PROFILE=ci pytest tests/property_based tests/state_machine
HYPOTHESIS_PROFILE=runpod pytest tests/property_based tests/state_machine -n auto
```

See [`mutation/README.md`](mutation/README.md) for running `pytestmut` mutation benchmarks and reviewing the survivor triage ledger.
