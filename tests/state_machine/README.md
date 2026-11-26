# `tests/state_machine/` — Hypothesis Stateful Model Checking (`RuleBasedStateMachine`)

## Purpose & Rationale

Real HVAC controllers interact with BOPTEST over **hundreds to thousands of stateful API calls** in arbitrary orders: `initialize` → `set_step` → `set_scenario` → `advance` (with valid, out-of-bounds, released, or `NaN`/`Inf` inputs) → mid-run `get_kpis` → `get_results` → `get_forecast` → re-`initialize`.

Unit tests that call one method in isolation miss **cross-call state corruption** (e.g., `PY-01` only triggers when `get_kpis()` is called *multiple times* interleaved with `advance()`, and `PY-05` only triggers across consecutive `get_forecast()` calls!).

This suite uses Hypothesis [`RuleBasedStateMachine`](https://hypothesis.readthedocs.io/en/latest/stateful.html) to generate arbitrary sequences of API transitions and verify **model-to-implementation invariants after every single transition**, automatically shrinking any failure to the shortest sequence of API calls that breaks BOPTEST.

## State Machines

* **[`test_kpi_incremental_fsm.py`](test_kpi_incremental_fsm.py):** Interleaves arbitrary simulation time-step appends (including duplicate CVODE event timestamps), mid-run `get_energy`/`get_cost`/`get_emissions`/`get_thermal_discomfort`/`get_iaq_discomfort`/`get_actuator_travel` calls, and `initialize()` resets — checking every scalar AND `*_dict_by_source` against `tests/ref/kpi_oracles.py` after every transition.
* **[`test_testcase_lifecycle_fsm.py`](test_testcase_lifecycle_fsm.py):** Exercises `TestCase` (backed by a fast deterministic mock FMU) across arbitrary interleavings of `initialize`, `set_step`, `set_scenario`, `advance` (including `NaN`/`Inf`/out-of-bounds/invalid keys), `get_results` (including out-of-range/inverted windows & duplicate timestamps), and `get_kpis` — enforcing fail-closed HTTP 400 vs 200 invariants and zero `NaN` leakage to the FMU.
* **[`test_worker_and_bacnet_fsm.py`](test_worker_and_bacnet_fsm.py):** Stateful fuzzing of `service/worker` `Job` message dispatch (`initialize`, `set_scenario`, `get_results` inline vs S3 offload, idle timeout) and `bacnet/BopTestProxy` priority-array write/release/advance transitions.

## How to Run

```bash
pytest tests/state_machine -v
HYPOTHESIS_PROFILE=runpod pytest tests/state_machine -n auto
```
