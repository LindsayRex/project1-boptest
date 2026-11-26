# `tests/property_based/` — Hypothesis Mathematical & Contract Property Tests

## Purpose & Rationale

Example-based unit tests only check the handful of inputs a developer happened to think of. Property-based testing with [Hypothesis](https://hypothesis.readthedocs.io/) generates hundreds to thousands of randomized, adversarial, and boundary inputs and shrinks any failure to a minimal reproducible counterexample.

Every mathematical property here is checked against the independent Golden Rulers in [`tests/ref/`](../ref/README.md) — covering **100% of BOPTEST's non-test Python surface**:

| Module | BOPTEST Target(s) | Key Invariants & Bugs Caught |
|---|---|---|
| [`test_kpi_properties.py`](test_kpi_properties.py) | `kpis/kpi_calculator.py` | Incremental `/kpi` calls MUST equal one-shot calls (`ener/cost/emis/atvl_dict_by_source` kills quadratic `PY-01`); CVODE non-uniform timestamp insertion invariance (kills unweighted `resample('15T').mean()` `PY-02` & `np.gradient` div-by-zero `PY-04`); multi-source peak attribution completeness (kills loop-variable leak `PY-03`); exact `1/3.6e6` SI scaling (kills `PY-10`); load-factor zero-power safety. |
| [`test_forecaster_properties.py`](test_forecaster_properties.py) | `forecast/forecaster.py`, `forecast/error_emulator.py` | First-call & hour-roll `update_error` firing (kills `PY-05`); zero global `np.random` RNG state pollution (kills `PY-06`); deterministic seed reproducibility; solar `[0.2x, 2x]` clipping & `mean_filter` odd-window contracts. |
| [`test_data_manager_properties.py`](test_data_manager_properties.py) | `data/data_manager.py`, `data/find_days.py`, `data/data_generator.py` | Periodic year-wrap continuity across `31_536_000 s`; linear vs forward-fill parity vs `tests/ref/data_oracles.py`; `find_days` NumPy 2 compatibility (kills `np.trapz` `PY-07`). |
| [`test_parser_properties.py`](test_parser_properties.py) | `parsing/parser.py`, `parsing/simulate.py` | Clean Modelica variable name sanitization, wrapper signal formatting, and `simulate.py` `==` vs `is` string-literal comparison (kills `PY-09`). |
| [`test_service_and_bacnet.py`](test_service_and_bacnet.py) | `service/worker/worker.py`, `service/worker/jobs/boptest_run_test/job.py`, `service/provision/`, `bacnet/BopTestProxy.py`, `bacnet/create_ttl.py` | Kubernetes error handling (kills missing `botocore` `PY-08`); `final_time=0` preservation in `Job.initialize`; inline vs S3 payload threshold; BACnet exact `'advance'` match (kills substring `'advance'` bug) and unknown-unit resilience. |
| [`test_examples_and_scripts.py`](test_examples_and_scripts.py) | `examples/python/`, `baselines/`, `testcases/*/models/*.py` | Controller arithmetic & bounds invariants (`pid.py`, `pidTwoZones.py`, `sup.py`, `baseline.py`, `custom_kpi_calculator.py`) + syntax/import hygiene across all helper scripts. |

## How to Run

```bash
# Local dev profile (50 examples/property, ~5 s)
pytest tests/property_based -v

# CI / RunPod heavy fuzzing profiles (200 / 1000 examples/property)
HYPOTHESIS_PROFILE=ci pytest tests/property_based -n auto
HYPOTHESIS_PROFILE=runpod pytest tests/property_based -n auto
```
