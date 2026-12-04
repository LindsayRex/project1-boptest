# Layer 4: Live FMU Closed-Loop Physics (`tests/fmu_behavioral/`)

## Plain-Language Rationale
Static XML checks prove signals are wired; live closed-loop PyFMI tests prove the **compiled C binaries inside `wrapped.fmu` obey physical laws**:
- `test_actuator_monotonicity.py`: lowering `bestest_air`'s cooling setpoint `con_oveTSetCoo_u` during unoccupied pre-cooling hours engages cooling rather than firing gas heating (`BOP-FMU-01`), and raising thermal overrides warms `>=` lowering them across all 12 compiled FMUs (zero skips).
- `test_bestest_air_override_acceptance.py`: 24-hour closed-loop acceptance proofs for `bestest_air` (`BOP-FMU-01` + `F-02`: zero gas heating below 24 °C with low heating setpoint, heating-priority resolution for crossed setpoints, zero simultaneous heating/cooling on equal/crossed setpoints, step length, and bound clipping).
- `test_overrides_reach_the_model.py`: negative-control-verified check that every declared `_u` value (non-midpoint fraction `0.4`) and `_activate` flag arrives unchanged inside all 12 compiled FMUs and releases cleanly when deactivated.
- `test_baseline_replay_equiv.py`: cold re-initialization with `activate=0` reproduces consistent finite KPIs (`rel_tol=1e-6`, `abs_tol=1e-9`) across all 12 compiled FMUs.
- `test_energy_and_bounds.py`: all KPI power outputs remain non-negative (`>= -1e-3 W`) and finite under active midpoint overrides across all 12 compiled FMUs.
- `test_step_size_invariance.py`: `bestest_air` baseline (`activate=0`) energy, emissions, and thermal discomfort remain consistent (`rel_tol=2e-2`) across `300 s`, `900 s`, and `3600 s` control steps.
- `test_inrange_overrides_stay_physical.py`: subprocess-isolated strict `xfail` pins for four pre-existing upstream Modelica override defects (`F-04`, `F-05`, `F-17`, `F-18`) discovered across `twozone_apartment_hydronic`, `multizone_office_simple_hydronic`, and `multizone_residential_hydronic`.

Spawn-coupled FMUs (`multizone_office_complex_air`) execute in isolated child interpreters via `_isolation.py` so the full directory runs cleanly in a single pytest session without GC segfaults.

## Markers & Commands

```bash
# Inside pyfmi3 Conda environment or BOPTEST worker Docker container:
pytest -m fmu_behavioral
pytest -m "fmu_behavioral and regression"   # Fast bestest_air BOP-FMU-01 proof (<10 s)
pytest -m "fmu_behavioral and slow"         # Full 12-FMU sweep (zero skips)
```

> Auto-skips cleanly when `pyfmi` is not installed (`pytest -m "not pyfmi"`).
