# Layer 4: Live FMU Closed-Loop Physics (`tests/fmu_behavioral/`)

## Plain-Language Rationale
Static XML checks prove signals are wired; live closed-loop PyFMI tests prove the **compiled C binaries inside `wrapped.fmu` obey physical laws**:
- `test_actuator_monotonicity.py`: lowering `bestest_air`'s cooling setpoint `con_oveTSetCoo_u` during unoccupied pre-cooling hours engages cooling rather than firing gas heating (`BOP-FMU-01`), and raising thermal overrides warms `>=` lowering them across all 12 compiled FMUs (zero skips).
- `test_baseline_replay_equiv.py`: cold re-initialization with `activate=0` reproduces bit-identical finite KPIs across all 12 compiled FMUs.
- `test_energy_and_bounds.py`: all KPI power outputs remain non-negative (`>= -1e-6 W`) and finite under active midpoint overrides across all 12 compiled FMUs.
- `test_step_size_invariance.py`: baseline (`activate=0`) energy, emissions, and thermal discomfort remain consistent across `300 s`, `900 s`, and `3600 s` control steps.

## Markers & Commands

```bash
# Inside pyfmi3 Conda environment or BOPTEST worker Docker container:
pytest -m fmu_behavioral
pytest -m "fmu_behavioral and regression"   # Fast bestest_air BOP-FMU-01 proof (<10 s)
pytest -m "fmu_behavioral and slow"         # Full 12-FMU sweep (zero skips)
```

> Auto-skips cleanly when `pyfmi` is not installed (`pytest -m "not pyfmi"`).
