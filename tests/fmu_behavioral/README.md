# `tests/fmu_behavioral/` — Dynamic PyFMI Physical-Law & Actuator Fuzzing

## Purpose & Rationale

Static FMI XML inspection catches structural wiring bypasses, but compiled Modelica models can still hide **runtime behavioral defects** (inverted signs, dead actuators, hysteresis lockups, unit scaling errors, negative power readings, or CVODE instability under step-size changes).

Legacy BOPTEST `testing/` runs baseline (`activate=0`) scenarios and checks snapshots. This suite dynamically executes **every compiled `testcases/*/models/wrapped.fmu`** inside PyFMI under active external control (`activate=1`) and verifies four universal physical laws:

1. **[`test_baseline_replay_equiv.py`](test_baseline_replay_equiv.py):**
   Records every baseline control trajectory (`activate=0`) over a window, then replays those exact recorded values with `activate=1`. The resulting trajectories and KPIs MUST match baseline — catching any silent sign flip, unit error, or broken overwrite block.
2. **[`test_actuator_monotonicity.py`](test_actuator_monotonicity.py):**
   Verifies directional physical actuation across occupied and unoccupied periods. Includes the canonical **`bestest_air` pre-cooling witness** (lowering `con_oveTSetCoo_u` below zone temperature before 8:00 AM MUST engage cooling `fcu_reaPCoo_y > 0` and MUST NOT fire gas heating `fcu_reaPHea_y` — directly reproducing `Thermostat_T.mo:109`!).
3. **[`test_energy_and_bounds.py`](test_energy_and_bounds.py):**
   Verifies non-negative thermal/electric power (`P >= 0`), finite temperatures (`220 K < T < 360 K`), non-negative CO₂, and CVODE stability across boundary/adversarial control steps.
4. **[`test_step_size_invariance.py`](test_step_size_invariance.py):**
   Verifies baseline KPIs remain consistent across control communication steps (`300 s`, `900 s`, `3600 s`).

## How to Run

Requires a Python environment with `pyfmi` (e.g., BOPTEST worker container or RunPod `pyfmi3` env):

```bash
pytest -m fmu tests/fmu_behavioral -n auto -v
```
