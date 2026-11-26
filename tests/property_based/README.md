# Layer 2: Property-Based & Differential Testing (`tests/property_based/`)

## Plain-Language Rationale
Instead of checking two hard-coded numbers against a static CSV, property-based testing uses **mathematics to prove the mathematical behaviour of the code** across thousands of automatically generated inputs (`@given`):
- **Differential Testing (`@pytest.mark.differential`):** compares BOPTEST outputs against completely independent pure-Python/NumPy Golden Rulers in [`../ref/`](../ref/) (zero shared code, zero circular self-grading).
- **Exact Physical / Algebraic Laws:** exact SI conversion (`1 / 3,600,000`), incremental == one-shot additivity, time-weighted 15-min peak invariance to adaptive CVODE timestamp density, exact actuator total variation, periodic year-wrap continuity, and RNG isolation.
- **Regime Observability:** key properties declare mathematical regimes (`declare_regimes` / `mark_regime`) so `./tests/support/run_observability.sh` proves $q = |\text{seen} \cap U| / |U| = 1.000$.

## Markers & Commands

```bash
pytest -m property                         # All property-based tests
pytest -m differential                     # Only independent Golden Ruler differential checks
pytest -m "property and kpis"              # KPI_Calculator properties only
pytest -m "property and regression"        # Pinned bug regression proofs (PY-01..PY-11)
./tests/support/run_observability.sh tests/property_based/
```
