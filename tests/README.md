# BOPTEST Scientific Verification Pyramid (`tests/`)

> **Why this folder exists alongside `testing/`:**
> Legacy `testing/` is intentionally left **untouched** so before-vs-after verification strength can be measured objectively against upstream references. Note that fixing the 15-minute peak-demand formula (`PY-02`/`F-06`), fixing the stale forecast-error cache (`F-13`), and fixing the off-by-one moving average in `examples/python/custom_kpi/custom_kpis_example.py` (`F-07`) intentionally shift those specific legacy CSV references relative to upstream (while all non-peak KPI checks and the `low` seeded uncertain-forecast stream match upstream bit-for-bit).
>
> `tests/` introduces a modular, mathematically rigorous verification pyramid — **mathematics proving the mathematical behaviour of the code** — with switchable pytest markers, independent reference oracles, Hypothesis observability census reporting, Google-method diff-local mutation testing, and holistic Allure reporting.

For the full engineering philosophy (including *"Failure in the Seams"*, why green ≠ tested, and how mathematical oracles + observability + mutation close every blind spot), read **[`tests/docs/VERIFICATION_METHODOLOGY.md`](docs/VERIFICATION_METHODOLOGY.md)** and the **[Google Mutation Testing Reference Summary](docs/references/google_mutation_testing_summary.md)**.

---

## 1. Folder Structure (Strictly Delineated by Verification Paradigm)

```text
tests/
├── README.md                              # This guide (quick start, markers, observability, Allure)
├── conftest.py                            # Hypothesis profiles (dev/ci/runpod), pyfmi auto-skip, Allure env hook
├── requirements-dev.txt                   # Grouped pip dependencies (mirrors pyproject.toml)
├── docs/
│   ├── VERIFICATION_METHODOLOGY.md        # "Failure in the Seams", math oracles, observability, Allure guide
│   └── references/
│       └── google_mutation_testing_summary.md  # Petrovic & Ivankovic (2018) / Petrovic et al. (2021) summary
├── support/
│   ├── allure_helpers.py                  # Graceful @epic/@feature/@story/@severity decorators & attachments
│   ├── stateful_observability.py          # ObservableStateMachine (auto-emits rule:declared / rule:fired)
│   ├── observability_report.py            # Hypothesis Observability Census & vacuous-contract detector
│   └── run_observability.sh               # One-command serial capture + census + optional coverage & Allure
├── ref/                                   # Layer 0: Independent pure-Python/NumPy Golden Ruler oracles
├── static_invariants/                     # Layer 1: Sub-second XML/AST audits of all 12 compiled FMUs & legacy tests
├── property_based/                        # Layer 2: Hypothesis @given invariants & differential oracle checks
├── state_machine/                         # Layer 3: ObservableStateMachine API/KPI/Worker/BACnet lifecycle proofs
├── fmu_behavioral/                        # Layer 4: Live PyFMI closed-loop physics & baseline replay checks
└── mutation/                              # Layer 5: pytestmut Google diff-local & full-audit harness + triage log
```

Every subfolder contains its own `README.md` explaining the rationale, methodology, exact defects proven, and commands.

---

## 2. Installation (Grouped Dependencies in `pyproject.toml`)

All verification dependencies are grouped cleanly in root [`pyproject.toml`](../pyproject.toml) (and mirrored in [`tests/requirements-dev.txt`](requirements-dev.txt) for plain `pip`):

| Group | Packages | Purpose |
|---|---|---|
| `test-core` | `pytest`, `pytest-xdist`, `pytest-cov` | Runner (`--strict-markers`), parallel workers, branch coverage |
| `test-property` | `hypothesis` | `@given` mathematical laws, `ObservableStateMachine`, Observability API |
| `test-mutation` | `pytestmut` | Coverage-guided AST mutation (Google diff-local cap=7/file method) |
| `test-observability` | `allure-pytest` | Holistic Epic/Feature/Story/Severity Allure reporting |
| `test-lint` | `ruff`, `ty` | Rust-speed bug-rule linting, formatting, static type checking |
| `service-bacnet` | `msgpack`, `rdflib`, `requests-toolbelt` | Direct testing of `service/` and `bacnet/` modules |
| `test-all` | *(all of the above)* | Complete pure-Python verification pyramid |

```bash
# Using pip (from repo root):
pip install -r tests/requirements-dev.txt
# Or with uv (PEP 735 dependency groups):
uv sync --group dev

# Optional: Allure CLI for rendering interactive HTML dashboards
# https://github.com/allure-framework/allure2/releases
```

> **PyFMI Note:** `pyfmi` / `assimulo` are distributed via Conda (`pyfmi3`) or the BOPTEST worker Docker image, not PyPI. All `@pytest.mark.pyfmi` / `@pytest.mark.fmu_behavioral` tests automatically skip cleanly when PyFMI is absent, so Layers 1–3 and Layer 5 run anywhere in pure Python.

---

## 3. Switching Test Suites On & Off with Pytest Markers

Every test in `tests/` carries explicit markers registered in `pyproject.toml` (`--strict-markers` fails fast on typos). Switch any verification paradigm or subsystem on or off with `-m`:

```bash
# ── Switch by Verification Paradigm ─────────────────────────────────────────
pytest -m "static_invariant"               # Sub-second XML/AST audit of all 12 compiled FMUs
pytest -m "property"                       # Hypothesis @given mathematical laws
pytest -m "differential"                   # Differential oracle checks vs tests/ref/
pytest -m "stateful"                       # RuleBasedStateMachine sequence invariants
pytest -m "regression"                     # Pinned defect regressions (BOP-FMU-01, PY-01..PY-11)
pytest -m "fmu_behavioral"                 # Live PyFMI closed-loop physics (needs pyfmi3)

# ── Switch by BOPTEST Subsystem ─────────────────────────────────────────────
pytest -m "kpis"                           # KPI_Calculator only
pytest -m "forecast"                       # Forecaster & AR(1) error_emulator only
pytest -m "data"                           # Data_Manager & find_days only
pytest -m "testcase"                       # TestCase REST lifecycle & validation only
pytest -m "service or bacnet or examples"  # Worker, provision, BACnet proxy, examples

# ── Combine Markers & Scale Hypothesis Depth ────────────────────────────────
pytest -m "not pyfmi and not slow"         # Fast pure-Python verification suite
HYPOTHESIS_PROFILE=ci pytest -m "property or stateful"     # Deeper CI budget (200 examples)
HYPOTHESIS_PROFILE=runpod pytest -m "property or stateful" # Heavy cloud fuzzing (1000 examples)
```

### How to Add a New Marker
1. Add `"my_marker: One-line description of what this marker selects."` under `[tool.pytest.ini_options].markers` in [`pyproject.toml`](../pyproject.toml).
2. Decorate your test function or class with `@pytest.mark.my_marker`.
3. Verify collection with `pytest --markers` and `pytest -m my_marker --collect-only`.

---

## 4. Running Hypothesis Observability Reports (Proving Green ≠ Vacuous)

A passing property or state-machine run does not by itself prove that generators covered every mathematical regime or that every `@rule` actually fired. Run the **Observability Census** to get attested evidence:

```bash
# Capture per-case Hypothesis JSONL + enforce 0 vacuous properties, 0 NEVER FIRED rules, q = 1.0:
./tests/support/run_observability.sh

# Full holistic capture: Observability Census + Branch Coverage + Allure Results + HTML Report:
./tests/support/run_observability.sh --profile ci --cov --allure
```

Outputs written to `outputs/`:
- `outputs/hypothesis-obs.txt` — human-readable per-property case counts, generate-phase `gave_up` warnings, `RULE COVERAGE` firing table, and `REGIME COVERAGE (q)` table.
- `outputs/hypothesis-obs.json` — machine-readable JSON census (`passed: true/false`, `never_fired_properties`, `min_q`).
- `outputs/coverage.json` & `outputs/htmlcov/` — line and branch coverage (`branch = true`).

---

## 5. Reviewing the Entire Suite "In the Round" with Allure

Layer Allure over any pytest run to inspect epics, subsystems, severities, branch coverage, and evidence attachments in a single interactive web report:

```bash
# 1. Run tests capturing Allure results + branch coverage
pytest --alluredir=outputs/allure-results --cov --cov-report=term-missing

# 2. Launch interactive Allure dashboard in your browser
allure serve outputs/allure-results

# Or build a static shareable HTML bundle:
allure generate outputs/allure-results -o outputs/allure-report --clean
```

**How to read the Allure dashboard in the round:**
1. **Overview:** Confirm pass rate, Hypothesis profile, Python/NumPy/Pandas/PyFMI environment metadata, and Git SHA.
2. **Behaviors (`Epic → Feature → Story`):** Drill down by verification layer (`1. Static Invariants`, `2. Property & Differential Oracles`, `3. Stateful Lifecycle Machines`, `4. Live FMU Physics`) to see which exact mathematical laws and defect regressions are proven.
3. **Graphs / Severity:** Confirm zero `BLOCKER` or `CRITICAL` failures across the measuring stick (`bestest_air`, KPI accumulation, peak demand, `TestCase` finite-input gates).
4. **Attachments:** Expand individual test cases to inspect attached FMU bypass diagnostics, oracle comparisons, and shrunk counterexamples.

---

## 6. Running Mutation Testing ("Little Bit Often" vs. Full Audit)

Following Google's empirical mutation discipline (Petrović & Ivanković 2018; Petrović et al. 2021):

```bash
# Daily developer workflow ("little bit often"):
# Mutates ONLY changed covered lines vs HEAD~1, 1/line, cap 7/file, arid lines suppressed:
python tests/mutation/run_mutation_suite.py --diff-base HEAD~1

# Targeted / full-repo audit sweep (baseline benchmarking on multi-core host or cloud workers):
python tests/mutation/run_mutation_suite.py --full-audit --workers 8
```

Never chase 100% mutation scores: disposition every surviving mutant concisely in [`tests/mutation/SURVIVOR_TRIAGE.md`](mutation/SURVIVOR_TRIAGE.md) as either a real assertion gap (add a killing property/contract test) or an equivalent/arid mutant (note in one line and move on).
