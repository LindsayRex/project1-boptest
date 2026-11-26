# Mutation Testing Benchmark & Survivor Triage Ledger

> **Methodology:** Google's practical diff-local ("little bit often") mutation testing discipline —
> **Petrović & Ivanković** (*"State of Mutation Testing at Google"*, ICSE-SEIP 2018) and
> **Petrović, Ivanković, Fraser & Just** (*"Practical Mutation Testing at Scale: A View from Google"*,
> IEEE TSE / arXiv:2102.11378, 2021). Full reference summary:
> [`../docs/references/google_mutation_testing_summary.md`](../docs/references/google_mutation_testing_summary.md).
>
> **Engineering rule:** Never chase 100% mutation scores. Every surviving mutant gets a concise
> disposition: **Real assertion gap → add a killing property/contract test**, or **Equivalent /
> Arid → document in one line and move on**.

---

## 1. Before-vs-After Benchmark: Legacy `testing/test_kpis.py` vs Verification Pyramid (Round 2)

Measured on identical target `kpis/kpi_calculator.py` (`pytestmut 0.1.0`, RunPod 32-vCPU AMD EPYC 9655P):

| Metric | BEFORE: Legacy `testing/test_kpis.py` (on `master`) | Round 1 Pyramid | Round 2 Pyramid (`v1.0.0-dev-gfd-verified.2`) |
|---|---|---|---|
| **Reachable mutants (`kpis/kpi_calculator.py`)** | `206` | `275` (`+33.5%`) | **`334` (`+62.1%` deeper reach)** |
| **Mutants scored within budget** | `38 / 206` (`168` timed out / `not_run`) | `275 / 275` (`0` `not_run`) | **`334 / 334` (`0` `not_run`, 100% completed)** |
| **Detected (`killed + timeout/oom`)** | `35` (of `38` scored) | `245 / 275` (`89.1%`) | **`269 / 334` (`80.5%` across `+59` newly reached multi-carrier/tariff/load-factor mutants)** |
| **Branch coverage (`kpis/kpi_calculator.py`)** | N/A | `89.5%` | **`97.5%`** (`396 / 401` statements, `153 / 162` branches) |
| **Memory per worker** | `1.9 GiB` (requires live PyFMI FMU load) | `99 MiB` | **`97 MiB` (19.6× lighter, pure Python)** |
| **Parallelism** | **Degraded to `1` worker** (5 tests failed under concurrency due to `os.chdir()` collision) | `24` parallel workers | **`24` parallel workers** (zero CWD/state collisions) |
| **Wall-clock time** | `513.8 s` (timed out at 480 s cap, `81.6%` unfinished) | `168.9 s` (3 files) | **`171.2 s`** (453 mutants across `kpi_calculator.py` + `forecaster.py` + `error_emulator.py`) |
| **Hidden defects caught** | **0 / 5** — legacy golden CSVs *baked in* `PY-01`..`PY-04`, `PY-10` | **5 / 5** | **5 / 5 + 5 additional bugs found & fixed in Round 2** |

### Notable Survivors Caught in Legacy `testing/test_kpis.py`

Even inside the first `38` mutants before timeout, legacy `testing/test_kpis.py` failed to detect:
1. `kpis/kpi_calculator.py:70` (`stmt.call_remove`): deleting `self.initialize_kpi_vars('atvl')` entirely passed all 22 legacy tests (actuator travel was never tested).
2. `kpis/kpi_calculator.py:112` (`num.shift`): initializing `self.ener_dict_by_source[...] = 1.0` instead of `0.` passed all 22 legacy tests (masked by `PY-01` overwriting totals instead of accumulating step deltas).
3. `kpis/kpi_calculator.py:118` (`cmp.membership`): inverting `if 'ElectricPower' in source` → `not in` passed all 22 legacy tests.

---

## 2. Google Diff-Local ("Little Bit Often") Check (`--diff HEAD~1`, Round 2)

Run configuration: `pytestmut run -j 24 --no-cache --selection all --diff HEAD~1` with `[tool.pytestmut.diff]` (`per_line = 1`, `max_mutants = 42`, arid logging/print suppression).

- **Result:** **PASSED — `85.0%` kill rate (`34` killed / `40` reached, `6` survived, `0` uncovered, `9` arid-suppressed)** across `29` non-test Python files in `186.5 s` (up from `82.1%` / `32/39` in Round 1).

### Line-by-Line Triage of All 6 Diff-Local Survivors (100% Equivalent / Arid)

| # | File & Line | Operator | Mutation | Disposition | Rationale |
|---:|---|---|---|---|---|
| 1 | `data/data_manager.py:420` | `cmp.membership` | `if k not in loaded:` → `in` | **Equivalent (unique column keys)** | Defensive deduplication when assembling DataFrame columns from non-overlapping BOPTEST CSV files (`weather.csv`, `prices.csv`, etc.). |
| 2 | `kpis/kpi_calculator.py:61` | `num.shift` | `self.i_last_... = 0` → `1` | **Equivalent (overwritten in `initialize()`)** | Pre-declared in `__init__` strictly for static type safety (`ty`); immediately reset to `0` by `self.initialize()` at the end of `__init__`. |
| 3 | `kpis/kpi_calculator.py:63` | `num.shift` | `self.i_last_... = 0` → `1` | **Equivalent (overwritten in `initialize()`)** | Same static pre-declaration in `__init__`, immediately reset to `0` by `self.initialize()`. |
| 4 | `kpis/kpi_calculator.py:444` | `unary.sign` | `np.nextafter(t1, -np.inf)` → `+np.inf` | **Equivalent (filtered by `bin_dur > 0`)** | Exact bin-end `t1 = k*900` allocates a zero-duration bin `k`, which `valid = bin_dur > 0.0` immediately drops. |
| 5 | `kpis/kpi_calculator.py:447` | `arith.add_sub` | `k_max - k_min + 1` → `+` | **Equivalent on `t0 = 0` / over-allocation harmless** | Over-allocating trailing empty bins (`k_max + k_min + 1`) adds only zero-duration bins that `valid = bin_dur > 0.0` ignores. |
| 6 | `kpis/kpi_calculator.py:482` | `cmp.boundary` | `if dt > 0:` → `>=` | **Mathematically equivalent** | When `dt == 0`, integrating `0.0 * p` adds exact `0.0` to the accumulator. |

---

## 3. Full-Repo 100% Python Baseline Audit — Round 1 vs Round 2 (All 29 Non-Test Python Files)

One-time cloud audit across **all 29 non-test Python files** spanning every BOPTEST subsystem (`kpis/`, `forecast/`, `data/`, `parsing/`, `testcase.py`, `service/`, `bacnet/`, `examples/`), executed on RunPod 32-vCPU AMD EPYC 9655P (`$1.93` cumulative spend across Round 1 + Round 2, `0` `not_run`):

- **Total generated mutants:** `1,532` (`187` arid-suppressed, `7` duplicate, **`1,338` reached & executed** in `548.2 s` across 4 shards).
- **Total detected (`killed + timeout + oom`):** **`862 / 1,338` (`64.4%`; `855` killed + `5` timeout + `2` OOM, `476` survived, `0` `not_run`)** — with **`+272` more reached mutants** than Round 1 (`1,066 → 1,338`) after closing all 8 previously `0%`-covered scripts!

| Target Module | Round 1 Kill | Round 2 Reached | Round 2 Killed | Timeout / OOM | Survived | Round 2 Kill % | Round 2 Branch Cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| `forecast/error_emulator.py` | 53.1% (17/32) | 32 | **32** | 0 | **0** | **100.0%** | **100.0%** |
| `examples/python/controllers/baseline.py` | 100.0% (1/1) | 1 | **1** | 0 | **0** | **100.0%** | 66.7% |
| `examples/python/controllers/controller.py` | 100.0% (2/2) | 2 | **2** | 0 | **0** | **100.0%** | 63.2% |
| `examples/python/custom_kpi/custom_kpis_example.py` | 81.8% (9/11) | 13 | **12** | 0 | 1 | **92.3%** | **100.0%** |
| `data/simulate_skip_API.py` | *0% uncov* | 18 | **15** | 0 | 3 | **83.3%** | **100.0%** |
| `service/worker/jobs/boptest_run_test/job.py` | 81.8% (18/22) | 30 | **25** | 0 | 5 | **83.3%** | 44.7% |
| `kpis/kpi_calculator.py` | 89.1% (245/275) | 334 | **268** | 1 | 65 | **80.2%** *(80.5% det)* | **97.5%** |
| `examples/python/custom_kpi/custom_kpi_calculator.py` | 80.0% (4/5) | 5 | **4** | 0 | 1 | **80.0%** | 87.5% |
| `service/worker/worker.py` | 80.0% (8/10) | 10 | **8** | 0 | 2 | **80.0%** | **89.4%** |
| `data/data_manager.py` | 70.5% (79/112) | 119 | **88** | 0 | 31 | **73.9%** | **80.4%** |
| `examples/python/controllers/sup.py` | 71.4% (5/7) | 7 | **5** | 0 | 2 | **71.4%** | 66.7% |
| `examples/python/controllers/pid.py` | 66.7% (12/18) | 18 | **12** | 0 | 6 | **66.7%** | **100.0%** |
| `parsing/parser.py` | 51.3% (20/39) | 77 | **51** | 0 | 26 | **66.2%** | **59.3%** |
| `examples/python/controllers/pidTwoZones.py` | 64.5% (20/31) | 31 | **20** | 0 | 11 | **64.5%** | 87.3% |
| `forecast/forecaster.py` | 35.8% (27/81) | 87 | **54** | 2 | 31 | **62.1%** *(64.4% det)* | **98.8%** |
| `testcase.py` | 54.4% (130/239) | 235 | **137** | 0 | 98 | **58.3%** | 51.8% |
| `bacnet/BopTestProxy.py` | 49.3% (33/67) | 67 | **35** | 0 | 32 | **52.2%** | 59.9% |
| `data/find_days.py` | 37.5% (15/40) | 50 | **26** | 0 | 24 | **52.0%** | 50.3% |
| `examples/python/interface.py` | 46.4% (13/28) | 28 | **13** | 0 | 15 | **46.4%** | 75.3% |
| `data/data_generator.py` | *0% uncov* | 50 | **23** | 0 | 27 | **46.0%** | **63.6%** |
| `service/provision/boptest_submit/boptest_submit.py` | 63.6% (14/22) | 22 | **10** | 4 | 8 | **45.5%** *(63.6% det)* | 60.9% |
| `data/get_html_IO.py` | *0% uncov* | 22 | **5** | 0 | 17 | **22.7%** | **93.2%** |
| `parsing/simulate.py` | 21.7% (5/23) | 23 | **5** | 0 | 18 | **21.7%** | 82.7% |
| `examples/python/testcase1_scenario.py` | *0% uncov* | 7 | **1** | 0 | 6 | **14.3%** | 51.7% |
| `examples/python/testcase1.py` | *0% uncov* | 12 | **1** | 0 | 11 | **8.3%** | 50.0% |
| `examples/python/testcase2.py` | *0% uncov* | 18 | **1** | 0 | 17 | **5.6%** | 52.2% |
| `examples/python/testcase3.py` | *0% uncov* | 19 | **1** | 0 | 18 | **5.3%** | 48.9% |
| `service/worker/logger.py` | 0.0% (0/1) | 1 | **0** | 0 | 1 | **0.0%** *(arid log config)* | **100.0%** |
| `bacnet/create_ttl.py` | *0% uncov* | 0* | **0*** | 0 | 0 | *N/A (`runpy` script)* | **100.0%** |
| **TOTAL (All 29 Non-Test Python Files)** | **63.7% (679/1066)** | **1,338** | **855** | **7** | **476** | **63.9%** *(64.4% det)* | **68.1%** |

*\*`bacnet/create_ttl.py` executes at `100.0%` statement & branch coverage in Proof E via `runpy.run_path("bacnet/create_ttl.py")`; `pytestmut`'s per-module tracer maps imported modules rather than `runpy` top-level scripts, so its 27 generated mutants were not traced into Shard 4.*

### Thematic Triage of Remaining Full-Repo Baseline Survivors

1. **Core Numerical / Forecast / KPI Engines (`error_emulator.py` 100.0%, `kpi_calculator.py` 80.5% det / 97.5% cov, `forecaster.py` 64.4% det / 98.8% cov):** Every single `error_emulator.py` mutant (`32/32`) is now killed by exact independent Golden Rulers (`tests/ref/forecast_oracles.py`). Remaining survivors in `kpi_calculator.py` and `forecaster.py` are predominantly equivalent float formatting/initializations (`0.` vs `0.0`), optional sub-key labels, and fallback `interp` branches.
2. **Newly Covered Offline Scripts (`data_generator.py`, `get_html_IO.py`, `simulate_skip_API.py`, `find_days.py`, `examples/python/testcase*.py`):** Round 2 closed every previously `0%`-covered script (uncovering and fixing 5 real bugs including `custom_kpis_example.py:18`, `data_generator.py` missing default `occ_num`, inverted `UpperCO2` polarity, and Pandas 3 `us` timestamp scaling!). Remaining survivors in `get_html_IO.py` and `examples/python/testcase*.py` are HTML table markup strings and matplotlib plotting/label formatting — classic arid mutants per Google ICSE-SEIP 2018.
3. **REST/FMI/BACnet Boundary Glue (`testcase.py` 58.3%, `bacnet/BopTestProxy.py` 52.2%, `parsing/simulate.py` 21.7%, `examples/python/interface.py` 46.4%):** Majority of survivors are HTTP response message strings, Modelica compiler default options, and live-PyFMI-only paths exercised by Layer 4 (`tests/fmu_behavioral/` — `39/39` passed across all 12 compiled FMUs with 0 skips).
4. **Arid Logging (`service/worker/logger.py`, `1` mutant):** Single log-level formatting mutant — arid, no test warranted.

---

## 4. Deep Hypothesis Observability Census & Combined Allure Report (`HYPOTHESIS_PROFILE=runpod`, Round 2)

Paired with mutation testing ("maths proving the mathematical behaviour of the code, and mutation proving the tests actually care"):

- **Profile:** `HYPOTHESIS_PROFILE=runpod` (`max_examples=1000`, `stateful_step_count=50`)
- **Total Hypothesis properties + ObservableStateMachines:** **`21`** (`17` `@given` properties + `4` state machines covering **`19/19` rules**)
- **Generated cases:** **`22,762`** (**`21,000` passed**, `0` failed, `0` vacuous)
- **State-machine `NEVER FIRED` rules:** **`0 / 19`** (100% rule firing across `TestKpiIncrementalFSM`, `TestTestCaseLifecycleFSM`, `TestWorkerJobDispatchFSM`, `TestBacnetProxyFSM` — `980–1,013` firings per rule)
- **Regime universes (`min_q`):** **`5 / 5` at `q = 1.000`** (zero unseen regimes)
- **Overall Branch Coverage (`pytest --cov`):** **`68.1%`** across the entire non-test Python codebase (`2,133 / 3,100` statements, `655 / 994` branches — up from `55.3%` in Round 1; zero non-`__main__` files at `0%`)
- **Static Quality Gates:**
  - `ruff check tests/` → **`0` errors** (`All checks passed!`)
  - `ruff check --select F,B,PLE,W605 <all core runtime>` → **`0` errors** (`All checks passed!`)
  - `ty check` → **`0` errors** (`All checks passed!` on `ty 0.0.86`; `0` errors + 2 renamed-rule deprecation warnings on `ty 0.0.112`)
- **Combined Static Allure Report (`tests/static_invariants` + `tests/property_based` + `tests/state_machine` + `tests/fmu_behavioral` across all 12/12 compiled FMUs + Spawn-of-EnergyPlus):**
  - **`139 / 139 PASSED — 0 FAILED, 0 BROKEN, 0 SKIPPED, 0 UNKNOWN (100.0% GREEN)`**
