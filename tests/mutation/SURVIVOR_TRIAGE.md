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

## 1. Before-vs-After Benchmark: Legacy `testing/test_kpis.py` vs Verification Pyramid

Measured on identical target `kpis/kpi_calculator.py` (`pytestmut 0.1.0`, RunPod 32-vCPU AMD EPYC 9655P for Round 1 & Round 2; local 8-worker host for Round 3 post-audit verification):

| Metric | BEFORE: Legacy `testing/test_kpis.py` (on `master`) | Round 1 Pyramid | Round 2 Pyramid (`v1.0.0-dev-gfd-verified.2`) | Round 3 Post-Audit (`HEAD`) |
|---|---|---|---|---|
| **Reachable mutants (`kpis/kpi_calculator.py`)** | `206` | `275` (`+33.5%`) | `334` (`+62.1%` deeper reach) | `334+` (+complete-bin policy) |
| **Mutants scored within budget** | `38 / 206` (`168` timed out / `not_run`) | `275 / 275` (`0` `not_run`) | `334 / 334` (`0` `not_run`) | `100%` of scoped diff scored |
| **Detected (`killed + timeout/oom`)** | `35` (of `38` scored) | `245 / 275` (`89.1%`) | `269 / 334` (`80.5%` across `+59` newly reached mutants) | **`39 / 41` (`95.1%`)** Round-3 diff-local |
| **Coverage (`kpis/kpi_calculator.py`)** | N/A | `89.5%` combined | `97.5%` combined (`396/401` lines, `153/162` = `94.4%` branches) | **`97.5%` combined** (`399/404` lines, `155/164` = `94.5%` branches) |
| **Memory per worker** | `1.9 GiB` (requires live PyFMI FMU load) | `99 MiB` | `97 MiB` (`19.6×` lighter, pure Python) | `203–426 MiB` (full pure-Python suite) |
| **Parallelism** | **Degraded to `1` worker** (`os.chdir()` collision) | `24` parallel workers | `24` parallel workers | `8` local / `24` cloud workers |
| **Wall-clock time** | `513.8 s` (timed out at 480 s cap, `81.6%` unfinished) | `168.9 s` (3 files) | `171.2 s` (453 mutants across 3 files) | `60.5 s` (Round-3 diff-local, 6 files) |

### Notable Survivors Caught in Legacy `testing/test_kpis.py`

Even inside the first `38` mutants before timeout, legacy `testing/test_kpis.py` failed to detect:
1. `kpis/kpi_calculator.py:70` (`stmt.call_remove`): deleting `self.initialize_kpi_vars('atvl')` entirely passed all 22 legacy tests (actuator travel was never tested).
2. `kpis/kpi_calculator.py:112` (`num.shift`): initializing `self.ener_dict_by_source[...] = 1.0` instead of `0.` passed all 22 legacy tests (masked by `PY-01` overwriting totals instead of accumulating step deltas).
3. `kpis/kpi_calculator.py:118` (`cmp.membership`): inverting `if 'ElectricPower' in source` → `not in` passed all 22 legacy tests.

*(Note: legacy `testing/test_kpis.py` itself passes 22/22 on our repaired `kpi_calculator.py` because its assertions check non-peak totals; the peak-demand change `PY-02`/`F-06` shifts 33 of 78 legacy per-testcase KPI reference CSV checks by `-1.92%` to `+0.95%` on peak keys only.)*

---

## 2. Round 3 Google Diff-Local ("Little Bit Often") Check (`--diff d049d188`, Post-Audit Remediation)

Following an independent read-only adversarial audit by Claude Code Fable (`claude-fable-5-2`, `--effort max`, `636` turns), six atomic remediation commits landed covering `F-01`–`F-28`. Running Google-style diff-local mutation across all 6 modified Python runtime files (`forecast/forecaster.py`, `testcase.py`, `kpis/kpi_calculator.py`, `data/find_days.py`, `service/worker/worker.py`, `service/worker/jobs/boptest_run_test/job.py`):

- **Command:** `pytestmut run -j 8 --no-cache --selection all --diff d049d188 --tests tests/property_based/ --tests tests/state_machine/ <6 changed files>`
- **Result:** **PASSED — `95.1%` kill rate (`39` killed / `41` scored, `2` survived, `0` uncovered, `11` arid-suppressed, `58` sampled out by `diff.max_mutants = 42` cap)** in `60.5 s`.
- **Per-slice checks during remediation:**
  - Slice 2 (`kpis/kpi_calculator.py`, complete-bin peak policy `F-06`): `6 / 7` (`85.7%`, `0` sampled out, `1` equivalent boundary survivor).
  - Slice 3 (`data/find_days.py`, `service/worker/worker.py`, `service/worker/jobs/boptest_run_test/job.py`, `F-08` & `F-16`): **`4 / 4` (`100.0%`**, `0` sampled out, `4` arid-suppressed).

### Line-by-Line Triage of Both Round-3 Diff-Local Survivors

| # | File & Line | Operator | Mutation | Disposition | Rationale |
|---:|---|---|---|---|---|
| 1 | `kpis/kpi_calculator.py:487` | `cmp.boundary` | `complete = bin_dur >= bin_width_s * (1.0 - 1e-9)` → `>` | **Equivalent (float tolerance)** | Only distinguishable if `bin_dur` equals exact IEEE-754 `900.0 * (1.0 - 1e-9)` to the last ULP; any physical complete bin has `bin_dur == 900.0`. |
| 2 | `testcase.py:396` | `stmt.call_remove` | `delattr(self, 'tic_time')` → `pass` | **Defensive cleanup (equivalent on normal paths)** | `self.tic_time` is overwritten at the end of every successful `advance()` step; removing it only matters if a subsequent call throws mid-simulation before resetting `tic_time`. |

*(Correction to Round 2 ledger, per audit finding `F-03`: Round 2's reported `34 / 40` (`85.0%`) was a capped `diff.max_mutants = 42` sample of `323` changed-line mutants at tag `33d585fc`; an uncapped audit sweep over those changed lines trended near `74%` (`140 / 189`), and Round 2 triage entry #1 misquoted `data/data_manager.py:420` (actually `if 'time' in df.keys():`, now killed by Round-3 contract tests) while entry #6 misquoted `kpis/kpi_calculator.py:482` (actually `valid = bin_dur > 0.0`).)*

---

## 3. Full-Repo 100% Python Baseline Audit (Round 2 Reference Sweep, All 29 Non-Test Python Files)

One-time cloud baseline audit across **all 29 non-test Python files** spanning every BOPTEST subsystem (`kpis/`, `forecast/`, `data/`, `parsing/`, `testcase.py`, `service/`, `bacnet/`, `examples/`), executed at tag `v1.0.0-dev-gfd-verified.2` (`33d585fc`) on RunPod 32-vCPU AMD EPYC 9655P (`$1.93` cumulative spend across Round 1 + Round 2, `0` `not_run`):

- **Total generated mutants:** `1,532` (`187` arid-suppressed, `7` duplicate, **`1,338` reached & executed** in `548.2 s` across 4 shards).
- **Total detected (`killed + timeout + oom`):** **`862 / 1,338` (`64.4%`; `855` killed + `5` timeout + `2` OOM, `476` survived, `0` `not_run`)** — with **`+272` more reached mutants** than Round 1 (`1,066 → 1,338`).
- **Round 3 reactive-contract test addition:** `tests/property_based/test_testcase_contract_regressions.py` (`51` tests) killed `30` of `39` planted contract faults that survived the Round 2 host pyramid and raised full-codebase combined coverage from `68.1%` to **`73.87%`** (`74.91%` statement, `70.63%` pure branch).

| Target Module | Round 2 Reached | Round 2 Detected | Round 2 Kill % | Round 3 Combined Cov | Round 3 Branch Cov |
|---|---:|---:|---:|---:|---:|
| `forecast/error_emulator.py` | 32 | **32** | **100.0%** | **100.0%** | **100.0%** |
| `examples/python/controllers/baseline.py` | 1 | **1** | **100.0%** | 66.7% | — |
| `examples/python/controllers/controller.py` | 2 | **2** | **100.0%** | 63.2% | — |
| `examples/python/custom_kpi/custom_kpis_example.py` | 13 | **12** | **92.3%** | **100.0%** | — |
| `data/simulate_skip_API.py` | 18 | **15** | **83.3%** | **100.0%** | — |
| `service/worker/jobs/boptest_run_test/job.py` | 30 | **25** | **83.3%** | 45.0% | 32.6% |
| `kpis/kpi_calculator.py` | 334 | **269** | **80.5%** *(det)* | **97.5%** | **94.5%** |
| `service/worker/worker.py` | 10 | **8** | **80.0%** | **92.3%** | 50.0% |
| `data/data_manager.py` | 119 | **88** | **73.9%** | **84.2%** | **78.1%** |
| `forecast/forecaster.py` | 87 | **56** | **64.4%** *(det)* | **96.9%** | **92.3%** |
| `testcase.py` | 235 | **137** | **58.3%** | **74.1%** | **73.6%** |
| **ALL 29 NON-TEST PYTHON FILES (Round 2 Full Sweep)** | **1,338** | **862** | **64.4%** *(det)* | **73.87%** *(Round 3)* | **70.63%** *(Round 3)* |

---

## 4. Round 3 Verification Pyramid & Hypothesis Observability Census (Verified at `HEAD`)

- **Pure-Python Layers 1–3 (`pytest -m "not pyfmi"`):** **`179` passed, `1` strict xfail (`F-14` `multizone_office_simple_hydronic` 94 upstream NaN occupancy rows), `0` failed, `0` skipped** (`180` collected).
- **15-FMU Static Invariant Sweep (`12` standard + `3` extra via `BOPTEST_EXTRA_TESTCASES`):** **`85` passed, `1` strict xfail (`F-14`), `0` failed**.
- **Layer 4 Live PyFMI Single Session (`pytest tests/fmu_behavioral/` inside `boptest-worker:latest` with Spawn subprocess isolation `F-20`):** **`59` passed, `4` strict xfail (`F-04`, `F-05`, `F-17`, `F-18`), `0` failed, `0` skipped** (`63` collected, `851.04 s`, **zero segfaults**).
- **Combined Pyramid Totals:** **`243` collected → `238` passed, `5` strict xfailed (pinning unmodified upstream model/data defects), `0` failed, `0` skipped**.
- **Hypothesis Observability Census (`HYPOTHESIS_PROFILE=ci`, `max_examples=200`):** **`22`** properties (`18` `@given` + `4` `ObservableStateMachine`), **`4,704`** generated cases (**`4,400`** passed, `304` `gave_up_generate`, `0` failed, `0` vacuous), **`19/19`** FSM rules fired (`0 NEVER FIRED`), **`5/5`** regime universes at `min_q = 1.000`.
- **Coverage (`pytest --cov`, separated honestly per `F-03`):** combined line+branch **`73.87%`**, statement coverage **`74.91%`** (`2,350 / 3,137`), pure branch coverage **`70.63%`** (`712 / 1,008`).
- **Static Quality Gates (scoped explicitly):**
  - `ruff check tests/` → **`0` errors**
  - `ruff format --check tests/` → **`0` errors** (`43 files already formatted`)
  - `ruff check --select F,B,PLE,W605 <core runtime>` → **`0` errors**
  - `ty check` → **`0` errors** (`ty 0.0.86`, configured scope in `pyproject.toml`)
