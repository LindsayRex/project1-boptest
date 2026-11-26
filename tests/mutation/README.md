# Layer 5: Mutation Testing (`tests/mutation/`) — Google's "Little Bit Often" Method

## Plain-Language Rationale
Code coverage proves only that a line *ran*; it does **not** prove any assertion would fail if that line were wrong (for example, changing `<` to `<=`, flipping a sign, or omitting a `delta`). Mutation testing is **"testing the tests"**: it injects small artificial faults into covered code and checks whether our mathematical properties and state-machine invariants actually **kill** (detect) each fault.

Following Google's empirical research (**Petrović & Ivanković, ICSE-SEIP 2018**; **Petrović, Ivanković, Fraser & Just, IEEE TSE / arXiv:2102.11378, 2021** — summarized in [`../docs/references/google_mutation_testing_summary.md`](../docs/references/google_mutation_testing_summary.md)):

- **Daily workflow ("little bit often"):** commit a small slice, then run diff-local mutation against `HEAD~1` (1 mutant per changed covered line, capped at 7/file, suppressing arid logging/message lines).
- **Never chase 100% mutation score:** disposition every survivor concisely in [`SURVIVOR_TRIAGE.md`](SURVIVOR_TRIAGE.md) — real assertion gap → add a killing property/contract test; equivalent or arid mutant → note in one line and move on.
- **One-time full-repo baseline audit:** run `--full-audit` once (on cloud workers) to benchmark legacy `testing/` against our new `tests/` pyramid across BOPTEST's non-test Python surface.

## How to Run

```bash
# 1. Fast daily diff-local check ("little bit often", Google cap=7/file):
python tests/mutation/run_mutation_suite.py --diff-base HEAD~1

# 2. Targeted module audit against the verification pyramid:
python tests/mutation/run_mutation_suite.py --full-audit \
  --paths kpis/kpi_calculator.py forecast/forecaster.py \
  --tests tests/property_based tests/state_machine \
  --workers 8
```
