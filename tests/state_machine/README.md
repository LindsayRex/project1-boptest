# Layer 3: Stateful Lifecycle Machines (`tests/state_machine/`)

## Plain-Language Rationale
Many real bugs in scientific APIs never appear on a single isolated call — they live in the **seams across time** (a specific sequence of `initialize → set_step → advance → get_results → get_kpis → set_scenario → reset`).

Every machine here subclasses [`ObservableStateMachine`](../support/stateful_observability.py) (a Hypothesis `RuleBasedStateMachine` instrumented with automatic `rule:declared:<name>` and `rule:fired:<name>` observability telemetry):
- Hypothesis generates arbitrary sequences of valid **and** adversarial API operations (`NaN`/`Inf` inputs, `step=0`, inverted `get_results` windows, duplicate CVODE timestamps, inline-vs-S3 payload boundary).
- Every `@invariant` is asserted after **every single step**.
- When a violation is found, Hypothesis automatically **shrinks** it to the minimal 2–3 step reproducer.
- Running `./tests/support/run_observability.sh` proves **`0 NEVER FIRED` rules** across every state machine (eliminating silently dead rules behind unsatisfiable preconditions).

## Markers & Commands

```bash
# Switch on only state-machine tests:
pytest -m stateful

# Run with deeper CI or cloud budgets:
HYPOTHESIS_PROFILE=ci pytest -m stateful
HYPOTHESIS_PROFILE=runpod pytest -m stateful

# Prove 0 NEVER FIRED rules with the Hypothesis Observability Census:
./tests/support/run_observability.sh tests/state_machine/
```
