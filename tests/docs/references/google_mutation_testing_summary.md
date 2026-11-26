# Reference Summary: Mutation Testing at Scale (Google Research Papers)

This verification suite's mutation workflow (`tests/mutation/run_mutation_suite.py` and `[tool.pytestmut]` in `pyproject.toml`) directly implements the empirical methodology established by Google's Software Engineering Research team across three landmark peer-reviewed papers.

---

## Primary Citations

1. **Goran Petrović & Marko Ivanković (Google LLC),**
   *"State of Mutation Testing at Google"*,
   Proceedings of the 40th International Conference on Software Engineering: Software Engineering in Practice (**ICSE-SEIP '18**), May 2018, Gothenburg, Sweden, ACM, pp. 163–171.
   DOI: [`10.1145/3183519.3183521`](https://doi.org/10.1145/3183519.3183521)

2. **Goran Petrović, Marko Ivanković, Gordon Fraser & René Just (Google LLC / University of Passau / University of Washington),**
   *"Practical Mutation Testing at Scale: A View from Google"*,
   **IEEE Transactions on Software Engineering (TSE)** / [`arXiv:2102.11378`](https://arxiv.org/abs/2102.11378) (Feb 2021).

3. **Goran Petrović, Marko Ivanković, Gordon Fraser & René Just,**
   *"Does Mutation Testing Improve Testing Practices?"*,
   Proceedings of the 43rd International Conference on Software Engineering (**ICSE '21**) / [`arXiv:2103.07189`](https://arxiv.org/abs/2103.07189) (Mar 2021).

---

## Why Traditional Mutation Testing Fails — and How Google Made It Practical

Code coverage alone is notoriously misleading: a statement can be 100% covered while **zero assertions verify its side effect** (Petrović et al. 2021, §1):

```java
public Buffer view() {
    Buffer buf = new Buffer();
    buf.Append(this.internal_buf); // mutation: delete this line
    return buf;
}
```

Mutation analysis directly tests the *tests* by seeding small syntactic faults (mutants) and checking whether any test fails. Yet classic whole-codebase mutation testing failed in industrial practice because:

- At Google's scale (**~2 billion lines of code**, **500+ million test executions/day**, **60,000 change submissions/day**), mutating entire repositories is computationally intractable.
- Even with random sampling, **~85% of raw surviving mutants were initially classified as unproductive** (trivially equivalent mutants or "change-detector" checks on internal logging/buffer sizing that make test suites brittle rather than stronger).

Google transformed mutation testing into a daily engineering tool used by **>24,000 engineers across >1,000 projects** (evaluating >70,000 diffs and >1.1M mutants in ICSE-SEIP '18 alone) via **four concrete principles**:

1. **Diff-local, incremental execution ("little bit often"):**
   Mutate **only changed lines** in a small commit or pull request — never an entire legacy repository on every edit. Developer attention is fresh and focused on the exact invariants just changed.
2. **Coverage-guided filtering:**
   Never mutate uncovered lines (coverage already tells you they are untested). Only spend mutation compute on lines that tests already execute, where mutation reveals *missing assertions*.
3. **Arid-node suppression:**
   Suppress AST nodes that historically generate unproductive mutants (logging statements, diagnostic error text, print statements, tracing calls). At Google, arid-node suppression plus developer feedback raised the **reported usefulness of surfaced mutants from ~20% to ~80%**.
4. **Strict per-line & per-file caps (never chase 100% score):**
   Generate at most **1 mutant per changed covered line** and cap surfaced mutants per file/review (e.g., **≤ 7 mutants per file**), presenting surviving mutants as concrete, actionable test goals rather than a vanity percentage score.

---

## How BOPTEST Combines This with Hypothesis Property & State-Machine Testing

| Technique | Question It Answers | Failure Mode When Used Alone |
|---|---|---|
| **Line / Branch Coverage (`pytest-cov`)** | *Did the code execute?* | 100% covered code with weak or missing assertions still passes (`PY-01` in legacy `testing/test_kpis.py`). |
| **Hypothesis (`@given` + `ObservableStateMachine`)** | *Does the mathematical law hold across thousands of inputs and arbitrary call sequences?* | A buggy assertion or overly loose tolerance can still pass every generated case. |
| **Hypothesis Observability (`observability_report.py`)** | *Did Hypothesis genuinely explore every declared regime and fire every state-machine rule?* | Still assumes the assertions inside each property/invariant are strong enough to fail on real faults. |
| **Google Diff-Local Mutation (`pytestmut`)** | *If a small fault is planted in the code, does a property or invariant actually fail?* | Expensive if run uncapped across a whole codebase daily; solved by diff-local `HEAD~1`, arid suppression, and cap=7/file. |

Together, these four instruments form a **closed mathematical verification loop**:
- **For daily BOPTEST changes:** run `python tests/mutation/run_mutation_suite.py --diff-base HEAD~1` after committing a small slice.
- **For one-time verification audits:** run `--full-audit` once (as documented in `tests/mutation/SURVIVOR_TRIAGE.md`) to compare legacy `testing/` against the new `tests/` pyramid and disposition every survivor honestly.
