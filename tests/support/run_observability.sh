#!/usr/bin/env bash
# Holistic Verification Observability & Allure Capture Runner for BOPTEST.
#
# Runs the verification pyramid serially with Hypothesis Observability enabled
# (`HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY=1`), optional branch coverage (`--cov`),
# and optional Allure capture (`--alluredir=outputs/allure-results`), then rolls
# up `outputs/hypothesis-obs.{txt,json}` via `tests/support/observability_report.py`.
#
# Usage:
#   ./tests/support/run_observability.sh
#   ./tests/support/run_observability.sh --profile ci --cov --allure
#   ./tests/support/run_observability.sh --no-strict tests/property_based/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
PROFILE="${HYPOTHESIS_PROFILE:-dev}"
STRICT_FLAG="--strict"
WITH_COV=0
WITH_ALLURE=0
TARGETS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --python)
            PYTHON="$2"; shift 2 ;;
        --profile)
            PROFILE="$2"; shift 2 ;;
        --strict)
            STRICT_FLAG="--strict"; shift ;;
        --no-strict)
            STRICT_FLAG="--no-strict"; shift ;;
        --cov)
            WITH_COV=1; shift ;;
        --allure)
            WITH_ALLURE=1; shift ;;
        -h|--help)
            sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *)
            TARGETS+=("$1"); shift ;;
    esac
done

if [ "${#TARGETS[@]}" -eq 0 ]; then
    TARGETS=(tests/static_invariants tests/property_based tests/state_machine)
fi

mkdir -p outputs
rm -rf .hypothesis/observed

PYTEST_ARGS=(-o "addopts=--strict-markers" -ra -q --junitxml=outputs/junit.xml)
if [ "$WITH_COV" -eq 1 ]; then
    PYTEST_ARGS+=(--cov --cov-report=term-missing --cov-report=json:outputs/coverage.json --cov-report=html:outputs/htmlcov)
fi
if [ "$WITH_ALLURE" -eq 1 ]; then
    rm -rf outputs/allure-results
    PYTEST_ARGS+=(--alluredir=outputs/allure-results)
fi

echo "== BOPTEST Observability Capture (profile=${PROFILE}, targets=${TARGETS[*]}) =="
set +e
HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY=1 HYPOTHESIS_PROFILE="$PROFILE" \
    "$PYTHON" -m pytest "${PYTEST_ARGS[@]}" "${TARGETS[@]}"
PYTEST_RC=$?
set -e

echo "== Rolling up Hypothesis Observability Census =="
"$PYTHON" tests/support/observability_report.py "$STRICT_FLAG" \
    --text-out outputs/hypothesis-obs.txt \
    --json-out outputs/hypothesis-obs.json
OBS_RC=$?

if [ "$WITH_ALLURE" -eq 1 ] && command -v allure >/dev/null 2>&1; then
    echo "== Generating Static Allure HTML Report at outputs/allure-report =="
    allure generate outputs/allure-results -o outputs/allure-report --clean
fi

if [ "$PYTEST_RC" -ne 0 ]; then
    exit "$PYTEST_RC"
fi
exit "$OBS_RC"
