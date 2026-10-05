#!/usr/bin/env bash
# reproduce.sh — Run all experiments for the EWMA decay parameter replication study.
#
# Prerequisites:
#   1. Install dependencies:  pip install -r requirements.txt
#   2. Internet access to Yahoo! Finance (yfinance) for data download.
#      No API key is required for data retrieval.
#
# Usage:
#   bash reproduce.sh [--skip-tests] [--exp N]
#
#   --skip-tests   Skip the pytest unit test suite
#   --exp N        Run only experiment N (1, 2, or 3)

set -o nounset
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_TESTS=true
RUN_EXP1=true
RUN_EXP2=true
RUN_EXP3=true

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-tests)
      RUN_TESTS=false
      shift
      ;;
    --exp)
      RUN_EXP1=false
      RUN_EXP2=false
      RUN_EXP3=false
      case "$2" in
        1) RUN_EXP1=true ;;
        2) RUN_EXP2=true ;;
        3) RUN_EXP3=true ;;
        *) echo "ERROR: Unknown experiment number: $2" >&2; exit 1 ;;
      esac
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

echo "========================================================"
echo "  EWMA Optimal Decay Parameter — Reproduction Script"
echo "========================================================"
echo "Working directory: $SCRIPT_DIR"
echo ""

# ── Unit tests ─────────────────────────────────────────────────────────────
if [[ "$RUN_TESTS" == true ]]; then
  echo "── Running unit tests ──────────────────────────────────"
  python -m pytest tests/test_unit.py -v --tb=short
  if [[ $? -ne 0 ]]; then
    echo "[ERROR] Unit tests failed. Fix tests before running experiments." >&2
    exit 1
  fi
  echo ""
fi

mkdir -p results data

# ── Experiment 1 ──────────────────────────────────────────────────────────
if [[ "$RUN_EXP1" == true ]]; then
  echo "── Experiment 1: Exploratory diagnostics 1994–1999 ────"
  python -m exp.exp_1
  echo ""
fi

# ── Experiment 2 ──────────────────────────────────────────────────────────
if [[ "$RUN_EXP2" == true ]]; then
  echo "── Experiment 2: Full-sample EWMA optimization ────────"
  python -m exp.exp_2
  echo ""
fi

# ── Experiment 3 ──────────────────────────────────────────────────────────
if [[ "$RUN_EXP3" == true ]]; then
  echo "── Experiment 3: Fixed vs time-varying lambda ──────────"
  python -m exp.exp_3
  echo ""
fi

echo "========================================================"
echo "  All experiments complete."
echo "  Results saved in: results/"
echo "========================================================"
echo ""
echo "Key output files:"
echo "  results/exp1_table2_reproduced.csv   ← Table 2 (diagnostics)"
echo "  results/exp2_optimal_lambdas.csv     ← Optimal lambda per horizon"
echo "  results/exp2_mse_curves.csv          ← Full MSE vs lambda curves"
echo "  results/exp2_mse_vs_lambda.png       ← MSE curve plots"
echo "  results/exp3_fixed_vs_adaptive.csv   ← Table 3 (DM test results)"
echo "  results/exp3_lambda_series.png       ← Time-varying lambda plot"
echo "  results/RESULTS.md                   ← Summary of findings"
echo "  results/DEVIATIONS.md                ← Methodology deviations"
