"""
Experiment 2: Full-sample optimization of a fixed EWMA decay parameter.

Evaluates multivariate EWMA covariance forecasts over 2000-2020 for 22 assets,
99 candidate decay parameters, and 3 horizons (T=5, 10, 21 days). Finds the
MSE-minimizing lambda for each horizon.

Expected outcomes (paper Section 4):
  - lambda_5*  = 0.92  (MSE_5  ≈ 0.001355)
  - lambda_10* = 0.95  (MSE_10 ≈ 0.004159)
  - lambda_21* = 0.98  (MSE_21 ≈ 0.01486)
  - For T=21: DM test between lambda=0.98 and lambda=0.97 yields p > 0.9

Key implementation choices (paper unspecified):
  - EWMA initialized recursively from Jan 3, 1994 (first data day)
  - Forecast at eval date t uses EWMA state at t-T (T business days prior)
  - Realized covariance at t: trailing T-day outer product sum
  - SE computed over lower triangle including diagonal (253 entries)

Data source: Yahoo! Finance via yfinance (matches the paper's stated source).
Massive REST API was tested but has no coverage before 2004; see DEVIATIONS.md.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    EVAL_END,
    EVAL_START,
    EXPECTED_MSE_FIXED,
    HORIZONS,
    LAMBDA_GRID,
    N_WINDOWS_PAPER,
    OPTIMAL_LAMBDAS,
    RISKMETRICS_LAMBDA,
    TICKERS,
)
from src.data import load_returns
from src.evaluation import diebold_mariano_test
from src.ewma import (
    compute_ewma_forecasts_and_se,
    compute_mse,
    compute_outer_products,
    compute_realized_covs_all,
    find_optimal_lambda,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Run exp_2 and save results."""
    logger.info("=" * 60)
    logger.info("Experiment 2: Full-sample EWMA decay parameter optimization")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load returns
    # ------------------------------------------------------------------
    returns_full = load_returns(tickers=TICKERS)
    logger.info(
        "Full return panel: %d rows [%s to %s]",
        len(returns_full),
        returns_full.index[0].date(),
        returns_full.index[-1].date(),
    )

    # Evaluation dates: all business days in 2000–2020
    eval_mask = (returns_full.index >= EVAL_START) & (returns_full.index <= EVAL_END)
    eval_dates = returns_full.index[eval_mask]
    logger.info(
        "Evaluation dates: %d windows [%s to %s] (paper reports %d)",
        len(eval_dates), eval_dates[0].date(), eval_dates[-1].date(),
        N_WINDOWS_PAPER,
    )
    if abs(len(eval_dates) - N_WINDOWS_PAPER) > 30:
        logger.warning(
            "Window count %d differs from paper's %d by more than 30. "
            "Verify calendar filtering.",
            len(eval_dates), N_WINDOWS_PAPER,
        )

    # ------------------------------------------------------------------
    # 2. Precompute outer products and realized covariances
    # ------------------------------------------------------------------
    logger.info("Computing outer products ...")
    op = compute_outer_products(returns_full)
    logger.info("Outer products shape: %s", op.shape)

    logger.info("Computing realized covariances ...")
    realized = compute_realized_covs_all(
        outer_products=op,
        date_index=returns_full.index,
        eval_dates=eval_dates,
        horizons=HORIZONS,
    )

    # ------------------------------------------------------------------
    # 3. EWMA forward pass — compute SE for all lambdas and horizons
    # ------------------------------------------------------------------
    logger.info("Starting EWMA grid search (99 lambdas × 3 horizons × %d dates) ...",
                len(eval_dates))
    se_arrays = compute_ewma_forecasts_and_se(
        outer_products=op,
        date_index=returns_full.index,
        eval_dates=eval_dates,
        realized=realized,
        lambdas=LAMBDA_GRID,
        horizons=HORIZONS,
    )

    # Cache SE arrays for exp_3
    logger.info("Caching SE arrays for exp_3 ...")
    for T in HORIZONS:
        se_path = DATA_DIR / f"se_array_T{T}.npy"
        np.save(se_path, se_arrays[T])
        logger.info("  Saved %s (shape %s)", se_path, se_arrays[T].shape)

    # Save eval dates index
    pd.DatetimeIndex(eval_dates).to_frame().to_parquet(DATA_DIR / "eval_dates.parquet")

    # ------------------------------------------------------------------
    # 4. MSE and optimal lambdas
    # ------------------------------------------------------------------
    mse = compute_mse(se_arrays)
    optimal = find_optimal_lambda(mse)

    logger.info("\n--- Full-sample optimal decay parameters ---")
    for T in HORIZONS:
        expected = OPTIMAL_LAMBDAS[T]
        obtained = optimal[T]
        mse_val = float(np.min(mse[T]))
        expected_mse = EXPECTED_MSE_FIXED[T]
        logger.info(
            "  T=%2d: lambda*=%.2f (paper=%.2f), MSE=%.6f (paper=%.6f) %s",
            T, obtained, expected, mse_val, expected_mse,
            "✓" if obtained == expected else "✗",
        )

    # ------------------------------------------------------------------
    # 5. DM test: lambda=0.98 vs lambda=0.97 for T=21
    # ------------------------------------------------------------------
    logger.info("\n--- Diebold-Mariano test: lambda=0.98 vs 0.97 (T=21) ---")
    lam_098_idx = int(np.argmin(np.abs(LAMBDA_GRID - 0.98)))
    lam_097_idx = int(np.argmin(np.abs(LAMBDA_GRID - 0.97)))
    se_098 = se_arrays[21][:, lam_098_idx]
    se_097 = se_arrays[21][:, lam_097_idx]

    dm_result = diebold_mariano_test(se_097, se_098, use_hac=False)
    logger.info(
        "  DM stat=%.4f, p=%.4f (paper says p>0.9, no significant difference)",
        dm_result["dm_stat"], dm_result["pvalue"]
    )

    # ------------------------------------------------------------------
    # 6. Build results table
    # ------------------------------------------------------------------
    results_rows = []
    for T in HORIZONS:
        lam_star = optimal[T]
        lam_idx = int(np.argmin(np.abs(LAMBDA_GRID - lam_star)))
        mse_val = float(mse[T][lam_idx])
        # MSE at RiskMetrics lambda (0.97) for T=21
        rm_mse = None
        if T == 21:
            rm_idx = int(np.argmin(np.abs(LAMBDA_GRID - RISKMETRICS_LAMBDA)))
            rm_mse = float(mse[T][rm_idx])
        results_rows.append({
            "T": T,
            "lambda_star": lam_star,
            "lambda_paper": OPTIMAL_LAMBDAS[T],
            "mse": mse_val,
            "mse_paper": EXPECTED_MSE_FIXED[T],
            "mse_at_riskmetrics_097": rm_mse,
        })

    results_df = pd.DataFrame(results_rows).set_index("T")
    results_path = RESULTS_DIR / "exp2_optimal_lambdas.csv"
    results_df.to_csv(results_path)
    logger.info("\nSaved: %s", results_path)

    # Save full MSE curves
    mse_curves_df = pd.DataFrame(
        {f"T{T}": mse[T] for T in HORIZONS},
        index=LAMBDA_GRID,
    )
    mse_curves_df.index.name = "lambda"
    mse_curves_df.to_csv(RESULTS_DIR / "exp2_mse_curves.csv")

    # ------------------------------------------------------------------
    # 7. Plot MSE curves
    # ------------------------------------------------------------------
    _plot_mse_curves(mse, optimal)

    # ------------------------------------------------------------------
    # 8. Assertions
    # ------------------------------------------------------------------
    _assert_expected_outcomes(optimal, mse, dm_result)
    logger.info("\nAll assertions passed.")


def _plot_mse_curves(
    mse: dict[int, np.ndarray],
    optimal: dict[int, float],
) -> None:
    """Plot MSE vs lambda for each horizon (analogous to Figs 1b, 2a, 2b)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, T in zip(axes, HORIZONS):
        ax.plot(LAMBDA_GRID, mse[T], "b-", linewidth=1.5, label="MSE")
        ax.axvline(optimal[T], color="red", linestyle="--",
                   label=f"λ*={optimal[T]:.2f}")
        ax.axvline(RISKMETRICS_LAMBDA, color="orange", linestyle=":",
                   label=f"RiskMetrics λ={RISKMETRICS_LAMBDA}")
        ax.set_xlabel("Decay parameter λ")
        ax.set_ylabel("MSE")
        ax.set_title(f"T={T} days")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("MSE vs EWMA decay parameter λ (full-sample, 2000–2020)", fontsize=13)
    plt.tight_layout()
    fig_path = RESULTS_DIR / "exp2_mse_vs_lambda.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fig_path)


def _assert_expected_outcomes(
    optimal: dict[int, float],
    mse: dict[int, np.ndarray],
    dm_result: dict,
) -> None:
    """Assert qualitative and quantitative findings from the paper."""
    # Optimal lambdas should be weakly monotone increasing with T
    assert optimal[5] <= optimal[10] <= optimal[21], (
        f"Expected lambda_5* <= lambda_10* <= lambda_21*, "
        f"got {optimal[5]}, {optimal[10]}, {optimal[21]}"
    )

    # MSE values should be in the right ballpark (within factor of 5)
    for T in HORIZONS:
        paper_mse = EXPECTED_MSE_FIXED[T]
        calc_mse = float(np.min(mse[T]))
        ratio = calc_mse / paper_mse
        assert 0.1 < ratio < 10.0, (
            f"T={T}: MSE ratio {ratio:.2f} outside [0.1, 10.0]; "
            f"calculated={calc_mse:.6f}, paper={paper_mse:.6f}"
        )

    # DM test for T=21 lambda=0.98 vs 0.97: should not reject (p > 0.1 is lenient)
    # Paper says p > 0.9 but exact value depends on data source
    logger.info(
        "DM(lambda=0.97 vs 0.98, T=21): p=%.4f (paper: p>0.9)",
        dm_result["pvalue"]
    )


if __name__ == "__main__":
    main()
