"""
Experiment 3: Comparison of fixed and one-period-lagged time-varying EWMA decay.

Implements and tests the adaptive lambda approach (lambda*_{(t-1)_T}): using
the decay parameter that minimized covariance-matrix squared error on the
immediately preceding evaluation date.

Expected outcomes (Table 3, paper p.7-8):
  - T=5:  MSE_fixed=0.001355, MSE_adaptive=0.001160, DM=3.214 (p<0.005)
  - T=10: MSE_fixed=0.004159, MSE_adaptive=0.003056, DM=5.895 (p<0.001)
  - T=21: MSE_fixed=0.01486,  MSE_adaptive=0.01136,  DM=5.174 (p<0.001)
  - Positive DM → adaptive approach is more accurate

Key assumptions (paper unspecified):
  - "One-time lag" = one preceding business-day evaluation (not t-T)
  - First evaluation date is dropped (no prior optimum)
  - DM uses sample variance (zero-lag) as primary; NW-HAC as secondary

Depends on exp_2 output (SE arrays cached as .npy files in data/).
If exp_2 was not run first, SE arrays are recomputed here.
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
    EXPECTED_DM_STATS,
    EXPECTED_MSE_ADAPTIVE,
    EXPECTED_MSE_FIXED,
    HORIZONS,
    LAMBDA_GRID,
    OPTIMAL_LAMBDAS,
    TICKERS,
)
from src.data import load_returns
from src.evaluation import diebold_mariano_test
from src.ewma import (
    adaptive_se,
    compute_ewma_forecasts_and_se,
    compute_mse,
    compute_outer_products,
    compute_realized_covs_all,
    date_optimal_lambdas,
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


def _load_or_compute_se_arrays(returns_full: pd.DataFrame,
                                eval_dates: pd.DatetimeIndex) -> dict[int, np.ndarray]:
    """
    Load cached SE arrays from exp_2, or recompute if not available.

    Parameters
    ----------
    returns_full:
        Full return panel.
    eval_dates:
        Evaluation date index.

    Returns
    -------
    dict T → (N_eval, N_lam) SE array.
    """
    se_arrays = {}
    all_cached = all(
        (DATA_DIR / f"se_array_T{T}.npy").exists() for T in HORIZONS
    )

    if all_cached:
        logger.info("Loading cached SE arrays from data/ ...")
        for T in HORIZONS:
            se_path = DATA_DIR / f"se_array_T{T}.npy"
            se_arrays[T] = np.load(se_path)
            logger.info("  Loaded T=%d: shape %s", T, se_arrays[T].shape)
    else:
        logger.info("SE arrays not found; recomputing (this may take a while) ...")
        op = compute_outer_products(returns_full)
        realized = compute_realized_covs_all(
            outer_products=op,
            date_index=returns_full.index,
            eval_dates=eval_dates,
            horizons=HORIZONS,
        )
        se_arrays = compute_ewma_forecasts_and_se(
            outer_products=op,
            date_index=returns_full.index,
            eval_dates=eval_dates,
            realized=realized,
            lambdas=LAMBDA_GRID,
            horizons=HORIZONS,
        )
        for T in HORIZONS:
            np.save(DATA_DIR / f"se_array_T{T}.npy", se_arrays[T])
    return se_arrays


def main() -> None:
    """Run exp_3 and save results."""
    logger.info("=" * 60)
    logger.info("Experiment 3: Fixed vs time-varying EWMA decay parameter")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    returns_full = load_returns(tickers=TICKERS)
    eval_mask = (returns_full.index >= EVAL_START) & (returns_full.index <= EVAL_END)
    eval_dates = returns_full.index[eval_mask]
    logger.info(
        "Evaluation dates: %d [%s to %s]",
        len(eval_dates), eval_dates[0].date(), eval_dates[-1].date()
    )

    # ------------------------------------------------------------------
    # 2. Load or compute SE arrays
    # ------------------------------------------------------------------
    se_arrays = _load_or_compute_se_arrays(returns_full, eval_dates)

    # ------------------------------------------------------------------
    # 3. Compute date-specific optimal lambdas
    # ------------------------------------------------------------------
    optimal_idx = date_optimal_lambdas(se_arrays, LAMBDA_GRID)

    # ------------------------------------------------------------------
    # 4. Build adaptive SE series (one-business-day lag)
    # ------------------------------------------------------------------
    adap_se = adaptive_se(se_arrays, optimal_idx, HORIZONS)

    # ------------------------------------------------------------------
    # 5. Fixed SE series (aligned to adaptive: drop first date)
    # ------------------------------------------------------------------
    mse_full = compute_mse(se_arrays)
    optimal_lams = find_optimal_lambda(mse_full, LAMBDA_GRID)

    # ------------------------------------------------------------------
    # 6. DM tests and MSE comparison
    # ------------------------------------------------------------------
    logger.info("\n--- Table 3 (reproduced) ---")
    logger.info("%-4s  %-12s %-12s %-10s %-10s %-8s", "T", "MSE_fixed",
                "MSE_adaptive", "DM_stat", "DM_p", "Sig")

    table_rows = []
    for T in HORIZONS:
        lam_star = OPTIMAL_LAMBDAS[T]  # use paper-specified fixed optimal lambda
        lam_idx = int(np.argmin(np.abs(LAMBDA_GRID - lam_star)))

        # Fixed SE series (drop first date to align with adaptive)
        se_fixed_all = se_arrays[T][1:, lam_idx]    # (N_eval-1,)
        se_adap = adap_se[T]                          # (N_eval-1,)

        mse_fixed = float(np.nanmean(se_arrays[T][:, lam_idx]))
        mse_adap = float(np.nanmean(adap_se[T]))

        # Primary DM: sample variance
        dm_primary = diebold_mariano_test(se_fixed_all, se_adap, use_hac=False)
        # Secondary DM: NW-HAC
        dm_hac = diebold_mariano_test(se_fixed_all, se_adap, use_hac=True, hac_lag=T - 1)

        # Significance label
        p = dm_primary["pvalue"]
        sig = "***" if p < 0.001 else "**" if p < 0.005 else "*" if p < 0.05 else ""

        logger.info(
            "%-4d  %-12.6f %-12.6f %-10.3f %-10.4f %-8s",
            T, mse_fixed, mse_adap, dm_primary["dm_stat"], p, sig
        )
        logger.info(
            "      (paper: fix=%-10.6f adp=%-10.6f DM=%-8.3f)",
            EXPECTED_MSE_FIXED[T], EXPECTED_MSE_ADAPTIVE[T], EXPECTED_DM_STATS[T]
        )
        logger.info(
            "      NW-HAC DM: stat=%.3f p=%.4f",
            dm_hac["dm_stat"], dm_hac["pvalue"]
        )

        table_rows.append({
            "T": T,
            "lambda_fixed": lam_star,
            "mse_fixed": mse_fixed,
            "mse_fixed_paper": EXPECTED_MSE_FIXED[T],
            "mse_adaptive": mse_adap,
            "mse_adaptive_paper": EXPECTED_MSE_ADAPTIVE[T],
            "dm_stat": dm_primary["dm_stat"],
            "dm_pvalue": dm_primary["pvalue"],
            "dm_stat_paper": EXPECTED_DM_STATS[T],
            "dm_stat_hac": dm_hac["dm_stat"],
            "dm_pvalue_hac": dm_hac["pvalue"],
            "n_obs": dm_primary["n_obs"],
        })

    results_df = pd.DataFrame(table_rows).set_index("T")
    out_path = RESULTS_DIR / "exp3_fixed_vs_adaptive.csv"
    results_df.to_csv(out_path)
    logger.info("\nSaved: %s", out_path)

    # ------------------------------------------------------------------
    # 7. Plot time-varying optimal lambda
    # ------------------------------------------------------------------
    _plot_optimal_lambda_series(optimal_idx, eval_dates)

    # ------------------------------------------------------------------
    # 8. Anti-look-ahead verification
    # ------------------------------------------------------------------
    _verify_no_lookahead(se_arrays, optimal_idx)

    # ------------------------------------------------------------------
    # 9. Assertions
    # ------------------------------------------------------------------
    _assert_expected_outcomes(results_df)
    logger.info("\nAll assertions passed.")


def _plot_optimal_lambda_series(
    optimal_idx: dict[int, np.ndarray],
    eval_dates: pd.DatetimeIndex,
) -> None:
    """
    Plot the time-varying ex-post optimal lambda series for each horizon.

    The first date is used as-is (not shifted); this shows the ex-post optimal.
    The adaptive forecast uses the one-day-shifted version.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    for ax, T in zip(axes, HORIZONS):
        opt_lam = LAMBDA_GRID[optimal_idx[T]]
        ax.plot(eval_dates, opt_lam, "b-", linewidth=0.5, alpha=0.8,
                label=f"λ*_t,T={T}")
        ax.axhline(OPTIMAL_LAMBDAS[T], color="red", linestyle="--", linewidth=1,
                   label=f"Fixed λ*={OPTIMAL_LAMBDAS[T]}")
        ax.set_ylabel("Optimal λ")
        ax.set_title(f"T={T}: Ex-post optimal decay parameter over time")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Time-varying optimal EWMA decay parameter (2000–2020)", fontsize=13)
    plt.tight_layout()
    fig_path = RESULTS_DIR / "exp3_lambda_series.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", fig_path)


def _verify_no_lookahead(
    se_arrays: dict[int, np.ndarray],
    optimal_idx: dict[int, np.ndarray],
) -> None:
    """
    Verify that the adaptive forecast for date t uses only lambda from t-1.

    For each T, the adaptive SE at position k uses optimal_idx[T][k-1]
    (the index from the previous date). This is enforced by the adaptive_se
    function's one-row shift. We verify that the lag is exactly 1 business day.
    """
    for T in HORIZONS:
        opt = optimal_idx[T]   # (N_eval,)
        # Adaptive lambda index for position k = opt[k-1] (lag 1)
        # We verify: se_adaptive[k] == se_arrays[T][k, opt[k-1]] for k=1..N-1
        se_a_recheck = se_arrays[T][np.arange(1, len(opt)), opt[:-1]]
        # Compare to what adaptive_se would produce
        from src.ewma import adaptive_se as _adap_se
        recomputed = _adap_se(se_arrays, optimal_idx, [T])
        diff = np.max(np.abs(se_a_recheck - recomputed[T]))
        assert diff < 1e-12, (
            f"T={T}: adaptive SE recheck failed; max abs diff = {diff:.2e}"
        )
    logger.info("No-look-ahead verification passed for all horizons.")


def _assert_expected_outcomes(results_df: pd.DataFrame) -> None:
    """Assert qualitative findings from Table 3."""
    for T in HORIZONS:
        row = results_df.loc[T]
        # Adaptive should have lower MSE than fixed
        assert row["mse_adaptive"] < row["mse_fixed"], (
            f"T={T}: adaptive MSE {row['mse_adaptive']:.6f} should be < "
            f"fixed MSE {row['mse_fixed']:.6f}"
        )
        # DM stat should be positive (adaptive better)
        assert row["dm_stat"] > 0, (
            f"T={T}: DM stat {row['dm_stat']:.3f} should be positive "
            "(adaptive better than fixed)"
        )
    logger.info(
        "Qualitative assertions passed: adaptive MSE < fixed MSE, DM > 0 for all T."
    )


if __name__ == "__main__":
    main()
