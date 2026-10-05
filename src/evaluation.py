"""
Forecast evaluation utilities.

Implements the Diebold-Mariano (DM) predictive accuracy test as described
in Section 3.5 (p.6-7) of the paper.

Paper formula:
    d_t = SE_{a,t} - SE_{b,t}
    DM  = d_bar / sqrt(D / N)

where D is the "auto-covariance" of d_t. The paper does not specify whether
D is the zero-lag variance (sample variance) or a HAC long-run variance.
Both are implemented here:
  - Primary: sample variance (zero-lag), matching the paper's description
    of a single "auto-covariance" quantity.
  - Secondary: Newey-West HAC long-run variance with truncation lag = T-1,
    appropriate for overlapping T-day realized covariance windows.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def diebold_mariano_test(
    se_a: np.ndarray,
    se_b: np.ndarray,
    use_hac: bool = False,
    hac_lag: int | None = None,
) -> dict:
    """
    Diebold-Mariano test: H0: E[d_t] = 0, d_t = SE_a,t - SE_b,t.

    Positive DM statistic → model b has lower average SE (b forecasts better).

    The test statistic is:
        DM = d_bar / sqrt(D / N)

    where, in the primary implementation, D is the sample variance of d_t
    (zero-lag autocovariance), giving DM the form of a standard t-statistic.
    Under H0, DM ~ N(0,1).

    Parameters
    ----------
    se_a:
        1-D array of squared errors from model a (fixed lambda).
    se_b:
        1-D array of squared errors from model b (adaptive lambda).
    use_hac:
        If True, estimate D with a Newey-West HAC long-run variance.
    hac_lag:
        Truncation lag for HAC estimator. If None and use_hac=True, defaults
        to floor(4*(N/100)^(2/9)) (Andrews 1991 rule of thumb).

    Returns
    -------
    dict with keys: dm_stat, pvalue (two-sided), d_bar, d_std, n_obs, d_var_estimator.
    """
    assert len(se_a) == len(se_b), "se_a and se_b must have equal length."
    d = se_a - se_b
    n = len(d)
    d_bar = np.mean(d)

    if use_hac:
        if hac_lag is None:
            hac_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
        d_var = _newey_west_variance(d, lag=hac_lag)
        estimator_label = f"NW-HAC (lag={hac_lag})"
    else:
        # Zero-lag: sample variance divided by N → Var(d_bar)
        d_var = np.var(d, ddof=0)
        estimator_label = "sample-variance (zero-lag)"

    if d_var <= 0:
        if d_bar == 0.0:
            # Perfectly identical forecasts: DM stat is 0 by definition (0/0 → 0)
            logger.info("DM: d_bar=0 and d_var=0 (identical forecasts); returning dm_stat=0.")
            return {
                "dm_stat": 0.0, "pvalue": 1.0,
                "d_bar": float(d_bar), "d_var": float(d_var),
                "n_obs": n, "d_var_estimator": estimator_label,
            }
        logger.warning("DM variance estimate is non-positive (%.6g); returning NaN stat.", d_var)
        return {
            "dm_stat": np.nan, "pvalue": np.nan,
            "d_bar": d_bar, "d_var": d_var,
            "n_obs": n, "d_var_estimator": estimator_label,
        }

    dm_stat = d_bar / np.sqrt(d_var / n)
    # Two-sided p-value from standard normal (as specified in paper Section 3.5)
    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))

    logger.info(
        "DM test: d_bar=%.6f, D=%.6g, N=%d, DM=%.4f, p=%.4f [%s]",
        d_bar, d_var, n, dm_stat, p_value, estimator_label
    )
    return {
        "dm_stat": float(dm_stat),
        "pvalue": float(p_value),
        "d_bar": float(d_bar),
        "d_var": float(d_var),
        "n_obs": int(n),
        "d_var_estimator": estimator_label,
    }


def _newey_west_variance(d: np.ndarray, lag: int) -> float:
    """
    Newey-West HAC estimator of the long-run variance of d_t.

    V_NW = gamma_0 + 2 * sum_{h=1}^{lag} (1 - h/(lag+1)) * gamma_h

    where gamma_h = (1/N) * sum_{t=h+1}^{N} (d_t - d_bar) * (d_{t-h} - d_bar).

    Parameters
    ----------
    d:
        1-D loss differential array.
    lag:
        Bartlett kernel truncation lag.

    Returns
    -------
    Estimated long-run variance (scalar).
    """
    n = len(d)
    d_dm = d - np.mean(d)  # demeaned
    gamma_0 = np.dot(d_dm, d_dm) / n

    gamma_sum = 0.0
    for h in range(1, lag + 1):
        weight = 1.0 - h / (lag + 1)
        gamma_h = np.dot(d_dm[h:], d_dm[:-h]) / n
        gamma_sum += weight * gamma_h

    lrv = gamma_0 + 2.0 * gamma_sum
    return max(lrv, 0.0)  # clamp negative values from numerical noise


def compute_mse_table(
    se_fixed: dict[int, np.ndarray],
    se_adaptive: dict[int, np.ndarray],
    horizons: list[int],
    lambdas: np.ndarray,
    optimal_lambdas: dict[int, float],
) -> pd.DataFrame:
    """
    Build the summary MSE/DM table (analogous to Table 3 in the paper).

    For each horizon, extracts the SE series for the fixed optimal lambda
    and for the adaptive approach, computes MSE and DM statistic.

    Parameters
    ----------
    se_fixed:
        T → (N_eval, N_lam) SE arrays for all lambdas.
    se_adaptive:
        T → (N_eval-1,) SE series for the adaptive approach.
    horizons:
        Forecast horizons.
    lambdas:
        Lambda grid.
    optimal_lambdas:
        T → fixed optimal lambda value.

    Returns
    -------
    pd.DataFrame with columns: T, lambda_fixed, mse_fixed, mse_adaptive, dm_stat, dm_pvalue.
    """
    rows = []
    for T in horizons:
        lam_star = optimal_lambdas[T]
        lam_idx = int(np.argmin(np.abs(lambdas - lam_star)))
        se_f = se_fixed[T][1:, lam_idx]     # align to adaptive (drop first date)
        se_a = se_adaptive[T]                 # (N_eval-1,)

        mse_f = float(np.nanmean(se_fixed[T][:, lam_idx]))
        mse_a = float(np.nanmean(se_adaptive[T]))

        dm = diebold_mariano_test(se_f, se_a, use_hac=False)

        rows.append({
            "T": T,
            "lambda_fixed": lam_star,
            "mse_fixed": mse_f,
            "mse_adaptive": mse_a,
            "dm_stat": dm["dm_stat"],
            "dm_pvalue": dm["pvalue"],
            "n_obs": dm["n_obs"],
        })
    return pd.DataFrame(rows).set_index("T")
