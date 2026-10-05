"""
Statistical diagnostic tests for daily log-return series.

Implements the three tests reported in Table 2 of the paper (Section 3.2):
  1. Shapiro-Wilk normality test (scipy.stats.shapiro)
  2. Engle's ARCH LM test with 20 lags (statsmodels het_arch)
  3. Augmented Dickey-Fuller unit-root test (statsmodels adfuller)

Plus IBM supplementary tests (footnote, p.5):
  4. ARCH LM with 1 lag
  5. Ljung-Box Q-statistic on squared returns with 20 lags

Assumption (paper unspecified): ADF regression includes an intercept only
('c') with automatic lag selection via AIC. This is noted in DEVIATIONS.md.

Assumption (paper unspecified): Returns are demeaned before the ARCH LM test
(mean model = constant, equivalent to passing raw returns to het_arch which
internally centres them).
"""
from __future__ import annotations

import warnings
import logging

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from src.config import (
    ARCH_N_LAGS,
    ADF_MAX_LAGS,
    ADF_REGRESSION,
    IBM_ARCH_1_LAG,
    LB_N_LAGS,
)

logger = logging.getLogger(__name__)


def shapiro_wilk_test(series: pd.Series) -> dict:
    """
    Apply the Shapiro-Wilk normality test to a return series.

    scipy.stats.shapiro — Context7 confirmed available.

    Parameters
    ----------
    series:
        1-D array-like of log returns. NaN values are dropped.

    Returns
    -------
    dict with keys: stat (W), pvalue.
    """
    clean = series.dropna().values
    if len(clean) < 3:
        raise ValueError(f"Too few observations ({len(clean)}) for Shapiro-Wilk.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_stat, p_value = stats.shapiro(clean)
    return {"stat": float(w_stat), "pvalue": float(p_value)}


def arch_lm_test(series: pd.Series, n_lags: int = ARCH_N_LAGS) -> dict:
    """
    Apply Engle's ARCH Lagrange Multiplier test.

    statsmodels.stats.diagnostic.het_arch — Context7 confirmed available.
    The function centres the residuals internally (mean model = constant).

    Parameters
    ----------
    series:
        1-D array-like of log returns. NaN values are dropped.
    n_lags:
        Number of lagged squared residuals in the auxiliary regression.
        Paper uses 20 (ARCH_N_LAGS); IBM supplementary uses 1.

    Returns
    -------
    dict with keys: lm_stat, lm_pvalue, f_stat, f_pvalue.
    """
    clean = series.dropna().values
    if len(clean) <= n_lags + 1:
        raise ValueError(
            f"Series length {len(clean)} is too short for {n_lags}-lag ARCH test."
        )
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(clean, nlags=n_lags)
    return {
        "lm_stat": float(lm_stat),
        "lm_pvalue": float(lm_pvalue),
        "f_stat": float(f_stat),
        "f_pvalue": float(f_pvalue),
    }


def adf_test(series: pd.Series, maxlag: int | None = ADF_MAX_LAGS,
             regression: str = ADF_REGRESSION) -> dict:
    """
    Apply the Augmented Dickey-Fuller unit-root test.

    statsmodels.tsa.stattools.adfuller — Context7 confirmed available.
    H0: series has a unit root (non-stationary).

    Parameters
    ----------
    series:
        1-D array-like of log returns. NaN values are dropped.
    maxlag:
        Maximum lag to consider. None → automatic selection via AIC.
    regression:
        Deterministic terms: 'c' (intercept only, assumed — paper unspecified).

    Returns
    -------
    dict with keys: stat, pvalue, usedlag, nobs, critical_values.
    """
    clean = series.dropna().values
    result = adfuller(clean, maxlag=maxlag, regression=regression, autolag="AIC")
    adf_stat, p_value, used_lag, nobs, critical_values = (
        result[0], result[1], result[2], result[3], result[4]
    )
    return {
        "stat": float(adf_stat),
        "pvalue": float(p_value),
        "usedlag": int(used_lag),
        "nobs": int(nobs),
        "critical_values": critical_values,
    }


def ljung_box_squared_test(series: pd.Series, n_lags: int = LB_N_LAGS) -> dict:
    """
    Apply the Ljung-Box Q-test to squared returns to detect ARCH effects.

    Tests autocorrelation in the squared return series (proxy for conditional
    heteroskedasticity). Used for IBM supplementary check (footnote, p.5).

    Parameters
    ----------
    series:
        1-D array-like of log returns. NaN values are dropped.
    n_lags:
        Number of lags. Paper footnote cites Q^2(20), so default is 20.

    Returns
    -------
    dict with keys: lb_stat (Q at last lag), lb_pvalue, all_stats, all_pvalues.
    """
    clean = series.dropna().values
    sq_returns = clean ** 2
    result = acorr_ljungbox(sq_returns, lags=n_lags, return_df=True)
    return {
        "lb_stat": float(result["lb_stat"].iloc[-1]),
        "lb_pvalue": float(result["lb_pvalue"].iloc[-1]),
        "all_stats": result["lb_stat"].tolist(),
        "all_pvalues": result["lb_pvalue"].tolist(),
    }


def run_all_diagnostics(
    returns: pd.DataFrame,
    arch_lags: int = ARCH_N_LAGS,
    adf_maxlag: int | None = ADF_MAX_LAGS,
    adf_regression: str = ADF_REGRESSION,
    include_ibm_supplementary: bool = True,
) -> pd.DataFrame:
    """
    Run Shapiro-Wilk, ARCH LM, and ADF for each asset column.

    Parameters
    ----------
    returns:
        Panel of log returns (dates × tickers). Paper period: 1994-1999.
    arch_lags:
        Lags for ARCH LM test. Paper specifies 20.
    adf_maxlag:
        Maximum ADF lag (None → AIC-based automatic selection).
    adf_regression:
        ADF deterministic terms ('c' = intercept only).
    include_ibm_supplementary:
        If True, also run 1-lag ARCH and Ljung-Box Q^2(20) for IBM.

    Returns
    -------
    pd.DataFrame indexed by ticker with columns:
        n_obs, date_start, date_end,
        sw_stat, sw_pvalue,
        arch_lm_stat, arch_lm_pvalue,
        adf_stat, adf_pvalue, adf_usedlag,
        [ibm_arch1_lm_stat, ibm_arch1_lm_pvalue,
         ibm_lb_sq_stat, ibm_lb_sq_pvalue]  ← IBM only
    """
    results = {}
    for ticker in returns.columns:
        s = returns[ticker].dropna()
        logger.info("Running diagnostics for %s (%d obs) ...", ticker, len(s))

        sw = shapiro_wilk_test(s)
        arch = arch_lm_test(s, n_lags=arch_lags)
        adf = adf_test(s, maxlag=adf_maxlag, regression=adf_regression)

        row: dict = {
            "n_obs": len(s),
            "date_start": s.index[0].date(),
            "date_end": s.index[-1].date(),
            "sw_stat": sw["stat"],
            "sw_pvalue": sw["pvalue"],
            "arch_lm_stat": arch["lm_stat"],
            "arch_lm_pvalue": arch["lm_pvalue"],
            "adf_stat": adf["stat"],
            "adf_pvalue": adf["pvalue"],
            "adf_usedlag": adf["usedlag"],
        }

        if include_ibm_supplementary and ticker == "IBM":
            arch1 = arch_lm_test(s, n_lags=IBM_ARCH_1_LAG)
            lb_sq = ljung_box_squared_test(s, n_lags=LB_N_LAGS)
            row.update({
                "ibm_arch1_lm_stat": arch1["lm_stat"],
                "ibm_arch1_lm_pvalue": arch1["lm_pvalue"],
                "ibm_lb_sq_stat": lb_sq["lb_stat"],
                "ibm_lb_sq_pvalue": lb_sq["lb_pvalue"],
            })

        results[ticker] = row

    diag_df = pd.DataFrame(results).T
    diag_df.index.name = "ticker"
    return diag_df


def significance_label(p_value: float) -> str:
    """
    Return significance label matching Table 2 notation.

    *   p < 0.0001
    **  p < 0.005
    *** p < 0.05
    (blank) not significant

    Parameters
    ----------
    p_value:
        Test p-value.

    Returns
    -------
    String significance label.
    """
    if p_value < 0.0001:
        return "*"
    elif p_value < 0.005:
        return "**"
    elif p_value < 0.05:
        return "***"
    return ""
