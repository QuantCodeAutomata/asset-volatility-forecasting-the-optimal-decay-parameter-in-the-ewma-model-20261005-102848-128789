"""
Paper-derived configuration for EWMA decay parameter replication.

Paper: "Asset volatility forecasting: The optimal decay parameter in the EWMA model"
Author: Axel A. Araneda (arXiv:2105.14382v1)

All parameters are taken directly from the paper unless noted.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Universe: 22 DJIA-related stocks (Table 1, p.4-5)
# ---------------------------------------------------------------------------
TICKERS: list[str] = [
    "MMM", "AXP", "CAT", "XOM", "INTC", "JPM",
    "MRK", "PFE", "KO", "DIS", "VZ", "AA",
    "BA", "DD", "IBM", "JNJ", "MCD", "MSFT",
    "PG", "HD", "RTX", "WMT",
]
N_ASSETS: int = 22
N_COV_ENTRIES: int = 253  # lower-triangle including diagonal: 22*(22+1)/2

# ---------------------------------------------------------------------------
# Date ranges (p.4, Section 3.1)
# ---------------------------------------------------------------------------
DATA_START: str = "1994-01-03"  # first day of full database
DATA_END: str = "2020-12-31"    # last day of full database (6799 values cited)
EXPLORATORY_START: str = "1994-01-03"
EXPLORATORY_END: str = "1999-12-31"   # pre-2000 calibration period (Table 2 caption)
EVAL_START: str = "2000-01-03"         # first evaluation day (p.5, Section 3.3)
EVAL_END: str = "2020-12-31"           # last evaluation day

# ---------------------------------------------------------------------------
# EWMA grid (Section 3.3, p.5)
# ---------------------------------------------------------------------------
LAMBDA_GRID: np.ndarray = np.round(np.arange(0.01, 1.00, 0.01), 2)  # 0.01..0.99
N_LAMBDAS: int = len(LAMBDA_GRID)  # 99

# ---------------------------------------------------------------------------
# Forecast horizons (Section 3.3, p.5)
# ---------------------------------------------------------------------------
HORIZONS: list[int] = [5, 10, 21]

# ---------------------------------------------------------------------------
# Full-sample optimal lambdas (Section 4, p.7-8)
# ---------------------------------------------------------------------------
OPTIMAL_LAMBDAS: dict[int, float] = {5: 0.92, 10: 0.95, 21: 0.98}

# RiskMetrics recommendation for monthly horizon
RISKMETRICS_LAMBDA: float = 0.97

# ---------------------------------------------------------------------------
# Expected MSE values from Table 3 (p.7-8)
# ---------------------------------------------------------------------------
EXPECTED_MSE_FIXED: dict[int, float] = {5: 0.001355, 10: 0.004159, 21: 0.01486}
EXPECTED_MSE_ADAPTIVE: dict[int, float] = {5: 0.001160, 10: 0.003056, 21: 0.01136}

# Expected DM statistics from Table 3 (positive = adaptive better)
EXPECTED_DM_STATS: dict[int, float] = {5: 3.214, 10: 5.895, 21: 5.174}

# ---------------------------------------------------------------------------
# Statistical test settings (Section 3.2, p.4)
# ---------------------------------------------------------------------------
ARCH_N_LAGS: int = 20          # ARCH LM test lags (confirmed, p.4)
IBM_ARCH_1_LAG: int = 1        # IBM supplementary 1-lag ARCH test (footnote, p.5)
LB_N_LAGS: int = 20            # Ljung-Box lags for squared returns (footnote, p.5)

# ADF settings: paper does not specify — using intercept-only with AIC lag selection
ADF_MAX_LAGS: int | None = None  # None → automatic (AIC)
ADF_REGRESSION: str = "c"        # intercept-only (assumed — paper unspecified)

# ---------------------------------------------------------------------------
# Number of rolling windows reported in the paper (p.6)
# ---------------------------------------------------------------------------
N_WINDOWS_PAPER: int = 5284
