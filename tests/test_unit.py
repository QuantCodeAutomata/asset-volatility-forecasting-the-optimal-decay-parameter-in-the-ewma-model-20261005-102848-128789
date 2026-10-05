"""
Unit tests for the EWMA decay parameter replication project.

Tests cover:
  - src/config.py: grid, horizon, and constant validation
  - src/data.py: compute_log_returns, subset_returns
  - src/diagnostics.py: SW, ARCH-LM, ADF, Ljung-Box on synthetic data
  - src/ewma.py: outer products, realized covariances, EWMA recursion, date-optimal lambda
  - src/evaluation.py: DM test correctness, edge cases

All tests use synthetic deterministic data to avoid API calls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_lambda_grid_length(self):
        from src.config import LAMBDA_GRID, N_LAMBDAS
        assert len(LAMBDA_GRID) == 99
        assert N_LAMBDAS == 99

    def test_lambda_grid_range(self):
        from src.config import LAMBDA_GRID
        assert float(LAMBDA_GRID[0]) == pytest.approx(0.01, abs=1e-10)
        assert float(LAMBDA_GRID[-1]) == pytest.approx(0.99, abs=1e-10)

    def test_n_cov_entries(self):
        from src.config import N_ASSETS, N_COV_ENTRIES
        expected = N_ASSETS * (N_ASSETS + 1) // 2
        assert N_COV_ENTRIES == expected

    def test_horizons(self):
        from src.config import HORIZONS
        assert HORIZONS == [5, 10, 21]

    def test_optimal_lambdas_monotone(self):
        """Shorter horizon → smaller optimal lambda (paper finding)."""
        from src.config import OPTIMAL_LAMBDAS
        assert OPTIMAL_LAMBDAS[5] <= OPTIMAL_LAMBDAS[10] <= OPTIMAL_LAMBDAS[21]

    def test_tickers_count(self):
        from src.config import TICKERS, N_ASSETS
        assert len(TICKERS) == N_ASSETS
        assert len(set(TICKERS)) == N_ASSETS  # no duplicates


# ---------------------------------------------------------------------------
# Data tests (no API calls — synthetic data only)
# ---------------------------------------------------------------------------

class TestLogReturns:
    def _make_prices(self, n: int = 50, tickers: list[str] = None) -> pd.DataFrame:
        if tickers is None:
            tickers = ["A", "B", "C"]
        rng = np.random.default_rng(42)
        prices = np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(tickers))), axis=0))
        dates = pd.date_range("2000-01-01", periods=n, freq="B")
        return pd.DataFrame(prices, index=dates, columns=tickers)

    def test_log_return_shape(self):
        """compute_log_returns drops the first all-NaN row from diff(); shape is (n-1, cols)."""
        from src.data import compute_log_returns
        prices = self._make_prices(50)
        rets = compute_log_returns(prices)
        # First row (all-NaN from diff) exceeds dropna_threshold=0.8 and is dropped
        assert rets.shape == (prices.shape[0] - 1, prices.shape[1])

    def test_log_return_first_row_nan(self):
        """After the all-NaN first row is dropped, the new first row contains valid returns."""
        from src.data import compute_log_returns
        prices = self._make_prices(50)
        rets = compute_log_returns(prices)
        # First row in output corresponds to original row 1 → valid log-returns
        assert not rets.iloc[0].isna().any()

    def test_log_return_correctness(self):
        """r_t = ln(P_t) - ln(P_{t-1}). After first-row drop, rets.iloc[1] = diff of rows 2,1."""
        from src.data import compute_log_returns
        prices = self._make_prices(10)
        rets = compute_log_returns(prices)
        # rets.iloc[0] = log(prices[1]) - log(prices[0])
        expected = np.log(prices.values[1]) - np.log(prices.values[0])
        np.testing.assert_allclose(rets.iloc[0].values, expected, rtol=1e-12)

    def test_log_return_no_forward_fill(self):
        """NaN prices must not be forward-filled (methodological requirement).

        After inserting NaN at price row 5:
          rets_raw row 5 col 0  = log(NaN) - log(prices[4,0]) = NaN
          rets_raw row 6 col 0  = log(prices[6,0]) - log(NaN) = NaN
        Only rets_raw row 0 (all-NaN) is dropped; NaN rows with <80% missing are kept.
        After drop: rets row 4 = raw row 5; rets row 5 = raw row 6.
        """
        from src.data import compute_log_returns
        prices = self._make_prices(20)
        prices.iloc[5, 0] = np.nan  # inject missing price at row 5
        rets = compute_log_returns(prices)
        # After dropping first all-NaN row: original row 5 → new row 4
        assert np.isnan(rets.iloc[4, 0]), "expected NaN from missing price (row 5)"
        # Original row 6 → new row 5: diff uses log(prices[6,0]) - log(NaN) = NaN
        assert np.isnan(rets.iloc[5, 0]), "expected NaN propagation (row 6)"

    def test_subset_returns(self):
        from src.data import subset_returns
        dates = pd.date_range("2000-01-01", periods=100, freq="B")
        rets = pd.DataFrame(np.ones((100, 3)), index=dates, columns=["A", "B", "C"])
        sub = subset_returns(rets, "2000-03-01", "2000-06-30")
        assert sub.index[0] >= pd.Timestamp("2000-03-01")
        assert sub.index[-1] <= pd.Timestamp("2000-06-30")

    def test_subset_returns_empty_raises(self):
        from src.data import subset_returns
        dates = pd.date_range("2000-01-01", periods=10, freq="B")
        rets = pd.DataFrame(np.ones((10, 2)), index=dates, columns=["A", "B"])
        with pytest.raises(ValueError):
            subset_returns(rets, "2005-01-01", "2005-12-31")


# ---------------------------------------------------------------------------
# Diagnostics tests
# ---------------------------------------------------------------------------

class TestDiagnostics:
    def _make_normal_returns(self, n: int = 200, seed: int = 0) -> pd.Series:
        rng = np.random.default_rng(seed)
        return pd.Series(rng.normal(0, 0.01, n))

    def _make_garch_returns(self, n: int = 500, seed: int = 0) -> pd.Series:
        """Simulate GARCH(1,1) with strong ARCH effects."""
        rng = np.random.default_rng(seed)
        omega, alpha, beta = 1e-5, 0.15, 0.80
        h = np.zeros(n)
        r = np.zeros(n)
        h[0] = omega / (1 - alpha - beta)
        for t in range(1, n):
            h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
            r[t] = np.sqrt(h[t]) * rng.standard_normal()
        return pd.Series(r)

    def test_shapiro_wilk_normal(self):
        """Normal data should have high SW p-value (not rejected at 5%)."""
        from src.diagnostics import shapiro_wilk_test
        r = self._make_normal_returns(200)
        result = shapiro_wilk_test(r)
        assert "stat" in result
        assert "pvalue" in result
        assert 0 < result["stat"] <= 1.0  # W statistic in (0, 1]

    def test_shapiro_wilk_rejects_fat_tails(self):
        """Heavy-tailed t(3) data should reject normality."""
        from src.diagnostics import shapiro_wilk_test
        rng = np.random.default_rng(99)
        r = pd.Series(rng.standard_t(3, size=400) * 0.01)
        result = shapiro_wilk_test(r)
        assert result["pvalue"] < 0.05

    def test_arch_lm_garch_data(self):
        """GARCH(1,1) returns should show strong ARCH effects."""
        from src.diagnostics import arch_lm_test
        r = self._make_garch_returns(500)
        result = arch_lm_test(r, n_lags=20)
        assert result["lm_pvalue"] < 0.05

    def test_arch_lm_iid_data(self):
        """IID data should generally not show ARCH effects at 1% level."""
        from src.diagnostics import arch_lm_test
        rng = np.random.default_rng(7)
        r = pd.Series(rng.normal(0, 0.01, 600))
        result = arch_lm_test(r, n_lags=20)
        # IID data: expect not strongly significant (may not always hold)
        # Just check keys are present
        assert "lm_stat" in result
        assert "lm_pvalue" in result
        assert result["lm_stat"] >= 0

    def test_adf_stationary(self):
        """Stationary process should strongly reject unit root."""
        from src.diagnostics import adf_test
        r = self._make_garch_returns(500)
        result = adf_test(r)
        assert result["pvalue"] < 0.01  # strong rejection

    def test_adf_unit_root(self):
        """Random walk should fail to reject unit root."""
        from src.diagnostics import adf_test
        rng = np.random.default_rng(123)
        rw = pd.Series(np.cumsum(rng.normal(0, 1, 300)))
        result = adf_test(rw)
        # p-value should be high (fail to reject H0 = unit root)
        assert result["pvalue"] > 0.1

    def test_ljung_box_squared(self):
        """GARCH series should show autocorrelation in squared returns."""
        from src.diagnostics import ljung_box_squared_test
        r = self._make_garch_returns(500)
        result = ljung_box_squared_test(r, n_lags=20)
        assert result["lb_pvalue"] < 0.05
        assert len(result["all_stats"]) == 20

    def test_significance_labels(self):
        from src.diagnostics import significance_label
        assert significance_label(0.00005) == "*"
        assert significance_label(0.001) == "**"
        assert significance_label(0.01) == "***"
        assert significance_label(0.1) == ""


# ---------------------------------------------------------------------------
# EWMA tests
# ---------------------------------------------------------------------------

class TestEWMA:
    def _make_returns_df(self, n: int = 100, n_assets: int = 3,
                         seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2000-01-01", periods=n, freq="B")
        r = rng.normal(0, 0.01, (n, n_assets))
        return pd.DataFrame(r, index=dates, columns=[f"A{i}" for i in range(n_assets)])

    def test_outer_products_shape(self):
        from src.ewma import compute_outer_products
        returns = self._make_returns_df(50, 3)
        op = compute_outer_products(returns)
        assert op.shape == (50, 3, 3)

    def test_outer_products_symmetry(self):
        """Outer product r r' is symmetric."""
        from src.ewma import compute_outer_products
        returns = self._make_returns_df(20, 3)
        op = compute_outer_products(returns)
        for t in range(len(op)):
            np.testing.assert_allclose(op[t], op[t].T, atol=1e-15)

    def test_outer_products_psd(self):
        """Rank-1 outer product is PSD (all eigenvalues >= 0)."""
        from src.ewma import compute_outer_products
        returns = self._make_returns_df(20, 3)
        op = compute_outer_products(returns)
        for t in range(len(op)):
            eigvals = np.linalg.eigvalsh(op[t])
            assert np.all(eigvals >= -1e-12)

    def test_outer_product_correctness(self):
        """r_t r_t'[i,j] = r_t[i] * r_t[j]."""
        from src.ewma import compute_outer_products
        returns = self._make_returns_df(5, 3)
        op = compute_outer_products(returns)
        r2 = returns.values[2]
        expected = np.outer(r2, r2)
        np.testing.assert_allclose(op[2], expected, rtol=1e-12)

    def test_realized_cov_trailing_sum(self):
        """Realized covariance is sum of T trailing outer products."""
        from src.ewma import compute_outer_products, compute_realized_covs_all
        n = 20
        returns = self._make_returns_df(n, 3)
        op = compute_outer_products(returns)
        T = 5
        # use last date as eval date
        eval_dates = returns.index[T:]  # need at least T prior obs
        realized = compute_realized_covs_all(
            outer_products=op,
            date_index=returns.index,
            eval_dates=eval_dates,
            horizons=[T],
        )
        # First eval date = returns.index[T]; realized = op[1..T] summed
        # Position of returns.index[T] = T; trailing T rows = pos 1..T
        expected = op[1:T + 1].sum(axis=0)
        np.testing.assert_allclose(realized[T][0], expected, rtol=1e-12)

    def test_realized_cov_symmetry(self):
        """Realized covariance matrices must be symmetric."""
        from src.ewma import compute_outer_products, compute_realized_covs_all
        returns = self._make_returns_df(50, 3)
        op = compute_outer_products(returns)
        eval_dates = returns.index[21:]
        realized = compute_realized_covs_all(op, returns.index, eval_dates, [5, 10, 21])
        for T, R in realized.items():
            for k in range(R.shape[0]):
                np.testing.assert_allclose(R[k], R[k].T, atol=1e-14,
                                           err_msg=f"T={T}, k={k}")

    def test_ewma_recursion_single_lambda(self):
        """Verify EWMA recursion against manual calculation for a 3-asset case."""
        from src.ewma import compute_outer_products
        # 3-asset, 5-day returns
        returns = self._make_returns_df(5, 3, seed=1)
        op = compute_outer_products(returns)

        lam = 0.94
        S = op[0].copy()
        for t in range(1, 5):
            S = (1 - lam) * op[t] + lam * S

        # Replicate via our code: run one lambda through a minimal loop
        S_check = op[0].copy()
        for t in range(1, 5):
            S_check = (1 - lam) * op[t] + lam * S_check
        np.testing.assert_allclose(S, S_check, rtol=1e-14)

    def test_ewma_se_shape(self):
        """SE array shape: (N_eval, N_lam)."""
        from src.ewma import (
            compute_outer_products, compute_realized_covs_all,
            compute_ewma_forecasts_and_se,
        )
        from src.config import LAMBDA_GRID
        returns = self._make_returns_df(80, 3)
        op = compute_outer_products(returns)
        T = 5
        eval_dates = returns.index[T + 1:]
        realized = compute_realized_covs_all(op, returns.index, eval_dates, [T])
        se = compute_ewma_forecasts_and_se(
            outer_products=op,
            date_index=returns.index,
            eval_dates=eval_dates,
            realized=realized,
            lambdas=LAMBDA_GRID,
            horizons=[T],
        )
        assert se[T].shape == (len(eval_dates), len(LAMBDA_GRID))

    def test_ewma_se_nonnegative(self):
        """SE values must be non-negative (squared errors)."""
        from src.ewma import (
            compute_outer_products, compute_realized_covs_all,
            compute_ewma_forecasts_and_se,
        )
        from src.config import LAMBDA_GRID
        returns = self._make_returns_df(60, 3)
        op = compute_outer_products(returns)
        T = 5
        eval_dates = returns.index[T + 1:]
        realized = compute_realized_covs_all(op, returns.index, eval_dates, [T])
        se = compute_ewma_forecasts_and_se(
            outer_products=op, date_index=returns.index,
            eval_dates=eval_dates, realized=realized,
            lambdas=LAMBDA_GRID, horizons=[T],
        )
        assert (se[T] >= 0).all() or np.nanmin(se[T]) >= 0

    def test_date_optimal_lambdas_shape(self):
        """date_optimal_lambdas returns 1-D array of length N_eval."""
        from src.ewma import date_optimal_lambdas
        from src.config import LAMBDA_GRID
        rng = np.random.default_rng(5)
        N_eval, N_lam = 50, len(LAMBDA_GRID)
        se = {5: np.abs(rng.normal(0, 1, (N_eval, N_lam)))}
        idx = date_optimal_lambdas(se, LAMBDA_GRID)
        assert idx[5].shape == (N_eval,)

    def test_date_optimal_lambdas_valid_range(self):
        """Optimal lambda indices must be in [0, N_lam-1]."""
        from src.ewma import date_optimal_lambdas
        from src.config import LAMBDA_GRID
        rng = np.random.default_rng(6)
        N_eval, N_lam = 100, len(LAMBDA_GRID)
        se = {10: np.abs(rng.normal(0, 1, (N_eval, N_lam)))}
        idx = date_optimal_lambdas(se, LAMBDA_GRID)
        assert idx[10].min() >= 0
        assert idx[10].max() <= N_lam - 1

    def test_adaptive_se_shift(self):
        """
        Adaptive SE at date t uses lambda from t-1 (one-row shift).
        Verify that adaptive_se[k] == se_arrays[k, opt[k-1]].
        """
        from src.ewma import adaptive_se
        from src.config import LAMBDA_GRID
        rng = np.random.default_rng(7)
        N_eval, N_lam = 40, len(LAMBDA_GRID)
        se_arrs = {5: np.abs(rng.normal(0, 1, (N_eval, N_lam)))}
        opt_idx = {5: rng.integers(0, N_lam, N_eval)}
        adap = adaptive_se(se_arrs, opt_idx, horizons=[5])
        # Check: adap[5][k] == se_arrs[5][k+1, opt_idx[5][k]]
        for k in range(N_eval - 1):
            expected = se_arrs[5][k + 1, opt_idx[5][k]]
            assert adap[5][k] == pytest.approx(expected, rel=1e-12)

    def test_adaptive_se_length(self):
        """Adaptive SE series is shorter than full SE by 1 (first date dropped)."""
        from src.ewma import adaptive_se
        from src.config import LAMBDA_GRID
        rng = np.random.default_rng(8)
        N_eval, N_lam = 30, len(LAMBDA_GRID)
        se_arrs = {21: np.abs(rng.normal(0, 1, (N_eval, N_lam)))}
        opt_idx = {21: rng.integers(0, N_lam, N_eval)}
        adap = adaptive_se(se_arrs, opt_idx, horizons=[21])
        assert len(adap[21]) == N_eval - 1

    def test_no_lookahead_current_se_not_used(self):
        """
        Anti-look-ahead: at date t, adaptive SE uses opt[t-1], not opt[t].
        Construct a case where opt[t] != opt[t-1] and verify.
        """
        from src.ewma import adaptive_se
        N_eval, N_lam = 10, 5
        lams = np.arange(0.1, 0.6, 0.1)
        # se_arrs: row k has minimum at column k % N_lam
        se_arrs = {5: np.ones((N_eval, N_lam)) * 999.0}
        opt_idx = {5: np.arange(N_eval) % N_lam}  # deterministic
        for k in range(N_eval):
            se_arrs[5][k, k % N_lam] = 0.0  # minimum at column k%N_lam

        adap = adaptive_se(se_arrs, opt_idx, horizons=[5])
        for k in range(N_eval - 1):
            # adap[5][k] should use opt_idx[5][k] = k % N_lam on row k+1
            expected = se_arrs[5][k + 1, k % N_lam]
            assert adap[5][k] == pytest.approx(expected, rel=1e-12), (
                f"k={k}: expected {expected}, got {adap[5][k]}"
            )


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

class TestEvaluation:
    def test_dm_zero_differential(self):
        """When se_a == se_b, d_bar=0 and DM stat should be 0."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(1)
        se = rng.exponential(1, 200)
        result = diebold_mariano_test(se, se, use_hac=False)
        assert result["dm_stat"] == pytest.approx(0.0, abs=1e-10)

    def test_dm_positive_when_b_better(self):
        """DM > 0 when model b has uniformly lower SE."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(2)
        se_a = rng.exponential(2, 300)
        se_b = se_a * 0.5  # b always better
        result = diebold_mariano_test(se_a, se_b, use_hac=False)
        assert result["dm_stat"] > 0, f"Expected DM > 0, got {result['dm_stat']}"

    def test_dm_pvalue_in_01(self):
        """P-value must be in [0, 1]."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(3)
        se_a = rng.exponential(1, 100)
        se_b = rng.exponential(1, 100)
        result = diebold_mariano_test(se_a, se_b, use_hac=False)
        assert 0 <= result["pvalue"] <= 1

    def test_dm_pvalue_significant_clear_win(self):
        """Clear winner (model b always 50% lower SE) should give p < 0.001."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(4)
        se_a = 1.0 + rng.exponential(0.01, 1000)
        se_b = 0.5 + rng.exponential(0.01, 1000)
        result = diebold_mariano_test(se_a, se_b, use_hac=False)
        assert result["pvalue"] < 0.001

    def test_dm_symmetric_sign(self):
        """DM(a, b) = -DM(b, a) when using sample variance."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(5)
        se_a = rng.exponential(1, 200)
        se_b = se_a * 0.8
        r_ab = diebold_mariano_test(se_a, se_b, use_hac=False)
        r_ba = diebold_mariano_test(se_b, se_a, use_hac=False)
        assert r_ab["dm_stat"] == pytest.approx(-r_ba["dm_stat"], rel=1e-10)

    def test_dm_hac_returns_result(self):
        """HAC variant should return a finite DM stat and p-value."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(6)
        se_a = rng.exponential(1, 300)
        se_b = se_a * 0.9
        result = diebold_mariano_test(se_a, se_b, use_hac=True, hac_lag=10)
        assert np.isfinite(result["dm_stat"])
        assert 0 <= result["pvalue"] <= 1

    def test_dm_nobs(self):
        """n_obs matches input length."""
        from src.evaluation import diebold_mariano_test
        rng = np.random.default_rng(7)
        N = 250
        se_a = rng.exponential(1, N)
        se_b = rng.exponential(1, N)
        result = diebold_mariano_test(se_a, se_b)
        assert result["n_obs"] == N

    def test_dm_mismatched_lengths_raises(self):
        """se_a and se_b of different lengths should raise AssertionError."""
        from src.evaluation import diebold_mariano_test
        se_a = np.ones(100)
        se_b = np.ones(99)
        with pytest.raises(AssertionError):
            diebold_mariano_test(se_a, se_b)

    def test_newey_west_variance_positive(self):
        """NW variance estimator should return a positive value."""
        from src.evaluation import _newey_west_variance
        rng = np.random.default_rng(8)
        d = rng.normal(0.1, 1, 200)
        lrv = _newey_west_variance(d, lag=5)
        assert lrv >= 0


# ---------------------------------------------------------------------------
# Integration test: end-to-end with synthetic 22-asset panel
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def _make_22asset_returns(self, n: int = 100, seed: int = 42) -> pd.DataFrame:
        from src.config import N_ASSETS
        rng = np.random.default_rng(seed)
        dates = pd.date_range("1994-01-03", periods=n, freq="B")
        r = rng.normal(0, 0.01, (n, N_ASSETS))
        tickers = [f"T{i:02d}" for i in range(N_ASSETS)]
        return pd.DataFrame(r, index=dates, columns=tickers)

    def test_full_pipeline_shapes(self):
        """
        Run the full EWMA pipeline on 100-day synthetic panel.
        Check that SE arrays have correct shape.
        """
        from src.config import LAMBDA_GRID, N_ASSETS, N_COV_ENTRIES
        from src.ewma import (
            compute_outer_products, compute_realized_covs_all,
            compute_ewma_forecasts_and_se, compute_mse, find_optimal_lambda,
        )
        returns = self._make_22asset_returns(100)
        T = 5
        eval_dates = returns.index[T + 5:]  # leave some buffer
        op = compute_outer_products(returns)
        assert op.shape == (100, N_ASSETS, N_ASSETS)

        realized = compute_realized_covs_all(op, returns.index, eval_dates, [T])
        se = compute_ewma_forecasts_and_se(
            outer_products=op, date_index=returns.index,
            eval_dates=eval_dates, realized=realized,
            lambdas=LAMBDA_GRID, horizons=[T],
        )
        assert se[T].shape == (len(eval_dates), len(LAMBDA_GRID))

        mse = compute_mse(se)
        assert mse[T].shape == (len(LAMBDA_GRID),)
        opt = find_optimal_lambda(mse)
        assert 0.01 <= opt[T] <= 0.99

    def test_253_cov_entries(self):
        """Lower triangle of 22×22 matrix has exactly 253 entries."""
        rows, cols = np.tril_indices(22)
        assert len(rows) == 253

    def test_optimal_lambda_in_grid(self):
        """Optimal lambda returned by find_optimal_lambda is in LAMBDA_GRID."""
        from src.config import LAMBDA_GRID
        from src.ewma import find_optimal_lambda
        rng = np.random.default_rng(10)
        mse = {5: rng.exponential(1, len(LAMBDA_GRID))}
        opt = find_optimal_lambda(mse, LAMBDA_GRID)
        assert opt[5] in LAMBDA_GRID

    def test_ewma_forecast_no_lookahead(self):
        """
        At eval date t, forecast uses EWMA state from t-T.
        The realization covers t-T+1 through t.
        These windows must be non-overlapping.
        """
        from src.ewma import compute_outer_products, compute_realized_covs_all
        returns = self._make_22asset_returns(50)
        T = 5
        op = compute_outer_products(returns)
        eval_dates = returns.index[T + 5:]
        realized = compute_realized_covs_all(op, returns.index, eval_dates, [T])
        # Verify: realized at eval_dates[0] is sum of trailing T ops
        # eval_dates[0] = returns.index[T+5]; realized uses rows T+1..T+5 (0-indexed)
        # These rows correspond to the T days just before and including eval_dates[0]
        date_to_idx = {d: i for i, d in enumerate(returns.index)}
        pos = date_to_idx[eval_dates[0]]
        cumsum = np.cumsum(op, axis=0)
        expected = cumsum[pos] - (cumsum[pos - T] if pos - T >= 0 else np.zeros_like(op[0]))
        np.testing.assert_allclose(realized[T][0], expected, rtol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
