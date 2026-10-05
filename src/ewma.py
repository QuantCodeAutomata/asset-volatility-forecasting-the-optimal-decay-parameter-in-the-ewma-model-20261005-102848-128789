"""
EWMA covariance matrix estimation and forecast generation.

Implements the multivariate EWMA model from the paper (Section 2.2 and 3.3):

  Recursive update (Eq. 4 / Section 2.2):
    S_{t+1}(lambda) = (1-lambda) * r_t r_t' + lambda * S_t

  Scaling to horizon T (Section 3.3):
    C_hat_{t_T}(lambda) = T * S_{t-T+1}

  Realized covariance at date t (Section 2.1, Eq. 3):
    C_{t_T} = sum_{k=0}^{T-1} r_{t-k} r_{t-k}'

where t indexes business days and r_t is the 22-dimensional return vector.

Implementation details:
  - EWMA is initialized recursively from the first available return in 1994.
  - For evaluation at date t: forecast uses EWMA state built at t-T
    (T business days before t), which is strictly prior to the realization
    window t-T+1 to t. This prevents look-ahead bias.
  - All 99 lambda values are updated simultaneously using broadcasting
    over axis 0 of a (99, 22, 22) state tensor.
  - A circular buffer of length max(T)+1 stores recent EWMA states to
    retrieve the T-day lagged state without storing the full history.

Custom implementation — Context7 found no library equivalent for the paper's
specific multivariate common-lambda EWMA grid search (paper Eq. 4–8).
"""
from __future__ import annotations

import logging
from collections import deque

import numpy as np
import pandas as pd

from src.config import (
    HORIZONS,
    LAMBDA_GRID,
    N_ASSETS,
    N_COV_ENTRIES,
)

logger = logging.getLogger(__name__)

_TRIL_ROWS, _TRIL_COLS = np.tril_indices(N_ASSETS)  # 253 unique entries (lower triangle)
assert len(_TRIL_ROWS) == N_COV_ENTRIES, (
    f"Expected {N_COV_ENTRIES} lower-triangle entries, "
    f"got {len(_TRIL_ROWS)}"
)


# ---------------------------------------------------------------------------
# Realized covariance helpers
# ---------------------------------------------------------------------------

def compute_outer_products(returns: pd.DataFrame) -> np.ndarray:
    """
    Compute the outer product r_t r_t' for every row.

    Parameters
    ----------
    returns:
        (N_days, N_assets) DataFrame of log returns.

    Returns
    -------
    np.ndarray of shape (N_days, N_assets, N_assets).
    """
    r = returns.to_numpy(dtype=np.float64)  # (N, 22)
    # Vectorized outer products via einsum: (N,22,22)
    op = np.einsum("ti,tj->tij", r, r)
    return op


def compute_realized_covs_all(
    outer_products: np.ndarray,
    date_index: pd.DatetimeIndex,
    eval_dates: pd.DatetimeIndex,
    horizons: list[int] = HORIZONS,
) -> dict[int, np.ndarray]:
    """
    Compute realized T-day covariance matrices for each evaluation date.

    For each eval date t and horizon T:
        C_{t_T} = sum_{k=0}^{T-1} r_{t-k} r_{t-k}'
                = outer_products[i] + ... + outer_products[i-T+1]

    where i is the positional index of eval date t in date_index.

    This uses cumulative sums for O(1) per window lookup (O(N) total).

    Parameters
    ----------
    outer_products:
        (N_total_days, N_assets, N_assets) array.
    date_index:
        Full sorted DatetimeIndex corresponding to outer_products rows.
    eval_dates:
        Evaluation dates (subset of date_index).
    horizons:
        List of forecast horizons T.

    Returns
    -------
    dict mapping T → np.ndarray of shape (N_eval, N_assets, N_assets).
    """
    N, A = outer_products.shape[0], outer_products.shape[1]
    assert outer_products.shape == (N, A, A)

    # Cumulative sum: cumsum[i] = sum of outer_products[0:i] (cumsum[0] = 0)
    cumsum = np.zeros((N + 1, A, A), dtype=np.float64)
    np.cumsum(outer_products, axis=0, out=cumsum[1:])

    # Map eval_dates to positions in date_index
    date_to_idx = {d: i for i, d in enumerate(date_index)}
    eval_positions = np.array([date_to_idx[d] for d in eval_dates], dtype=np.int64)

    realized = {}
    for T in horizons:
        R = np.empty((len(eval_dates), A, A), dtype=np.float64)
        for k, pos in enumerate(eval_positions):
            if pos < T:
                raise ValueError(
                    f"Eval date {eval_dates[k]} (pos={pos}) has fewer than "
                    f"T={T} preceding returns available."
                )
            # Trailing T-day sum: returns from pos-T+1 to pos (inclusive)
            # cumsum[pos+1] - cumsum[pos-T+1] = sum of rows pos-T+1..pos
            R[k] = cumsum[pos + 1] - cumsum[pos - T + 1]
        realized[T] = R
        logger.info(
            "Realized covariances computed: T=%d, shape=%s", T, R.shape
        )
    return realized


# ---------------------------------------------------------------------------
# EWMA forecast generation
# ---------------------------------------------------------------------------

def compute_ewma_forecasts_and_se(
    outer_products: np.ndarray,
    date_index: pd.DatetimeIndex,
    eval_dates: pd.DatetimeIndex,
    realized: dict[int, np.ndarray],
    lambdas: np.ndarray = LAMBDA_GRID,
    horizons: list[int] = HORIZONS,
) -> dict[int, np.ndarray]:
    """
    Compute per-date squared errors SE_t(lambda) for all lambdas and horizons.

    For each evaluation date t and horizon T:
      - EWMA forecast uses state S_{t-T}: EWMA matrix built at t-T
        (T business days before t), using all history up to t-T.
      - C_hat_{t_T} = T * S_{t-T}
      - SE_t,T(lambda) = sum_{i,j: j<=i} (C_hat[i,j] - C_realized[i,j])^2

    The EWMA update is applied simultaneously for all 99 lambdas using
    axis-0 broadcasting over a (99, 22, 22) state tensor.

    A circular buffer of depth max(T)+2 stores recent states so that the
    T-business-day lagged state can be retrieved without full-history storage.

    Parameters
    ----------
    outer_products:
        (N_total, N_assets, N_assets) array of r_t r_t' outer products.
    date_index:
        Full sorted DatetimeIndex corresponding to outer_products rows.
    eval_dates:
        Business days in the evaluation period (Jan 3, 2000 – Dec 31, 2020).
    realized:
        Output of compute_realized_covs_all: T → (N_eval, 22, 22).
    lambdas:
        1-D array of candidate decay parameters (default: 99 values 0.01–0.99).
    horizons:
        List of forecast horizons T.

    Returns
    -------
    dict mapping T → np.ndarray of shape (N_eval, N_lambdas).
        Each entry [k, m] is SE at eval_dates[k] for lambda m.
    """
    N_total = len(outer_products)
    N_lam = len(lambdas)
    N_assets = outer_products.shape[1]
    max_T = max(horizons)

    # Map dates to positions
    date_to_idx = {d: i for i, d in enumerate(date_index)}
    eval_set = set(eval_dates)
    eval_to_eidx = {d: k for k, d in enumerate(eval_dates)}

    # Pre-compute lambda column/row vectors for broadcasting
    # lam_col: (N_lam, 1, 1) for broadcasting with (N_assets, N_assets)
    lam = lambdas[:, None, None].astype(np.float64)  # (L, 1, 1)
    one_minus_lam = 1.0 - lam                         # (L, 1, 1)

    # Initialize EWMA states: (N_lam, N_assets, N_assets)
    # Use first outer product as initial state
    S = np.zeros((N_lam, N_assets, N_assets), dtype=np.float64)
    S[:] = outer_products[0][None, :, :]  # broadcast across all lambdas

    # Circular buffer: stores (N_lam, N_assets, N_assets) states
    buf_size = max_T + 2
    buffer = [None] * buf_size  # list of (N_lam, 22, 22) arrays
    buffer[0 % buf_size] = S.copy()

    # Pre-allocate SE arrays
    se_arrays: dict[int, np.ndarray] = {
        T: np.full((len(eval_dates), N_lam), np.nan, dtype=np.float64)
        for T in horizons
    }

    # Compute tril indices for the actual asset dimension (may differ from N_ASSETS in tests)
    if N_assets == N_ASSETS:
        tri_r, tri_c = _TRIL_ROWS, _TRIL_COLS  # use cached module-level indices
    else:
        tri_r, tri_c = np.tril_indices(N_assets)

    logger.info(
        "Starting EWMA forward pass: %d days, %d lambdas, horizons %s",
        N_total, N_lam, horizons
    )

    for i in range(1, N_total):
        op = outer_products[i]  # (22, 22)
        # Recursive EWMA update for all lambdas simultaneously
        S = one_minus_lam * op[None, :, :] + lam * S  # (L, 22, 22)

        # Store state in circular buffer at position i
        buf_idx = i % buf_size
        buffer[buf_idx] = S.copy()

        # Check if any eval date needs S[i] as a T-day lagged state
        curr_date = date_index[i]
        if curr_date in eval_set:
            eidx = eval_to_eidx[curr_date]
            c_real_all = {T: realized[T][eidx] for T in horizons}  # each (22,22)

            for T in horizons:
                lag_i = i - T  # position of the T-day lagged state
                if lag_i < 0:
                    logger.warning(
                        "Eval date %s: lag position %d < 0 for T=%d, skipping.",
                        curr_date, lag_i, T
                    )
                    continue
                lag_buf_idx = lag_i % buf_size
                S_lag = buffer[lag_buf_idx]  # (L, 22, 22)
                if S_lag is None:
                    logger.warning(
                        "Eval date %s: buffer slot %d not yet filled for T=%d.",
                        curr_date, lag_buf_idx, T
                    )
                    continue

                # Forecast: C_hat = T * S_lag  → shape (L, 22, 22)
                C_hat = T * S_lag  # (L, 22, 22)

                # Realized covariance: (22, 22)
                C_real = c_real_all[T]

                # SE = sum over lower triangle of (C_hat - C_real)^2
                # Extract lower-triangle elements: (L, 253)
                diff = C_hat[:, tri_r, tri_c] - C_real[tri_r, tri_c][None, :]
                se = np.sum(diff ** 2, axis=1)  # (L,)
                se_arrays[T][eidx] = se

        if (i % 1000) == 0:
            logger.info("  EWMA pass: day %d / %d", i, N_total)

    logger.info("EWMA forward pass complete.")
    return se_arrays


def compute_mse(se_arrays: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """
    Average the per-date squared errors to obtain MSE for each lambda.

    Parameters
    ----------
    se_arrays:
        T → (N_eval, N_lam) SE arrays from compute_ewma_forecasts_and_se.

    Returns
    -------
    dict T → 1-D ndarray of length N_lam containing MSE_T(lambda).
    """
    mse = {}
    for T, se in se_arrays.items():
        n_valid = (~np.isnan(se)).all(axis=1).sum()
        mse[T] = np.nanmean(se, axis=0)
        logger.info(
            "MSE T=%d: %d valid windows, optimal lambda=%.2f (MSE=%.6f)",
            T, n_valid, LAMBDA_GRID[np.argmin(mse[T])], np.min(mse[T])
        )
    return mse


def find_optimal_lambda(mse: dict[int, np.ndarray],
                        lambdas: np.ndarray = LAMBDA_GRID) -> dict[int, float]:
    """
    Return the full-sample optimal lambda for each horizon.

    Parameters
    ----------
    mse:
        T → 1-D MSE array (length N_lambdas).
    lambdas:
        Lambda grid.

    Returns
    -------
    dict T → optimal lambda value.
    """
    return {T: float(lambdas[np.argmin(mse[T])]) for T in mse}


def date_optimal_lambdas(
    se_arrays: dict[int, np.ndarray],
    lambdas: np.ndarray = LAMBDA_GRID,
) -> dict[int, np.ndarray]:
    """
    For each date and horizon, find the ex-post optimal lambda.

    lambda_t,T* = argmin_lambda SE_t,T(lambda)

    Tie rule: select the smallest lambda index (lowest lambda value) among ties.
    numpy.argmin returns the first (lowest-index, i.e., lowest lambda) occurrence.

    Parameters
    ----------
    se_arrays:
        T → (N_eval, N_lam) SE arrays.
    lambdas:
        Lambda grid (length N_lam).

    Returns
    -------
    dict T → 1-D int array of length N_eval containing optimal lambda index.
    """
    optimal_idx: dict[int, np.ndarray] = {}
    for T, se in se_arrays.items():
        idx = np.argmin(se, axis=1)  # (N_eval,) smallest-lambda tie rule
        optimal_idx[T] = idx
        logger.info(
            "Date-optimal lambda T=%d: min=%.2f, max=%.2f, median=%.2f",
            T, lambdas[idx.min()], lambdas[idx.max()],
            np.median(lambdas[idx])
        )
    return optimal_idx


def adaptive_se(
    se_arrays: dict[int, np.ndarray],
    optimal_idx: dict[int, np.ndarray],
    horizons: list[int] = HORIZONS,
) -> dict[int, np.ndarray]:
    """
    Build the adaptive (one-date-lagged) squared error series.

    At date t, use the lambda that minimised SE at date t-1 (one business-day
    lag). The first date in the series is dropped because no prior optimal
    lambda exists.

    Parameters
    ----------
    se_arrays:
        T → (N_eval, N_lam) SE arrays.
    optimal_idx:
        T → (N_eval,) optimal lambda indices from date_optimal_lambdas.
    horizons:
        List of forecast horizons.

    Returns
    -------
    dict T → 1-D ndarray of length N_eval-1 (first date dropped).
    Each element is SE_adaptive at that date.
    """
    adaptive: dict[int, np.ndarray] = {}
    for T in horizons:
        se = se_arrays[T]      # (N_eval, N_lam)
        opt = optimal_idx[T]   # (N_eval,) indices

        # Lagged optimal index: for date t use opt[t-1]
        lagged_opt = opt[:-1]          # (N_eval-1,) indices from t-1
        se_from_t1 = se[1:]            # (N_eval-1, N_lam) SE at dates t=1..N-1

        # Gather SE at the adaptive lambda for each date
        n = len(lagged_opt)
        adap_se = se_from_t1[np.arange(n), lagged_opt]  # (N_eval-1,)
        adaptive[T] = adap_se
        logger.info(
            "Adaptive SE T=%d: %d dates, mean SE=%.6f",
            T, len(adap_se), np.nanmean(adap_se)
        )
    return adaptive
