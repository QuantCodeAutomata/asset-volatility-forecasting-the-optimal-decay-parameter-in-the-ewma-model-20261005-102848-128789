"""
Data loading and caching for the EWMA decay parameter study.

Downloads daily adjusted closing prices from Yahoo! Finance via yfinance,
aligns them into a balanced panel, and computes continuously compounded log
returns.

Data source: Yahoo! Finance (yfinance), matching the paper's stated source.
The Massive REST API was tested but has no coverage before 2004, which makes it
incompatible with the paper's 1994–2020 requirement. This is documented in
results/DEVIATIONS.md.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_END,
    DATA_START,
    TICKERS,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_PARQUET = DATA_DIR / "prices_adj_close.parquet"
RETURNS_PARQUET = DATA_DIR / "log_returns.parquet"


# ---------------------------------------------------------------------------
# Price download via Yahoo Finance
# ---------------------------------------------------------------------------

def download_prices(
    tickers: list[str] | None = None,
    start: str = DATA_START,
    end: str = DATA_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download or load cached adjusted closing prices from Yahoo! Finance.

    Missing prices are left as NaN (not forward-filled) to avoid artificial
    zero returns, as required by the methodology.

    Data source note: The Massive REST API has no coverage before ~2004 and
    therefore cannot supply the 1994–2020 data required by the paper. Yahoo!
    Finance (yfinance) is used instead, which matches the paper's stated source.

    Parameters
    ----------
    tickers:
        List of ticker symbols. Defaults to the paper's 22 stocks.
    start, end:
        Date range (inclusive). yfinance end is exclusive so we add one day.
    force_refresh:
        Re-download even if the cache exists.

    Returns
    -------
    pd.DataFrame with DatetimeIndex (trading dates) × ticker columns.
    """
    import yfinance as yf  # type: ignore[import]

    if tickers is None:
        tickers = TICKERS

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if PRICES_PARQUET.exists() and not force_refresh:
        logger.info("Loading prices from cache: %s", PRICES_PARQUET)
        prices = pd.read_parquet(PRICES_PARQUET)
        logger.info(
            "Cached prices: %d rows × %d tickers [%s to %s]",
            len(prices), prices.shape[1],
            prices.index[0].date(), prices.index[-1].date()
        )
        return prices

    logger.info("Downloading prices for %d tickers via Yahoo Finance ...", len(tickers))

    # yfinance end date is exclusive; add one day to include DATA_END
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    raw = yf.download(
        tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,   # True → 'Close' column is already adjusted
        progress=False,
        threads=True,
    )

    # Extract the adjusted close price
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        # Single ticker: raw is already the adjusted Close series
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices.index = pd.DatetimeIndex(prices.index)
    prices.index.name = "date"

    # Reorder columns to match TICKERS order; warn for any missing tickers
    missing_tickers = [t for t in tickers if t not in prices.columns]
    if missing_tickers:
        logger.warning(
            "Yahoo Finance returned no data for tickers: %s. "
            "These will be all-NaN columns.",
            missing_tickers,
        )
        for t in missing_tickers:
            prices[t] = np.nan

    prices = prices[tickers]

    # Validate
    n_missing = prices.isna().sum().sum()
    if n_missing > 0:
        logger.warning(
            "Downloaded prices contain %d missing values across %d tickers.",
            n_missing, int((prices.isna().any()).sum()),
        )
    assert prices.shape[1] == len(tickers), (
        f"Expected {len(tickers)} ticker columns, got {prices.shape[1]}"
    )
    assert len(prices) > 0, "Price DataFrame is empty after download."

    logger.info(
        "Download complete: %d rows × %d tickers [%s to %s]",
        len(prices), prices.shape[1],
        prices.index[0].date(), prices.index[-1].date(),
    )

    prices.to_parquet(PRICES_PARQUET)
    logger.info("Cached prices to %s", PRICES_PARQUET)
    return prices


# ---------------------------------------------------------------------------
# Log-return computation
# ---------------------------------------------------------------------------

def compute_log_returns(
    prices: pd.DataFrame,
    dropna_threshold: float = 0.8,
) -> pd.DataFrame:
    """
    Compute continuously compounded daily log returns.

    r_{i,t} = ln(P_{i,t} / P_{i,t-1})

    Parameters
    ----------
    prices:
        Adjusted closing price panel (dates × tickers). NaN means no trade.
    dropna_threshold:
        Drop rows where more than this fraction of tickers have NaN returns.

    Returns
    -------
    pd.DataFrame of log returns (same shape, first row all NaN by construction).
    """
    rets = np.log(prices).diff()
    # Drop days where too many tickers are missing
    frac_missing = rets.isna().sum(axis=1) / rets.shape[1]
    mask = frac_missing > dropna_threshold
    if mask.any():
        logger.warning(
            "Dropping %d rows with >%.0f%% missing returns.",
            mask.sum(), dropna_threshold * 100
        )
        rets = rets.loc[~mask]
    return rets


def load_returns(
    tickers: list[str] | None = None,
    start: str = DATA_START,
    end: str = DATA_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load or compute the full aligned log-return panel.

    Returns a balanced panel: only trading dates where all tickers have valid
    prices (common intersection).

    Parameters
    ----------
    tickers:
        List of ticker symbols. Defaults to the paper's 22 stocks.
    start, end:
        Date range for price download.
    force_refresh:
        Force re-download and re-computation.

    Returns
    -------
    pd.DataFrame of log returns: DatetimeIndex × ticker columns, no NaNs.
    """
    if tickers is None:
        tickers = TICKERS

    if RETURNS_PARQUET.exists() and not force_refresh:
        logger.info("Loading log returns from cache: %s", RETURNS_PARQUET)
        rets = pd.read_parquet(RETURNS_PARQUET)
        logger.info(
            "Cached returns: %d rows × %d tickers [%s to %s]",
            len(rets), rets.shape[1],
            rets.index[0].date(), rets.index[-1].date()
        )
        return rets

    prices = download_prices(tickers=tickers, start=start, end=end,
                             force_refresh=force_refresh)
    rets = compute_log_returns(prices)

    # Balanced panel: drop any date with at least one missing return
    n_before = len(rets)
    rets = rets.dropna(how="any")
    n_after = len(rets)
    if n_before != n_after:
        logger.info(
            "Balanced panel: dropped %d rows with any missing return "
            "(%d → %d rows).",
            n_before - n_after, n_before, n_after
        )

    assert rets.isna().sum().sum() == 0, "Return panel still has NaN values."
    assert len(rets) > 0, "Return panel is empty after alignment."
    assert set(rets.columns) == set(tickers), (
        f"Column mismatch: expected {sorted(tickers)}, "
        f"got {sorted(rets.columns)}"
    )

    logger.info(
        "Return panel ready: %d rows × %d tickers [%s to %s]",
        len(rets), rets.shape[1],
        rets.index[0].date(), rets.index[-1].date()
    )

    rets.to_parquet(RETURNS_PARQUET)
    logger.info("Cached returns to %s", RETURNS_PARQUET)
    return rets


# ---------------------------------------------------------------------------
# Subsets by date range
# ---------------------------------------------------------------------------

def subset_returns(
    returns: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Return a date-filtered slice of the return panel (inclusive on both ends).

    Parameters
    ----------
    returns:
        Full log-return panel.
    start, end:
        Inclusive date strings 'YYYY-MM-DD'.

    Returns
    -------
    Filtered pd.DataFrame.
    """
    mask = (returns.index >= start) & (returns.index <= end)
    subset = returns.loc[mask]
    if len(subset) == 0:
        raise ValueError(f"No returns between {start} and {end}.")
    return subset
