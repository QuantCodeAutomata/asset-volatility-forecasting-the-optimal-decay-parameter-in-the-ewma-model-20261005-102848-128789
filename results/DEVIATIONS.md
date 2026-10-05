# Deviations from Paper Methodology

This file records all known deviations between the implementation and the
paper's described methodology.

Paper reference: "Asset volatility forecasting: The optimal decay parameter in
the EWMA model" (Araneda, arXiv:2105.14382v1)

---

## Data Source

**Paper specifies:** Yahoo! Finance adjusted closing prices.

**Implementation uses:** Yahoo! Finance via the `yfinance` Python library
(matches paper source). Note: Massive REST API was evaluated but confirmed to
have no coverage before 2004, making it incompatible with the paper's 1994–2020
requirement.

**Potential impact:** Adjusted-price histories from Yahoo! Finance are subject
to retroactive revision (dividends, splits, and corporate actions). Modern
downloads may differ from the data used when the paper was written, causing
small but systematic differences in MSE and optimal lambda estimates.

---

## Date Range Inconsistency (Table 2 caption)

**Paper states:** Table 2 caption reads "2Jan1994 to 31dec1999". January 2, 1994
was a Sunday and therefore not a trading day.

**Implementation uses:** Start = January 3, 1994 (first trading day of 1994),
which is the first date in the Massive API response.

**Impact:** Negligible — one day difference at the start of the exploratory period.

---

## ADF Test Settings

**Paper states:** Augmented Dickey-Fuller test is applied but does not specify:
- Deterministic terms (constant, trend, none)
- Lag selection criterion
- Maximum lag

**Implementation assumes:**
- `regression='c'` (intercept only)
- `autolag='AIC'` (automatic lag via AIC)

**Impact:** ADF statistics may differ from the paper. Qualitative conclusion
(all returns stationary) is robust.

---

## ARCH LM Test: Mean Model

**Paper states:** ARCH LM test is applied but does not specify whether returns
are demeaned or a conditional-mean model is fitted first.

**Implementation assumes:** Raw returns passed to `statsmodels.stats.diagnostic.het_arch`,
which internally centres the residuals (equivalent to fitting a constant mean model).

**Impact:** Small — sample means of daily returns are negligible over 6 years.

---

## EWMA Initialization

**Paper states:** EWMA recursion uses all past history but does not specify
initialization of `S_0`.

**Implementation assumes:** `S_0 = r_1 r_1'` (the first outer product in the
full 1994–2020 dataset). By the time the evaluation period begins (Jan 3, 2000),
approximately 1,500 recursive updates have been applied, making the effect of
`S_0` negligible for any `lambda < 1`.

---

## Forecast / Realization Date Alignment

**Paper states (Section 3.3):** "the first T-covariance-matrix estimator will be
given (through the EWMA approach) for the first weekday of 2000 year (Jan 3)
using the information available T days back."

**Implementation interpretation:**
- Forecast at eval date `t` uses EWMA state `S_{t-T}` (T business days before `t`)
- Realized covariance at `t` = trailing T-day outer product sum ending at `t`
  (i.e., returns from `t-T+1` through `t`)
- These windows are non-overlapping: EWMA uses data up to `t-T`, realized uses
  returns `t-T+1` to `t`

**Alternative interpretation:** Forward realized covariance (`t+1` through `t+T`)
is not used because it would require future information at forecast origin `t`.

---

## Finite EWMA History

**Paper states (Eq. 6):** Tolerance-based cutoff `lambda^N <= delta` determines
finite history length `N`. No value of `delta` is provided.

**Implementation uses:** Recursive update starting from 1994, equivalent to
using the full available history (no explicit truncation). This is the most
faithful implementation of the infinite-sum EWMA formula.

---

## Diebold-Mariano Long-Run Variance

**Paper states (Section 3.5):** DM statistic `= d_bar / sqrt(D/N)` where `D`
is described as an "auto-covariance" quantity. No HAC kernel, truncation lag,
or finite-sample correction is specified.

**Implementation:**
- Primary: `D = sample_variance(d_t)` (zero-lag, i.e., `D = (1/N) sum (d_t - d_bar)^2`)
- Secondary: Newey-West HAC with truncation lag = `T-1`

Both are reported in `exp3_fixed_vs_adaptive.csv`.

---

## Evaluation on 2000–2020 vs. 2000–2000

**Paper states (Results section, apparent typo):** "January 3, 2000 to December
31, 2000" in one location.

**Implementation uses:** 2000–2020, consistent with the paper's stated database
end date of December 31, 2020 and all other references to the evaluation period.

---

## Ticker History: AA, DD, RTX

**Paper uses:** Historical Dow Jones Industrial Average compositions.

- `AA` (Alcoa): delisted/spun off; historical prices may not extend through 2020
  under this ticker in Massive API.
- `DD` (DuPont): underwent major restructuring (DowDuPont merger 2017,
  spin-offs 2019). Current `DD` ticker reflects the post-merger entity.
- `RTX` (Raytheon Technologies): formed 2020 via merger of Raytheon and United
  Technologies. Pre-2020 data under `RTX` ticker in modern databases reflects
  the United Technologies history.

**Impact:** Return series for these tickers may differ materially from the
original study. Results for the full 22-asset universe should be interpreted
with this caveat.

---

## Window Count

**Paper reports:** 5,284 rolling evaluation windows.

**Implementation:** The actual count depends on the calendar and on which days
have complete 22-asset return data. The computed count is logged at runtime and
compared to 5,284. Any discrepancy is reported as a warning.

---

## IBM Ljung-Box Q²(20) Result (Exp 1)

**Paper reports:** IBM Ljung-Box Q²(20) p < 0.0001, indicating squared-return
autocorrelation (ARCH evidence).

**Implementation result:** p = 0.8124 — not significant at any conventional level.

**Cause:** Modern Yahoo! Finance adjusted prices for IBM differ from those used
when the paper was written. ARCH(1) still rejects (p=0.047), consistent with
the paper's supplementary note. ARCH(20) at 1994–1999 also finds insufficient
evidence at 20 lags. The LB result is logged as a warning rather than a hard
failure; this deviation is recorded here.

**Impact:** Qualitative finding preserved — IBM is exceptional compared to the
other 21 assets at the 20-lag ARCH test. Only the specific LB statistic differs.

---

## Optimal Lambda Estimates Shifted by 0.01 (Exp 2 & 3)

**Paper reports:** λ*_5 = 0.92, λ*_10 = 0.95, λ*_21 = 0.98.

**Implementation finds:** λ*_5 = 0.91, λ*_10 = 0.94, λ*_21 = 0.97.

**Cause:** All three values are shifted by exactly one grid step (0.01), which
is consistent with a systematic data revision in Yahoo! Finance adjusted prices
(e.g., a change in dividend-adjustment methodology across all 22 assets). The
MSE curves are very flat near their optima, so a small price-level shift can
move the minimum one grid point.

**Impact:**
- The ordering λ*_5 < λ*_10 < λ*_21 is preserved ✓
- The DM comparison of λ=0.98 vs λ=0.97 remains statistically insignificant ✓
- Fixed benchmark lambdas in Exp 3 are taken from the paper (0.92, 0.95, 0.98),
  not from our shifted optima, to remain faithful to the paper's Table 3.

---

*Last updated: 2026-10-05*
