# Asset Volatility Forecasting: Optimal Decay Parameter in the EWMA Model

Replication of selected experiments from:

> "Asset volatility forecasting: The optimal decay parameter in the EWMA model"
> (arXiv:2105.14382v1)

## Overview

The paper investigates the optimal decay parameter λ in the multivariate EWMA
(Exponentially Weighted Moving Average) covariance model. It shows that:
1. The optimal λ depends on the forecast horizon (shorter horizons favor smaller λ)
2. A time-varying λ (using the preceding period's optimal value) yields significantly
   lower covariance forecast errors than any fixed λ

## Experiments

| ID    | Title | Method |
|-------|-------|--------|
| exp_1 | Exploratory diagnostics 1994–1999 | Shapiro-Wilk, ARCH LM, ADF tests |
| exp_2 | Full-sample EWMA optimization | MSE grid search over 99 λ values |
| exp_3 | Fixed vs time-varying lambda | Diebold-Mariano predictive accuracy test |

## Repository Structure

```
.
├── data/                      # Cached prices and returns (Parquet)
│   ├── prices_adj_close.parquet
│   ├── log_returns.parquet
│   └── se_array_T*.npy        # Cached SE arrays from exp_2
├── exp/                       # Experiment scripts
│   ├── exp_1.py
│   ├── exp_2.py
│   └── exp_3.py
├── src/                       # Core implementation
│   ├── config.py              # Paper-derived parameters
│   ├── data.py                # Data loading and return computation
│   ├── diagnostics.py         # Statistical tests (SW, ARCH LM, ADF)
│   ├── ewma.py                # EWMA covariance estimation
│   └── evaluation.py          # DM test and MSE evaluation
├── tests/
│   └── test_unit.py           # Unit tests (pytest)
├── results/
│   ├── RESULTS.md             # Summary of experiment outcomes
│   └── DEVIATIONS.md          # Methodology deviations from paper
├── reproduce.sh               # Entry point to run all experiments
├── requirements.txt
└── .env.example
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API access

```bash
cp .env.example .env
# Edit .env and set your MASSIVE_API_KEY
```

### 3. Run all experiments

```bash
bash reproduce.sh
```

### 4. Run a single experiment

```bash
bash reproduce.sh --exp 1    # Exploratory diagnostics
bash reproduce.sh --exp 2    # EWMA optimization
bash reproduce.sh --exp 3    # Adaptive vs fixed comparison
```

### 5. Run tests only

```bash
python -m pytest tests/ -v
```

## Data

Daily adjusted closing prices for 22 DJIA-related stocks:

`MMM, AXP, CAT, XOM, INTC, JPM, MRK, PFE, KO, DIS, VZ, AA, BA, DD, IBM,
JNJ, MCD, MSFT, PG, HD, RTX, WMT`

Period: January 3, 1994 – December 31, 2020
Source: Massive REST API (adjusted=True)

**Note:** The paper uses Yahoo Finance. Adjusted-price histories from Massive may
differ due to different corporate-action adjustments. See `results/DEVIATIONS.md`.

## EWMA Model

The one-day EWMA covariance update (paper Eq. 4):

```
S_{t+1}(λ) = (1-λ) * r_t r_t' + λ * S_t
```

Scaled to horizon T:

```
Ĉ_{t,T}(λ) = T * S_{t-T}
```

Realized T-day covariance:

```
C_{t,T} = Σ_{k=0}^{T-1} r_{t-k} r_{t-k}'
```

Squared error (lower triangle, 253 entries for 22 assets):

```
SE_{t,T}(λ) = Σ_{i≥j} (Ĉ_{t,T}[i,j] - C_{t,T}[i,j])^2
```

## Key Results

See `results/RESULTS.md` for detailed findings after running the experiments.

Paper-reported expected outcomes:
- λ*_5 = 0.92, λ*_10 = 0.95, λ*_21 = 0.98
- MSE: 0.001355, 0.004159, 0.01486 (fixed)
- MSE: 0.001160, 0.003056, 0.01136 (adaptive)
- DM stats: 3.214, 5.895, 5.174 (all significant)

## Dependencies

See `requirements.txt`. Key libraries:
- `numpy`, `pandas`: Data management
- `statsmodels`: ARCH LM, ADF, Ljung-Box tests
- `scipy`: Shapiro-Wilk test, normal CDF for DM test
- `matplotlib`: Visualization
- `massive`: Market data API
- `python-dotenv`: Environment configuration
