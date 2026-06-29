# Portfolio Risk Analytics Dashboard

## Overview

`portfolio-risk-analytics-dashboard` is a Python finance data science portfolio project for analysing investment portfolio performance, risk exposure, asset allocation, and optimisation strategies.

The project combines historical market data, portfolio mathematics, risk metrics, optimisation, and an interactive Streamlit dashboard. It is designed to be suitable for MSc Finance & Data Science applications, graduate finance/data analyst roles, fintech roles, investment analytics roles, and asset management interviews.

This dashboard is for educational and analytical purposes only. It does not provide investment advice or trading recommendations.

## Finance Problem Being Solved

Investors and finance teams need to understand how a portfolio performs, where risk is concentrated, how diversified the holdings are, and how allocation choices affect return and volatility. Raw price charts are not enough for professional analysis. A useful portfolio analytics tool should calculate metrics such as annualised return, volatility, Sharpe Ratio, drawdown, Value at Risk, Conditional Value at Risk, correlation, and asset-level risk contribution.

This project turns asset price data into a practical analytics workflow for portfolio monitoring and decision support.

## Target Users

- MSc Finance & Data Science applicants
- Graduate finance analysts
- Data analysts in fintech or asset management
- Investment analytics teams
- Wealth management analysts
- Risk analysts
- Portfolio reporting teams

## Dataset And Data Source

The project fetches historical adjusted close prices using `yfinance`. Version 1.0 now includes a dedicated market data pipeline that validates requested tickers, downloads adjusted close prices, caches the latest dataset, and records metadata about the data source.

Default tickers:

- AAPL
- MSFT
- AMZN
- JPM
- GS
- BLK
- SPY

The default lookback period is at least three years. Users can enter custom tickers in the dashboard. If live downloads fail, the project can create synthetic fallback price data so the dashboard remains runnable for demonstrations. The dashboard clearly shows whether the current dataset came from live `yfinance` market data or the offline fallback.

## Project Structure

```text
portfolio-risk-analytics-dashboard/
  data/
    raw/
    processed/
  notebooks/
  src/
    fetch_data.py
    portfolio_metrics.py
    risk_analysis.py
    optimisation.py
  dashboard/
    app.py
  assets/
  README.md
  requirements.txt
  .gitignore
```

## Tech Stack

- Python
- pandas
- numpy
- yfinance
- scikit-learn
- Streamlit
- Plotly
- scipy
- pathlib

## How To Run

From the project root:

```bash
pip install -r requirements.txt
python src/fetch_data.py
streamlit run dashboard/app.py
```

The fetch script saves market data to:

```text
data/raw/portfolio_prices.csv
```

It also saves data source metadata to:

```text
data/raw/portfolio_prices_metadata.json
```

The dashboard automatically calls the metrics, risk, and optimisation modules.

## Dashboard Features

### Executive Summary

KPI cards show portfolio value, annualised return, annualised volatility, Sharpe Ratio, maximum drawdown, historical Value at Risk, and Conditional Value at Risk.

### User Inputs

Users can choose tickers, start date, end date, initial investment amount, risk-free rate, and weighting method:

- Equal weight
- Custom weights
- Max Sharpe optimisation
- Minimum volatility optimisation

The sidebar also includes:

- Force fresh yfinance download
- Allow offline synthetic fallback

These controls make the data pipeline explicit for reviewers and allow the project to run both online and offline.

### Portfolio Performance

The dashboard includes portfolio value over time, cumulative returns, individual asset cumulative returns, and benchmark comparison when `SPY` is included.

### Risk Analysis

Risk views include drawdown, rolling volatility, rolling Sharpe Ratio, correlation heatmap, VaR/CVaR table, and worst daily returns.

### Allocation Analysis

Allocation charts show portfolio weights, asset contribution to return, asset contribution to risk, and risk concentration by asset.

### Optimisation Section

The optimisation section shows maximum Sharpe and minimum volatility portfolios, optimal weights, expected return, expected volatility, expected Sharpe Ratio, an efficient frontier simulation, and comparison between equal-weight and optimised portfolios.

## Explanation Of Risk Metrics

- Annualised return: estimated yearly return based on the observed daily return series.
- Annualised volatility: yearly estimate of return variability.
- Sharpe Ratio: excess return per unit of total volatility.
- Sortino Ratio: excess return per unit of downside volatility.
- Maximum drawdown: largest peak-to-trough portfolio decline.
- Historical Value at Risk: estimated loss threshold based on historical returns.
- Parametric Value at Risk: estimated loss threshold assuming normally distributed returns.
- Conditional Value at Risk: average loss beyond the VaR threshold.
- Correlation: relationship between asset return movements.
- Diversification: combining assets with different return patterns to reduce concentration risk.
- Portfolio optimisation: selecting weights to maximise risk-adjusted return or minimise volatility under constraints.

## Model And Optimisation Approach

This project uses classical portfolio analytics rather than predictive investment advice. Optimisation is performed using `scipy.optimize` with long-only weights constrained between 0% and 100%, and total weights constrained to 100%.

Market data methodology:

- `src/fetch_data.py` normalises ticker input.
- The pipeline downloads adjusted close prices through `yfinance`.
- Failed tickers are tracked in metadata.
- Cleaned prices are forward-filled and cached locally.
- Offline fallback data is available for demos but is labelled clearly in the dashboard.

Implemented approaches:

- Equal-weight portfolio
- User-defined custom weights
- Maximum Sharpe Ratio portfolio
- Minimum volatility portfolio
- Random portfolio simulation
- Efficient frontier simulation

## Key Insights The Dashboard Supports

- Which assets contribute most to risk?
- Is the portfolio concentrated in a small number of holdings?
- How severe were the largest historical drawdowns?
- How does volatility change through time?
- How does the portfolio compare with a benchmark such as SPY?
- How do optimised allocations compare with equal-weight allocation?
- Are asset returns highly correlated, reducing diversification benefits?

## Screenshots

Add screenshots after running the dashboard locally:

- Executive summary and user input panel
- Portfolio performance charts
- Risk analysis section
- Allocation analysis section
- Efficient frontier and optimisation results

## Limitations

- This project is for education and analytics only.
- It does not make investment recommendations.
- Historical performance does not guarantee future results.
- yfinance data availability may vary by ticker and date range.
- The optimisation assumes historical returns, volatility, and covariance are useful estimates.
- Transaction costs, taxes, liquidity, dividends, inflation, and currency effects are not fully modelled.
- The optimiser is long-only and does not include advanced constraints.

## Future Improvements

- Add benchmark selection beyond SPY.
- Add currency conversion and multi-currency portfolio support.
- Include dividend-adjusted total return analysis.
- Add factor exposure analysis.
- Add Monte Carlo portfolio forecasting.
- Add rebalancing simulations.
- Add transaction cost and turnover constraints.
- Add report export to PDF or PowerPoint.
- Deploy to Streamlit Community Cloud.

## Resume Bullet Examples

- Built an end-to-end portfolio risk analytics dashboard using Python, pandas, yfinance, scipy, Streamlit, and Plotly.
- Implemented portfolio performance metrics including annualised return, volatility, Sharpe Ratio, Sortino Ratio, maximum drawdown, rolling volatility, rolling Sharpe Ratio, and benchmark comparison.
- Developed risk analytics functions for correlation, covariance, Value at Risk, Conditional Value at Risk, downside deviation, beta, and asset-level risk concentration.
- Created portfolio optimisation logic for maximum Sharpe Ratio, minimum volatility, random portfolio simulation, and efficient frontier analysis.
- Designed an interactive finance dashboard with ticker inputs, custom weights, allocation charts, risk visuals, optimisation outputs, and educational explanations suitable for investment analytics interviews.
