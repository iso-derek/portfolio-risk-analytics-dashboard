"""Portfolio performance metrics for investment analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily percentage returns from asset prices."""
    return prices.pct_change().dropna(how="all")


def equal_weights(columns: list[str] | pd.Index) -> pd.Series:
    return pd.Series(1 / len(columns), index=list(columns), dtype=float)


def normalise_weights(weights: dict[str, float] | pd.Series | None, assets: list[str] | pd.Index) -> pd.Series:
    assets = list(assets)
    if weights is None:
        return equal_weights(assets)
    weights = pd.Series(weights, dtype=float).reindex(assets).fillna(0.0)
    total = weights.sum()
    if total <= 0:
        return equal_weights(assets)
    return weights / total


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Calculate portfolio returns as the weighted sum of asset returns."""
    weights = normalise_weights(weights, returns.columns)
    return returns.dot(weights)


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Convert periodic returns into cumulative growth."""
    return (1 + returns).cumprod() - 1


def portfolio_value(portfolio_return_series: pd.Series, initial_investment: float = 100_000) -> pd.Series:
    """Calculate the portfolio value path from daily portfolio returns."""
    return initial_investment * (1 + portfolio_return_series).cumprod()


def annualised_return(return_series: pd.Series) -> float:
    """Annualise a daily return series using geometric compounding."""
    if return_series.empty:
        return 0.0
    growth = (1 + return_series).prod()
    years = len(return_series) / TRADING_DAYS
    return float(growth ** (1 / years) - 1) if years > 0 else 0.0


def annualised_volatility(return_series: pd.Series) -> float:
    """Annualised volatility measures the dispersion of daily returns."""
    return float(return_series.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(return_series: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Risk-adjusted return using total volatility as the risk measure."""
    ann_return = annualised_return(return_series)
    ann_vol = annualised_volatility(return_series)
    return float((ann_return - risk_free_rate) / ann_vol) if ann_vol else 0.0


def sortino_ratio(return_series: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Risk-adjusted return using downside volatility only."""
    downside = return_series[return_series < 0].std() * np.sqrt(TRADING_DAYS)
    ann_return = annualised_return(return_series)
    return float((ann_return - risk_free_rate) / downside) if downside else 0.0


def drawdown_series(value_series: pd.Series) -> pd.Series:
    """Drawdown is the percentage fall from the previous portfolio peak."""
    running_peak = value_series.cummax()
    return value_series / running_peak - 1


def maximum_drawdown(value_series: pd.Series) -> float:
    """Maximum drawdown is the worst peak-to-trough loss in the period."""
    return float(drawdown_series(value_series).min())


def rolling_volatility(return_series: pd.Series, window: int = 63) -> pd.Series:
    return return_series.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rolling_sharpe(return_series: pd.Series, risk_free_rate: float = 0.02, window: int = 63) -> pd.Series:
    excess_daily = return_series - risk_free_rate / TRADING_DAYS
    return excess_daily.rolling(window).mean() / return_series.rolling(window).std() * np.sqrt(TRADING_DAYS)


def asset_contribution_to_return(returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    weights = normalise_weights(weights, returns.columns)
    contribution = returns.mean() * TRADING_DAYS * weights
    output = contribution.rename("return_contribution").reset_index()
    output.columns = ["asset", "return_contribution"]
    return output


def asset_contribution_to_risk(returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    weights = normalise_weights(weights, returns.columns)
    cov = returns.cov() * TRADING_DAYS
    portfolio_variance = float(weights.T @ cov @ weights)
    if portfolio_variance <= 0:
        contribution = pd.Series(0.0, index=returns.columns)
    else:
        marginal = cov @ weights
        contribution = weights * marginal / portfolio_variance
    output = contribution.rename("risk_contribution").reset_index()
    output.columns = ["asset", "risk_contribution"]
    return output


def portfolio_summary(
    prices: pd.DataFrame,
    weights: pd.Series | None = None,
    initial_investment: float = 100_000,
    risk_free_rate: float = 0.02,
) -> dict[str, object]:
    returns = daily_returns(prices)
    weights = normalise_weights(weights, returns.columns)
    port_returns = portfolio_returns(returns, weights)
    values = portfolio_value(port_returns, initial_investment)
    return {
        "returns": returns,
        "weights": weights,
        "portfolio_returns": port_returns,
        "portfolio_value": values,
        "cumulative_returns": cumulative_returns(port_returns),
        "asset_cumulative_returns": cumulative_returns(returns),
        "annualised_return": annualised_return(port_returns),
        "annualised_volatility": annualised_volatility(port_returns),
        "sharpe_ratio": sharpe_ratio(port_returns, risk_free_rate),
        "sortino_ratio": sortino_ratio(port_returns, risk_free_rate),
        "maximum_drawdown": maximum_drawdown(values),
        "asset_return_contribution": asset_contribution_to_return(returns, weights),
        "asset_risk_contribution": asset_contribution_to_risk(returns, weights),
        "rolling_volatility": rolling_volatility(port_returns),
        "rolling_sharpe": rolling_sharpe(port_returns, risk_free_rate),
    }


def individual_asset_metrics(prices: pd.DataFrame, risk_free_rate: float = 0.02) -> pd.DataFrame:
    returns = daily_returns(prices)
    rows = []
    for asset in returns.columns:
        values = portfolio_value(returns[asset], 1)
        rows.append(
            {
                "asset": asset,
                "annualised_return": annualised_return(returns[asset]),
                "annualised_volatility": annualised_volatility(returns[asset]),
                "sharpe_ratio": sharpe_ratio(returns[asset], risk_free_rate),
                "sortino_ratio": sortino_ratio(returns[asset], risk_free_rate),
                "maximum_drawdown": maximum_drawdown(values),
            }
        )
    return pd.DataFrame(rows)


def benchmark_comparison(portfolio_return_series: pd.Series, benchmark_prices: pd.Series | None) -> pd.DataFrame:
    if benchmark_prices is None or benchmark_prices.empty:
        return pd.DataFrame()
    benchmark_returns = benchmark_prices.pct_change().dropna()
    aligned = pd.concat([portfolio_return_series.rename("Portfolio"), benchmark_returns.rename("Benchmark")], axis=1).dropna()
    return cumulative_returns(aligned).reset_index()
