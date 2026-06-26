"""Risk analytics functions for portfolio monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from portfolio_metrics import TRADING_DAYS, portfolio_returns


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation shows how closely assets move together."""
    return returns.corr()


def covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised covariance is used to estimate portfolio volatility."""
    return returns.cov() * TRADING_DAYS


def historical_var(return_series: pd.Series, confidence: float = 0.95) -> float:
    """Historical Value at Risk estimates a loss threshold from past returns."""
    return float(-np.percentile(return_series.dropna(), (1 - confidence) * 100))


def parametric_var(return_series: pd.Series, confidence: float = 0.95) -> float:
    """Parametric VaR assumes returns are normally distributed."""
    mean = return_series.mean()
    std = return_series.std()
    return float(-(mean + std * norm.ppf(1 - confidence)))


def conditional_var(return_series: pd.Series, confidence: float = 0.95) -> float:
    """Conditional VaR is the average loss beyond the VaR threshold."""
    var_threshold = historical_var(return_series, confidence)
    tail_losses = return_series[return_series <= -var_threshold]
    return float(-tail_losses.mean()) if len(tail_losses) else 0.0


def beta_against_benchmark(asset_or_portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Beta measures sensitivity to benchmark movements."""
    aligned = pd.concat([asset_or_portfolio_returns, benchmark_returns], axis=1).dropna()
    if aligned.empty or aligned.iloc[:, 1].var() == 0:
        return 0.0
    return float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / aligned.iloc[:, 1].var())


def downside_deviation(return_series: pd.Series, target_return: float = 0.0) -> float:
    """Downside deviation focuses on returns below a target level."""
    downside = np.minimum(return_series - target_return / TRADING_DAYS, 0)
    return float(np.sqrt(np.mean(downside**2)) * np.sqrt(TRADING_DAYS))


def drawdown_series(value_series: pd.Series) -> pd.Series:
    """Drawdown series tracks losses from prior highs over time."""
    return value_series / value_series.cummax() - 1


def worst_daily_returns(return_series: pd.Series, n: int = 10) -> pd.DataFrame:
    return return_series.nsmallest(n).reset_index().rename(columns={return_series.name or 0: "return"})


def best_daily_returns(return_series: pd.Series, n: int = 10) -> pd.DataFrame:
    return return_series.nlargest(n).reset_index().rename(columns={return_series.name or 0: "return"})


def risk_concentration_by_asset(returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Estimate each asset's share of portfolio variance."""
    weights = weights.reindex(returns.columns).fillna(0)
    cov = returns.cov() * TRADING_DAYS
    variance = float(weights.T @ cov @ weights)
    if variance <= 0:
        contribution = pd.Series(0.0, index=returns.columns)
    else:
        contribution = weights * (cov @ weights) / variance
    output = contribution.rename("risk_concentration").reset_index()
    output.columns = ["asset", "risk_concentration"]
    return output


def risk_summary(returns: pd.DataFrame, weights: pd.Series, confidence: float = 0.95) -> dict[str, object]:
    port_returns = portfolio_returns(returns, weights)
    return {
        "historical_var": historical_var(port_returns, confidence),
        "parametric_var": parametric_var(port_returns, confidence),
        "conditional_var": conditional_var(port_returns, confidence),
        "downside_deviation": downside_deviation(port_returns),
        "correlation_matrix": correlation_matrix(returns),
        "covariance_matrix": covariance_matrix(returns),
        "worst_daily_returns": worst_daily_returns(port_returns),
        "best_daily_returns": best_daily_returns(port_returns),
        "risk_concentration": risk_concentration_by_asset(returns, weights),
    }
