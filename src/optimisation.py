"""Portfolio optimisation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio_metrics import TRADING_DAYS, annualised_volatility, equal_weights, portfolio_returns, sharpe_ratio


def expected_returns(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() * TRADING_DAYS


def portfolio_expected_return(weights: np.ndarray, returns: pd.DataFrame) -> float:
    return float(np.dot(weights, expected_returns(returns)))


def portfolio_expected_volatility(weights: np.ndarray, returns: pd.DataFrame) -> float:
    cov = returns.cov() * TRADING_DAYS
    return float(np.sqrt(weights.T @ cov @ weights))


def portfolio_expected_sharpe(weights: np.ndarray, returns: pd.DataFrame, risk_free_rate: float = 0.02) -> float:
    vol = portfolio_expected_volatility(weights, returns)
    if vol == 0:
        return 0.0
    return (portfolio_expected_return(weights, returns) - risk_free_rate) / vol


def _optimise(returns: pd.DataFrame, objective, risk_free_rate: float = 0.02) -> dict[str, object]:
    n_assets = len(returns.columns)
    x0 = np.repeat(1 / n_assets, n_assets)
    bounds = [(0.0, 1.0)] * n_assets
    constraints = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    try:
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000},
        )
        weights = result.x if result.success else x0
    except Exception:
        weights = x0
    weights = np.clip(weights, 0, 1)
    weights = weights / weights.sum() if weights.sum() else x0
    weight_series = pd.Series(weights, index=returns.columns)
    return {
        "weights": weight_series,
        "expected_return": portfolio_expected_return(weights, returns),
        "expected_volatility": portfolio_expected_volatility(weights, returns),
        "expected_sharpe": portfolio_expected_sharpe(weights, returns, risk_free_rate),
    }


def max_sharpe_portfolio(returns: pd.DataFrame, risk_free_rate: float = 0.02) -> dict[str, object]:
    return _optimise(
        returns,
        objective=lambda weights: -portfolio_expected_sharpe(weights, returns, risk_free_rate),
        risk_free_rate=risk_free_rate,
    )


def min_volatility_portfolio(returns: pd.DataFrame, risk_free_rate: float = 0.02) -> dict[str, object]:
    return _optimise(
        returns,
        objective=lambda weights: portfolio_expected_volatility(weights, returns),
        risk_free_rate=risk_free_rate,
    )


def random_portfolio_simulation(
    returns: pd.DataFrame,
    n_portfolios: int = 2_000,
    risk_free_rate: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_portfolios):
        weights = rng.dirichlet(np.ones(len(returns.columns)))
        rows.append(
            {
                "expected_return": portfolio_expected_return(weights, returns),
                "expected_volatility": portfolio_expected_volatility(weights, returns),
                "expected_sharpe": portfolio_expected_sharpe(weights, returns, risk_free_rate),
                **{f"weight_{asset}": weight for asset, weight in zip(returns.columns, weights)},
            }
        )
    return pd.DataFrame(rows)


def efficient_frontier_simulation(returns: pd.DataFrame, n_portfolios: int = 2_000, risk_free_rate: float = 0.02) -> pd.DataFrame:
    return random_portfolio_simulation(returns, n_portfolios=n_portfolios, risk_free_rate=risk_free_rate)


def compare_equal_vs_optimised(returns: pd.DataFrame, optimised_weights: pd.Series, risk_free_rate: float = 0.02) -> pd.DataFrame:
    equal = equal_weights(returns.columns)
    rows = []
    for name, weights in {"Equal Weight": equal, "Optimised": optimised_weights}.items():
        port_returns = portfolio_returns(returns, weights)
        rows.append(
            {
                "portfolio": name,
                "annualised_return": float(port_returns.mean() * TRADING_DAYS),
                "annualised_volatility": annualised_volatility(port_returns),
                "sharpe_ratio": sharpe_ratio(port_returns, risk_free_rate),
            }
        )
    return pd.DataFrame(rows)
