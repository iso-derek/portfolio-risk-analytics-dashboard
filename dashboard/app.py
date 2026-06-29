"""Streamlit dashboard for portfolio risk analytics."""

from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from fetch_data import DEFAULT_TICKERS, load_market_data  # noqa: E402
from optimisation import (  # noqa: E402
    compare_equal_vs_optimised,
    efficient_frontier_simulation,
    max_sharpe_portfolio,
    min_volatility_portfolio,
)
from portfolio_metrics import (  # noqa: E402
    benchmark_comparison,
    daily_returns,
    individual_asset_metrics,
    normalise_weights,
    portfolio_summary,
)
from risk_analysis import beta_against_benchmark, drawdown_series, risk_summary  # noqa: E402


st.set_page_config(page_title="Portfolio Risk Analytics Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def get_market_data(tickers: tuple[str, ...], start: date, end: date, force_refresh: bool, allow_fallback: bool) -> tuple[pd.DataFrame, dict[str, object]]:
    result = load_market_data(
        list(tickers),
        start=start,
        end=end,
        force_refresh=force_refresh,
        allow_synthetic_fallback=allow_fallback,
    )
    return result.prices, result.metadata


def pct(value: float) -> str:
    return f"{value:.2%}"


def money(value: float) -> str:
    return f"${value:,.0f}"


def parse_weights(text: str, assets: list[str]) -> pd.Series:
    if not text.strip():
        return normalise_weights(None, assets)
    values = [float(x.strip()) for x in text.replace(",", " ").split() if x.strip()]
    if len(values) != len(assets):
        st.warning("Custom weights count did not match ticker count. Using equal weights.")
        return normalise_weights(None, assets)
    return normalise_weights(dict(zip(assets, values)), assets)


def render_inputs() -> dict[str, object]:
    st.sidebar.header("User Inputs")
    tickers_text = st.sidebar.text_input("Tickers", value=", ".join(DEFAULT_TICKERS))
    default_start = date.today() - timedelta(days=365 * 3 + 30)
    start = st.sidebar.date_input("Start date", value=default_start)
    end = st.sidebar.date_input("End date", value=date.today())
    initial = st.sidebar.number_input("Initial investment", min_value=1_000, value=100_000, step=5_000)
    risk_free = st.sidebar.number_input("Risk-free rate", min_value=0.0, max_value=0.25, value=0.02, step=0.005, format="%.3f")
    method = st.sidebar.selectbox(
        "Weighting method",
        ["Equal weight", "Custom weights", "Max Sharpe optimisation", "Minimum volatility optimisation"],
    )
    custom_weights = st.sidebar.text_input("Custom weights", placeholder="Example: 0.25 0.20 0.15 0.15 0.15 0.10")
    force_refresh = st.sidebar.checkbox("Force fresh yfinance download", value=False)
    allow_fallback = st.sidebar.checkbox("Allow offline synthetic fallback", value=True)
    tickers = tuple(ticker.strip().upper() for ticker in tickers_text.replace(",", " ").split() if ticker.strip())
    return {
        "tickers": tickers or tuple(DEFAULT_TICKERS),
        "start": start,
        "end": end,
        "initial": float(initial),
        "risk_free": float(risk_free),
        "method": method,
        "custom_weights": custom_weights,
        "force_refresh": force_refresh,
        "allow_fallback": allow_fallback,
    }


def render_data_status(metadata: dict[str, object], prices: pd.DataFrame) -> None:
    source = str(metadata.get("source", "unknown"))
    source_label = "Live yfinance market data" if source == "yfinance" else "Offline synthetic fallback"
    if source == "yfinance":
        st.success(f"Data source: {source_label} | {len(prices):,} trading days | {len(prices.columns)} assets")
    else:
        st.warning(f"Data source: {source_label} | {len(prices):,} trading days | {len(prices.columns)} assets")
    failed = metadata.get("failed_tickers", [])
    if failed:
        st.caption(f"Tickers with no usable data: {', '.join(failed)}")
    if metadata.get("message"):
        st.caption(str(metadata["message"]))


def choose_weights(returns: pd.DataFrame, method: str, custom_weights: str, risk_free: float) -> tuple[pd.Series, dict[str, object] | None]:
    optimisation_result = None
    if method == "Custom weights":
        weights = parse_weights(custom_weights, list(returns.columns))
    elif method == "Max Sharpe optimisation":
        optimisation_result = max_sharpe_portfolio(returns, risk_free)
        weights = optimisation_result["weights"]
    elif method == "Minimum volatility optimisation":
        optimisation_result = min_volatility_portfolio(returns, risk_free)
        weights = optimisation_result["weights"]
    else:
        weights = normalise_weights(None, returns.columns)
    return weights, optimisation_result


def render_summary(summary: dict[str, object], risks: dict[str, object]) -> None:
    st.subheader("Executive Summary")
    cols = st.columns(7)
    values = summary["portfolio_value"]
    metrics = [
        ("Portfolio value", money(float(values.iloc[-1]))),
        ("Annualised return", pct(summary["annualised_return"])),
        ("Annualised volatility", pct(summary["annualised_volatility"])),
        ("Sharpe Ratio", f"{summary['sharpe_ratio']:.2f}"),
        ("Max drawdown", pct(summary["maximum_drawdown"])),
        ("Historical VaR", pct(risks["historical_var"])),
        ("Conditional VaR", pct(risks["conditional_var"])),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.metric(label, value)


def render_performance(prices: pd.DataFrame, summary: dict[str, object]) -> None:
    st.subheader("Portfolio Performance")
    values = summary["portfolio_value"].reset_index()
    values.columns = ["Date", "Portfolio Value"]
    port_cum = summary["cumulative_returns"].reset_index()
    port_cum.columns = ["Date", "Cumulative Return"]
    asset_cum = summary["asset_cumulative_returns"].reset_index().melt("Date", var_name="Asset", value_name="Cumulative Return")

    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(px.line(values, x="Date", y="Portfolio Value", title="Portfolio Value Over Time"), width="stretch")
        st.plotly_chart(px.line(asset_cum, x="Date", y="Cumulative Return", color="Asset", title="Individual Asset Cumulative Returns"), width="stretch")
    with cols[1]:
        st.plotly_chart(px.line(port_cum, x="Date", y="Cumulative Return", title="Portfolio Cumulative Returns"), width="stretch")
        if "SPY" in prices.columns:
            benchmark = benchmark_comparison(summary["portfolio_returns"], prices["SPY"])
            if not benchmark.empty:
                bench_long = benchmark.melt("Date", var_name="Series", value_name="Cumulative Return")
                st.plotly_chart(px.line(bench_long, x="Date", y="Cumulative Return", color="Series", title="Benchmark Comparison"), width="stretch")
        else:
            st.info("Add SPY to the ticker list to show benchmark comparison.")


def render_risk(summary: dict[str, object], risks: dict[str, object]) -> None:
    st.subheader("Risk Analysis")
    drawdown = drawdown_series(summary["portfolio_value"]).reset_index()
    drawdown.columns = ["Date", "Drawdown"]
    rolling_vol = summary["rolling_volatility"].reset_index()
    rolling_vol.columns = ["Date", "Rolling Volatility"]
    rolling_sharpe = summary["rolling_sharpe"].reset_index()
    rolling_sharpe.columns = ["Date", "Rolling Sharpe"]

    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(px.area(drawdown, x="Date", y="Drawdown", title="Portfolio Drawdown"), width="stretch")
        st.plotly_chart(px.line(rolling_vol, x="Date", y="Rolling Volatility", title="Rolling Volatility"), width="stretch")
    with cols[1]:
        st.plotly_chart(px.line(rolling_sharpe, x="Date", y="Rolling Sharpe", title="Rolling Sharpe Ratio"), width="stretch")
        corr = risks["correlation_matrix"]
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation Heatmap")
        st.plotly_chart(fig, width="stretch")

    var_table = pd.DataFrame(
        {
            "Metric": ["Historical VaR", "Parametric VaR", "Conditional VaR", "Downside Deviation"],
            "Value": [risks["historical_var"], risks["parametric_var"], risks["conditional_var"], risks["downside_deviation"]],
        }
    )
    st.dataframe(var_table.style.format({"Value": "{:.2%}"}), width="stretch", hide_index=True)
    st.dataframe(risks["worst_daily_returns"].style.format({"return": "{:.2%}"}), width="stretch", hide_index=True)


def render_allocation(summary: dict[str, object], risks: dict[str, object]) -> None:
    st.subheader("Allocation Analysis")
    weights = summary["weights"].reset_index()
    weights.columns = ["Asset", "Weight"]
    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(px.pie(weights, names="Asset", values="Weight", title="Portfolio Allocation"), width="stretch")
        st.plotly_chart(px.bar(summary["asset_return_contribution"], x="asset", y="return_contribution", title="Asset Contribution to Return"), width="stretch")
    with cols[1]:
        st.plotly_chart(px.bar(summary["asset_risk_contribution"], x="asset", y="risk_contribution", title="Asset Contribution to Risk"), width="stretch")
        st.plotly_chart(px.bar(risks["risk_concentration"], x="asset", y="risk_concentration", title="Risk Concentration by Asset"), width="stretch")


def render_optimisation(returns: pd.DataFrame, selected_weights: pd.Series, risk_free: float) -> None:
    st.subheader("Optimisation Section")
    max_sharpe = max_sharpe_portfolio(returns, risk_free)
    min_vol = min_volatility_portfolio(returns, risk_free)
    frontier = efficient_frontier_simulation(returns, n_portfolios=1_500, risk_free_rate=risk_free)

    fig = px.scatter(
        frontier,
        x="expected_volatility",
        y="expected_return",
        color="expected_sharpe",
        title="Efficient Frontier Simulation",
        labels={"expected_volatility": "Expected Volatility", "expected_return": "Expected Return"},
    )
    fig.add_trace(go.Scatter(x=[max_sharpe["expected_volatility"]], y=[max_sharpe["expected_return"]], mode="markers", marker={"size": 14, "color": "red"}, name="Max Sharpe"))
    fig.add_trace(go.Scatter(x=[min_vol["expected_volatility"]], y=[min_vol["expected_return"]], mode="markers", marker={"size": 14, "color": "green"}, name="Min Volatility"))
    st.plotly_chart(fig, width="stretch")

    cols = st.columns(3)
    for col, title, result in zip(cols, ["Selected Weights", "Max Sharpe Weights", "Minimum Volatility Weights"], [{"weights": selected_weights}, max_sharpe, min_vol]):
        with col:
            st.caption(title)
            weights = result["weights"].reset_index()
            weights.columns = ["Asset", "Weight"]
            st.dataframe(weights.style.format({"Weight": "{:.2%}"}), width="stretch", hide_index=True)

    st.dataframe(
        compare_equal_vs_optimised(returns, max_sharpe["weights"], risk_free).style.format(
            {"annualised_return": "{:.2%}", "annualised_volatility": "{:.2%}", "sharpe_ratio": "{:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )


def render_explanations() -> None:
    st.subheader("Finance Explanation")
    st.write(
        """
        Annualised return estimates yearly portfolio growth. Volatility measures how much returns fluctuate. Sharpe Ratio
        compares return with total risk, while Sortino Ratio focuses on downside risk. Maximum drawdown shows the worst fall
        from a previous high. Value at Risk estimates a daily loss threshold at a chosen confidence level, and Conditional
        Value at Risk estimates the average loss beyond that threshold. Correlation helps investors understand diversification,
        because assets that do not move together can reduce portfolio risk. Portfolio optimisation searches for allocations
        that improve risk-adjusted return or reduce volatility under simple constraints.
        """
    )
    st.subheader("Professional Use Cases")
    st.write(
        """
        This tool can support portfolio monitoring, asset allocation decisions, investment risk management, client reporting,
        wealth management workflows, fintech dashboards, and finance/data science application portfolios.
        """
    )
    st.warning("Educational and analytical use only. This dashboard does not provide investment advice or recommendations.")


def main() -> None:
    st.title("Portfolio Risk Analytics Dashboard")
    inputs = render_inputs()
    if inputs["start"] >= inputs["end"]:
        st.error("Start date must be before end date.")
        st.stop()

    with st.spinner("Loading market data and calculating portfolio analytics..."):
        prices, metadata = get_market_data(
            inputs["tickers"],
            inputs["start"],
            inputs["end"],
            inputs["force_refresh"],
            inputs["allow_fallback"],
        )
        prices = prices.dropna(axis=1, how="all").ffill().dropna()
        returns = daily_returns(prices)
        weights, _ = choose_weights(returns, inputs["method"], inputs["custom_weights"], inputs["risk_free"])
        summary = portfolio_summary(prices, weights, inputs["initial"], inputs["risk_free"])
        risks = risk_summary(summary["returns"], summary["weights"])

    render_data_status(metadata, prices)
    render_summary(summary, risks)
    st.divider()
    render_performance(prices, summary)
    st.divider()
    render_risk(summary, risks)
    st.divider()
    render_allocation(summary, risks)
    st.divider()
    render_optimisation(summary["returns"], summary["weights"], inputs["risk_free"])
    st.divider()
    st.subheader("Individual Asset Metrics")
    st.dataframe(
        individual_asset_metrics(prices, inputs["risk_free"]).style.format(
            {
                "annualised_return": "{:.2%}",
                "annualised_volatility": "{:.2%}",
                "sharpe_ratio": "{:.2f}",
                "sortino_ratio": "{:.2f}",
                "maximum_drawdown": "{:.2%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.divider()
    render_explanations()


if __name__ == "__main__":
    main()
