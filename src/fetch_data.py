"""Fetch historical adjusted close prices for a portfolio dashboard."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "portfolio_prices.csv"
DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN", "JPM", "GS", "BLK"]


def _normalise_tickers(tickers: list[str] | str | None) -> list[str]:
    if tickers is None:
        return DEFAULT_TICKERS
    if isinstance(tickers, str):
        tickers = tickers.replace(",", " ").split()
    return [ticker.strip().upper() for ticker in tickers if ticker.strip()]


def _synthetic_prices(tickers: list[str], start: str | date, end: str | date) -> pd.DataFrame:
    """Create a realistic fallback dataset when live downloads are unavailable."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start=start, end=end)
    prices = pd.DataFrame(index=dates)
    for i, ticker in enumerate(tickers):
        drift = 0.00025 + i * 0.00002
        volatility = 0.014 + i * 0.001
        returns = rng.normal(drift, volatility, len(dates))
        prices[ticker] = 100 * np.exp(np.cumsum(returns))
    prices.index.name = "Date"
    return prices.round(2)


def fetch_adjusted_close(
    tickers: list[str] | str | None = None,
    start: str | date | None = None,
    end: str | date | None = None,
    save_path: Path = RAW_PATH,
    use_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted close prices using yfinance.

    If yfinance is missing or the download fails, the function can return a
    synthetic fallback dataset so the project remains runnable for demos.
    """
    tickers = _normalise_tickers(tickers)
    end = end or date.today()
    start = start or (pd.to_datetime(end).date() - timedelta(days=365 * 3 + 30))
    save_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import yfinance as yf

        downloaded = yf.download(
            tickers=tickers,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        if downloaded.empty:
            raise ValueError("No data returned from yfinance.")

        if isinstance(downloaded.columns, pd.MultiIndex):
            if "Adj Close" in downloaded.columns.get_level_values(0):
                prices = downloaded["Adj Close"]
            elif "Close" in downloaded.columns.get_level_values(0):
                prices = downloaded["Close"]
            else:
                raise ValueError("Downloaded data did not include close prices.")
        else:
            price_col = "Adj Close" if "Adj Close" in downloaded.columns else "Close"
            prices = downloaded[[price_col]].rename(columns={price_col: tickers[0]})

        prices = prices.dropna(axis=1, how="all").ffill().dropna(how="all")
        failed = sorted(set(tickers) - set(prices.columns))
        if failed:
            print(f"Warning: no usable data for: {', '.join(failed)}")
        if prices.empty:
            raise ValueError("All ticker downloads failed.")
    except Exception as exc:
        if not use_fallback:
            raise
        print(f"Warning: using synthetic fallback prices because live data failed: {exc}")
        prices = _synthetic_prices(tickers, start=start, end=end)

    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    prices.to_csv(save_path)
    print(f"Saved price data for {len(prices.columns)} assets and {len(prices):,} rows to {save_path}")
    return prices


def load_prices(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Price data not found at {path}. Run `python src/fetch_data.py` first.")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def main() -> None:
    fetch_adjusted_close()


if __name__ == "__main__":
    main()
