"""Market data pipeline for the portfolio risk analytics dashboard.

The primary data source is yfinance. A deterministic synthetic fallback remains
available so the project can still run in offline demo environments, but the
dashboard now uses real historical market data by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "portfolio_prices.csv"
METADATA_PATH = RAW_DIR / "portfolio_prices_metadata.json"
DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN", "JPM", "GS", "BLK", "SPY"]


@dataclass(frozen=True)
class MarketDataResult:
    prices: pd.DataFrame
    metadata: dict[str, object]


def _normalise_tickers(tickers: list[str] | str | None) -> list[str]:
    if tickers is None:
        return DEFAULT_TICKERS
    if isinstance(tickers, str):
        tickers = tickers.replace(",", " ").split()
    cleaned = []
    for ticker in tickers:
        ticker = ticker.strip().upper()
        if ticker and ticker not in cleaned:
            cleaned.append(ticker)
    return cleaned or DEFAULT_TICKERS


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


def _clean_price_frame(prices: pd.DataFrame, requested_tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Clean downloaded prices and return failed/missing ticker symbols."""
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index)
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.dropna(axis=1, how="all")
    prices = prices.ffill().dropna(how="all")
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices[[col for col in prices.columns if col in requested_tickers]]
    failed = sorted(set(requested_tickers) - set(prices.columns))
    if prices.empty:
        raise ValueError("No usable price columns after cleaning downloaded data.")
    prices.index.name = "Date"
    return prices.round(4), failed


def _metadata(
    source: str,
    tickers: list[str],
    start: str | date,
    end: str | date,
    failed_tickers: list[str] | None = None,
    message: str | None = None,
) -> dict[str, object]:
    return {
        "source": source,
        "tickers": tickers,
        "start": str(start),
        "end": str(end),
        "failed_tickers": failed_tickers or [],
        "message": message or "",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }


def _save_prices(prices: pd.DataFrame, metadata: dict[str, object], price_path: Path, metadata_path: Path) -> None:
    price_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(price_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_market_data(
    tickers: list[str] | str | None = None,
    start: str | date | None = None,
    end: str | date | None = None,
    price_path: Path = RAW_PATH,
    metadata_path: Path = METADATA_PATH,
    force_refresh: bool = False,
    allow_synthetic_fallback: bool = True,
) -> MarketDataResult:
    """Load real market data from yfinance, caching prices and metadata locally."""
    ticker_list = _normalise_tickers(tickers)
    end = end or date.today()
    start = start or (pd.to_datetime(end).date() - timedelta(days=365 * 3 + 30))

    if price_path.exists() and metadata_path.exists() and not force_refresh:
        try:
            cached_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            cached_tickers = cached_meta.get("tickers", [])
            if cached_tickers == ticker_list and cached_meta.get("start") == str(start) and cached_meta.get("end") == str(end):
                cached = pd.read_csv(price_path, index_col="Date", parse_dates=True)
                return MarketDataResult(prices=cached, metadata={**cached_meta, "cache_hit": True})
        except Exception:
            pass

    try:
        import yfinance as yf

        downloaded = yf.download(
            tickers=ticker_list,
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
            prices = downloaded[[price_col]].rename(columns={price_col: ticker_list[0]})

        prices, failed = _clean_price_frame(prices, ticker_list)
        meta = _metadata("yfinance", ticker_list, start, end, failed_tickers=failed)
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise
        prices = _synthetic_prices(ticker_list, start=start, end=end)
        meta = _metadata(
            "synthetic_fallback",
            ticker_list,
            start,
            end,
            message=f"yfinance download failed: {exc}",
        )

    _save_prices(prices, meta, price_path, metadata_path)
    return MarketDataResult(prices=prices, metadata={**meta, "cache_hit": False})


def fetch_adjusted_close(
    tickers: list[str] | str | None = None,
    start: str | date | None = None,
    end: str | date | None = None,
    save_path: Path = RAW_PATH,
    use_fallback: bool = True,
) -> pd.DataFrame:
    """Backward-compatible wrapper returning only the price DataFrame."""
    result = load_market_data(
        tickers=tickers,
        start=start,
        end=end,
        price_path=save_path,
        metadata_path=save_path.with_name("portfolio_prices_metadata.json"),
        force_refresh=True,
        allow_synthetic_fallback=use_fallback,
    )
    print(
        f"Saved {result.metadata['source']} price data for "
        f"{len(result.prices.columns)} assets and {len(result.prices):,} rows to {save_path}"
    )
    return result.prices


def load_prices(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Price data not found at {path}. Run `python src/fetch_data.py` first.")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def main() -> None:
    fetch_adjusted_close()


if __name__ == "__main__":
    main()
