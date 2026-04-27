"""
Real data loader - ładuje dane z Binance Parquet plików
i transformuje je do formatu zgodnego z naszym pipeline.

Pipeline oczekuje DataFrame z kolumnami:
  open, high, low, close, volume, funding_rate, open_interest, long_short_ratio
  (regime opcjonalnie)

Real data ma:
  - OHLCV co 1h
  - Funding rate co 8h (musimy forward-fill do 1h)
  - BRAK open_interest i long_short_ratio - musimy oznaczyć jako 0/proxy
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np


def load_symbol(
    symbol: str,
    data_dir: Path = Path("data_storage/real"),
) -> pd.DataFrame:
    """
    Ładuje OHLCV + funding dla jednego symbolu, łączy w jeden DataFrame
    zgodny z formatem pipeline.

    Args:
        symbol: np. 'BTC' (bez /USDT)
        data_dir: gdzie są pliki Parquet

    Returns:
        DataFrame z kolumnami pipeline-compatible
    """
    sym_full = f"{symbol}USDT"
    ohlcv_path = data_dir / f"{sym_full}_ohlcv.parquet"
    funding_path = data_dir / f"{sym_full}_funding.parquet"

    if not ohlcv_path.exists():
        raise FileNotFoundError(f"Missing: {ohlcv_path}")
    if not funding_path.exists():
        raise FileNotFoundError(f"Missing: {funding_path}")

    ohlcv = pd.read_parquet(ohlcv_path)
    funding = pd.read_parquet(funding_path)

    # Make sure indexes are tz-aware UTC
    if ohlcv.index.tz is None:
        ohlcv.index = ohlcv.index.tz_localize("UTC")
    if funding.index.tz is None:
        funding.index = funding.index.tz_localize("UTC")

    # Sort
    ohlcv = ohlcv.sort_index()
    funding = funding.sort_index()

    # Reindex funding na hourly grid OHLCV - forward fill
    # (funding zmienia się co 8h, między tym jest stała)
    funding_hourly = funding.reindex(ohlcv.index, method="ffill")
    # Pierwsze godziny przed pierwszym funding eventem - fill backward
    funding_hourly = funding_hourly.bfill()
    # Jeśli nadal NaN -> 0
    funding_hourly = funding_hourly.fillna(0.0)

    # Build pipeline-format DataFrame
    df = pd.DataFrame({
        "open": ohlcv["open"],
        "high": ohlcv["high"],
        "low": ohlcv["low"],
        "close": ohlcv["close"],
        "volume": ohlcv["volume"],
        "funding_rate": funding_hourly["funding_rate"],
        # Brak realnych danych OI i L/S w naszym fetch - placeholder
        # (W follow-up dodamy fetch tych metryk z Binance API)
        "open_interest": ohlcv["volume"].rolling(24).sum().bfill(),
        "long_short_ratio": pd.Series(1.0, index=ohlcv.index),
    })

    df.attrs["symbol"] = sym_full
    return df


def load_all_symbols(
    symbols: list[str],
    data_dir: Path = Path("data_storage/real"),
) -> dict[str, pd.DataFrame]:
    """
    Ładuje wszystkie symbole, dopasowuje do wspólnego time range.

    Returns:
        dict[symbol -> DataFrame]
    """
    market = {}
    for symbol in symbols:
        try:
            df = load_symbol(symbol, data_dir)
            market[symbol] = df
        except FileNotFoundError as e:
            print(f"  Skipping {symbol}: {e}")

    if not market:
        raise RuntimeError("No data loaded")

    # Find common time range
    common_start = max(df.index.min() for df in market.values())
    common_end = min(df.index.max() for df in market.values())
    print(f"Common range: {common_start} -> {common_end}")

    # Trim to common range
    market = {
        sym: df.loc[common_start:common_end]
        for sym, df in market.items()
    }

    return market


if __name__ == "__main__":
    symbols = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
    market = load_all_symbols(symbols)

    print(f"\nLoaded {len(market)} symbols")
    for sym, df in market.items():
        rets = df["close"].pct_change().dropna()
        n_days = (df.index.max() - df.index.min()).days
        cumret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
        print(f"\n{sym}: {len(df)} bars, {n_days} days")
        print(f"  Price: ${df['close'].iloc[0]:.2f} -> ${df['close'].iloc[-1]:.2f} ({cumret:+.1f}%)")
        print(f"  Hourly return std: {rets.std()*100:.3f}%")
        print(f"  Funding rate: mean={df['funding_rate'].mean()*100:.4f}%/8h, "
              f"std={df['funding_rate'].std()*100:.4f}%")