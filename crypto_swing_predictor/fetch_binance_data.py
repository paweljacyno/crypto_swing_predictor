"""
Fetch real Binance Futures data: OHLCV + funding rates.
Saves to data_storage/real/ as Parquet.
"""
import ccxt
import pandas as pd
import time
from pathlib import Path
from datetime import datetime, timezone

# Setup
SAVE_DIR = Path("data_storage/real")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]
TIMEFRAME = "1h"
DAYS_BACK = 365   # 1 rok historii

# Init exchange (USDT-margined perpetual futures)
exchange = ccxt.binance({
    "options": {"defaultType": "future"},
    "enableRateLimit": True,
})

since_ms = exchange.milliseconds() - DAYS_BACK * 24 * 60 * 60 * 1000


def fetch_ohlcv_paginated(symbol: str) -> pd.DataFrame:
    """Pobiera OHLCV stronami po 1000 (limit Binance) aż do dzisiaj."""
    all_bars = []
    cursor = since_ms
    print(f"  Fetching {symbol} OHLCV...", end=" ", flush=True)
    while True:
        bars = exchange.fetch_ohlcv(symbol, TIMEFRAME, since=cursor, limit=1000)
        if not bars:
            break
        all_bars.extend(bars)
        last_ts = bars[-1][0]
        if last_ts <= cursor:
            break
        cursor = last_ts + 1
        if last_ts >= exchange.milliseconds() - 60_000:
            break
        time.sleep(0.2)  # rate limit hygiene
    df = pd.DataFrame(all_bars, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset="ts").sort_values("ts")
    df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("timestamp").drop(columns="ts")
    print(f"got {len(df)} bars")
    return df


def fetch_funding_paginated(symbol: str) -> pd.DataFrame:
    """Pobiera funding rates (every 8h)."""
    all_rates = []
    cursor = since_ms
    print(f"  Fetching {symbol} funding...", end=" ", flush=True)
    while True:
        rates = exchange.fetch_funding_rate_history(symbol, since=cursor, limit=1000)
        if not rates:
            break
        all_rates.extend(rates)
        last_ts = rates[-1]["timestamp"]
        if last_ts <= cursor:
            break
        cursor = last_ts + 1
        if last_ts >= exchange.milliseconds() - 60_000:
            break
        time.sleep(0.2)
    df = pd.DataFrame([{
        "timestamp": pd.to_datetime(r["timestamp"], unit="ms", utc=True),
        "funding_rate": r["fundingRate"],
    } for r in all_rates])
    df = df.drop_duplicates(subset="timestamp").set_index("timestamp").sort_index()
    print(f"got {len(df)} funding events")
    return df


def main():
    print(f"Fetching {len(SYMBOLS)} symbols, {DAYS_BACK} days, timeframe={TIMEFRAME}")
    print(f"Saving to: {SAVE_DIR.absolute()}\n")

    for symbol in SYMBOLS:
        sym_clean = symbol.replace("/", "")
        print(f"=== {symbol} ===")
        try:
            ohlcv = fetch_ohlcv_paginated(symbol)
            funding = fetch_funding_paginated(symbol)

            ohlcv.to_parquet(SAVE_DIR / f"{sym_clean}_ohlcv.parquet")
            funding.to_parquet(SAVE_DIR / f"{sym_clean}_funding.parquet")
            print(f"  Saved {sym_clean}_ohlcv.parquet, {sym_clean}_funding.parquet")
        except Exception as e:
            print(f"  ERROR: {e}")
        time.sleep(0.5)

    print(f"\nDone. Check {SAVE_DIR.absolute()}")


if __name__ == "__main__":
    main()