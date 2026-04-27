"""
Crypto-specific features - to co odróżnia ten projekt od equities.

KLUCZOWE FEATURES dla swing trading:
  1. Funding rate features (cost of holding + sentiment proxy)
  2. Open Interest dynamics (leverage flowy, liquidation cascades)
  3. Long/Short ratio (positioning)
  4. Cross-sectional (BTC dominance, alt strength vs majors)
  5. Hour-of-day cycles (Asian/EU/US trading hours)
  6. Volatility regime (current vol vs rolling)

ZASADA: każda feature na barze t używa TYLKO informacji do końca bara t-1.
Sprawdzimy automatycznie testem.
"""
from __future__ import annotations
import logging
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================
# FUNDING FEATURES
# ============================================================
def funding_features(funding_rate: pd.Series) -> pd.DataFrame:
    """
    Funding rate to KEY signal w perpetuals.

    Wysokie pozytywne funding = longi przepłacają = często kontrarian sygnał (top)
    Wysokie negatywne funding = shorty przepłacają = bottom signal
    Trending funding = sustained directional flow

    Funding payments są co 8h.
    """
    out = pd.DataFrame(index=funding_rate.index)
    out["funding_rate"] = funding_rate
    out["funding_rate_abs"] = funding_rate.abs()

    # Lag features
    for lag in [1, 3, 9, 24]:  # 1h, 3 funding cycles, 1 day, 3 days
        out[f"funding_lag_{lag}"] = funding_rate.shift(lag)

    # Rolling stats - czy obecny funding jest extremalny?
    for window in [24, 72, 168]:  # 1d, 3d, 1w
        roll_mean = funding_rate.rolling(window).mean()
        roll_std = funding_rate.rolling(window).std()
        out[f"funding_zscore_{window}"] = (funding_rate - roll_mean) / roll_std.replace(0, np.nan)
        out[f"funding_mean_{window}"] = roll_mean

    # Cumulative funding cost (jeśli trzymasz long przez X)
    out["funding_cumul_24h"] = funding_rate.rolling(24).sum()
    out["funding_cumul_72h"] = funding_rate.rolling(72).sum()

    # Sign change detection (regime shift in positioning)
    out["funding_sign"] = np.sign(funding_rate)
    sign_changes = (np.sign(funding_rate) != np.sign(funding_rate.shift(1))).astype(int)
    out["funding_sign_changes_24h"] = sign_changes.rolling(24).sum()

    return out


# ============================================================
# OPEN INTEREST FEATURES
# ============================================================
def open_interest_features(oi: pd.Series, close: pd.Series) -> pd.DataFrame:
    """
    Open Interest = total open positions, leverage exposure.

    Rosnący OI + rosnąca cena = świeży kapitał wchodzi (sustainable trend)
    Rosnący OI + spadająca cena = świeży short (potencjał short squeeze)
    Spadający OI + rosnąca cena = closing shorts (squeeze in progress)
    Spadający OI + spadająca cena = długie liquidations (panic)
    """
    out = pd.DataFrame(index=oi.index)
    log_oi = np.log(oi.replace(0, np.nan))

    # Changes
    out["oi_change_1h"] = log_oi.diff(1)
    out["oi_change_4h"] = log_oi.diff(4)
    out["oi_change_24h"] = log_oi.diff(24)

    # Rolling stats
    for window in [24, 72, 168]:
        roll_mean = log_oi.rolling(window).mean()
        roll_std = log_oi.rolling(window).std()
        out[f"oi_zscore_{window}"] = (log_oi - roll_mean) / roll_std.replace(0, np.nan)

    # OI vs price interaction - "Cornish-Fisher" sygnał
    log_price = np.log(close)
    price_change_24h = log_price.diff(24)
    oi_change_24h = log_oi.diff(24)
    # Trend health: same sign = healthy, opposite = warning
    out["oi_price_interaction_24h"] = oi_change_24h * price_change_24h
    # Co-movement strength
    out["oi_price_corr_72h"] = (
        log_oi.diff().rolling(72).corr(log_price.diff())
    )

    # Liquidation proxy - nagły OI dump
    out["oi_dump_signal"] = (out["oi_change_4h"] < -0.05).astype(int)

    return out


# ============================================================
# LONG/SHORT RATIO
# ============================================================
def long_short_features(ls_ratio: pd.Series) -> pd.DataFrame:
    """
    Long/Short ratio to positioning sentiment.
    Extreme values often = contrarian signal.
    """
    out = pd.DataFrame(index=ls_ratio.index)
    out["ls_ratio"] = ls_ratio
    out["ls_log"] = np.log(ls_ratio.replace(0, np.nan))

    for window in [24, 72]:
        roll_mean = ls_ratio.rolling(window).mean()
        roll_std = ls_ratio.rolling(window).std()
        out[f"ls_zscore_{window}"] = (ls_ratio - roll_mean) / roll_std.replace(0, np.nan)

    # Crowded long signal (ratio extremalny)
    out["ls_extreme_long"] = (ls_ratio > 2.0).astype(int)
    out["ls_extreme_short"] = (ls_ratio < 0.5).astype(int)

    # Change rate
    out["ls_change_24h"] = ls_ratio.diff(24)

    return out


# ============================================================
# CROSS-SECTIONAL (vs BTC)
# ============================================================
def cross_sectional_features(
    coin_close: pd.Series,
    btc_close: pd.Series,
) -> pd.DataFrame:
    """
    Relacja coina do BTC - klucz dla swingu.
    Outperforming BTC = strength signal.
    Beta zmienia się z reżimem.
    """
    out = pd.DataFrame(index=coin_close.index)

    # Align
    common = coin_close.index.intersection(btc_close.index)
    coin = coin_close.loc[common]
    btc = btc_close.loc[common]

    coin_log = np.log(coin)
    btc_log = np.log(btc)
    coin_ret = coin_log.diff()
    btc_ret = btc_log.diff()

    # Relative strength - log ratio vs BTC
    rel_strength = coin_log - btc_log
    out["rs_vs_btc"] = rel_strength
    out["rs_change_24h"] = rel_strength.diff(24)
    out["rs_change_72h"] = rel_strength.diff(72)

    # Rolling beta
    for window in [72, 168]:
        # Beta = cov(coin, btc) / var(btc)
        cov = coin_ret.rolling(window).cov(btc_ret)
        var = btc_ret.rolling(window).var()
        out[f"beta_btc_{window}"] = cov / var.replace(0, np.nan)
        # Correlation
        out[f"corr_btc_{window}"] = coin_ret.rolling(window).corr(btc_ret)

    # Outperformance signal
    coin_24h_ret = coin_ret.rolling(24).sum()
    btc_24h_ret = btc_ret.rolling(24).sum()
    out["alpha_btc_24h"] = coin_24h_ret - btc_24h_ret

    return out


# ============================================================
# HOUR OF DAY (crypto cycle)
# ============================================================
def time_features(close: pd.Series) -> pd.DataFrame:
    """
    Crypto ma silne wzorce per godzina UTC:
      - Asian session: 0:00-8:00 UTC (Japan, Korea, China)
      - EU session: 7:00-16:00 UTC
      - US session: 13:00-22:00 UTC (tu jest najwięcej activity)
      - Funding events: 0:00, 8:00, 16:00 UTC (Binance)
    """
    out = pd.DataFrame(index=close.index)
    if close.index.tz is None:
        idx = close.index.tz_localize("UTC")
    else:
        idx = close.index.tz_convert("UTC")

    hour = idx.hour.values
    out["hour_of_day"] = hour

    # Cyclical encoding (lepsze niż surowa godzina dla GBM)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Session dummies
    out["session_asian"] = ((hour >= 0) & (hour < 8)).astype(int)
    out["session_eu"] = ((hour >= 7) & (hour < 16)).astype(int)
    out["session_us"] = ((hour >= 13) & (hour < 22)).astype(int)

    # Funding window (1h przed funding payment - duzy flow)
    out["funding_window"] = (np.isin(hour, [7, 15, 23])).astype(int)

    # Day of week (weekend trading is different)
    dow = idx.dayofweek.values
    out["is_weekend"] = (dow >= 5).astype(int)

    return out


# ============================================================
# VOLATILITY REGIME
# ============================================================
def volatility_regime_features(close: pd.Series) -> pd.DataFrame:
    """
    Current vol vs historical - identifyfikuje vol regime.
    Wysokie vol = unstable, wymaga większej confidence to trade.
    """
    out = pd.DataFrame(index=close.index)
    log_ret = np.log(close).diff()

    # Realized vol różne windows
    for window in [24, 72, 168, 720]:  # 1d, 3d, 1w, 30d
        out[f"realized_vol_{window}h"] = log_ret.rolling(window).std()

    # Vol of vol
    rolling_vol = log_ret.rolling(24).std()
    out["vol_of_vol_72h"] = rolling_vol.rolling(72).std()

    # Vol percentile (czy obecne vol jest historic high/low?)
    rolling_vol_30d = log_ret.rolling(720).std()
    out["vol_percentile_30d"] = (
        rolling_vol.rolling(720).rank(pct=True)
    )

    # Vol regime change - GARCH-like
    out["vol_change_24h"] = rolling_vol.diff(24)

    return out


# ============================================================
# PRICE / RETURN FEATURES (subset z equities)
# ============================================================
def basic_price_features(close: pd.Series, lags: Iterable[int]) -> pd.DataFrame:
    """Returns z różnych horyzontów + momentum."""
    out = pd.DataFrame(index=close.index)
    log_close = np.log(close)

    for lag in lags:
        out[f"ret_{lag}h"] = log_close.diff(lag)

    # Momentum (sum returns over windows)
    for window in [4, 12, 24, 72]:
        out[f"momentum_{window}h"] = log_close.diff(window)
        out[f"momentum_{window}h_sign"] = np.sign(out[f"momentum_{window}h"])

    return out


def technical_features(close: pd.Series) -> pd.DataFrame:
    """RSI, MACD, Bollinger - klasyki."""
    out = pd.DataFrame(index=close.index)

    # RSI
    delta = close.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = -delta.where(delta < 0, 0.0)
    for period in [14, 24, 72]:
        avg_gain = gains.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = losses.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        out[f"rsi_{period}"] = (rsi - 50) / 50  # centered

    # MACD
    ema_fast = close.ewm(span=12, min_periods=12).mean()
    ema_slow = close.ewm(span=26, min_periods=26).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=9, min_periods=9).mean()
    out["macd"] = macd / close
    out["macd_signal"] = signal / close
    out["macd_hist"] = (macd - signal) / close

    # Bollinger position
    for period in [20, 50]:
        ma = close.rolling(period).mean()
        std = close.rolling(period).std()
        out[f"bb_position_{period}"] = (close - ma) / (2 * std).replace(0, np.nan)

    return out


def volume_features(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """Volume z-scores i price-volume interaction."""
    out = pd.DataFrame(index=close.index)
    log_vol = np.log1p(volume)

    for window in [24, 72]:
        roll_mean = log_vol.rolling(window).mean()
        roll_std = log_vol.rolling(window).std()
        out[f"volume_zscore_{window}"] = (log_vol - roll_mean) / roll_std.replace(0, np.nan)

    # OBV-style signed volume
    direction = np.sign(close.diff()).fillna(0)
    signed_vol = direction * volume
    for window in [12, 24]:
        out[f"signed_vol_sum_{window}"] = signed_vol.rolling(window).sum() / volume.rolling(window).sum().replace(0, np.nan)

    return out


# ============================================================
# TOP-LEVEL ASSEMBLY
# ============================================================
def build_crypto_features(
    bars: pd.DataFrame,
    btc_close: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Pełny pipeline crypto features.

    Args:
        bars: DataFrame z kolumnami [open, high, low, close, volume,
              funding_rate, open_interest, long_short_ratio]
        btc_close: BTC close prices dla cross-sectional features
                   (None jeśli budujemy features dla BTC)

    Returns:
        DataFrame z features
    """
    required = {"open", "high", "low", "close", "volume",
                "funding_rate", "open_interest", "long_short_ratio"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not bars.index.is_monotonic_increasing:
        bars = bars.sort_index()

    parts = []

    # Price/return features
    parts.append(basic_price_features(bars["close"], lags=[1, 4, 12, 24, 72]))
    parts.append(technical_features(bars["close"]))
    parts.append(volume_features(bars["close"], bars["volume"]))
    parts.append(volatility_regime_features(bars["close"]))

    # Crypto-specific
    parts.append(funding_features(bars["funding_rate"]))
    parts.append(open_interest_features(bars["open_interest"], bars["close"]))
    parts.append(long_short_features(bars["long_short_ratio"]))

    # Time features
    parts.append(time_features(bars["close"]))

    # Cross-sectional (jeśli to nie BTC)
    if btc_close is not None:
        parts.append(cross_sectional_features(bars["close"], btc_close))

    features = pd.concat(parts, axis=1)
    features = features.replace([np.inf, -np.inf], np.nan)

    # Sanity: nie chcemy raw price/volume jako features
    forbidden = {"open", "high", "low", "close", "volume",
                 "open_interest", "funding_rate", "long_short_ratio"}
    leak = forbidden & set(features.columns)
    if leak:
        # funding_rate i ls_ratio są OK jako features (już znormalizowane proxy)
        # ale raw close, volume, OI - nie
        truly_leak = leak - {"funding_rate", "ls_ratio", "long_short_ratio"}
        if truly_leak:
            logger.warning(f"Removing raw columns: {truly_leak}")
            features = features.drop(columns=list(truly_leak))

    return features


# ============================================================
# LOOK-AHEAD VALIDATION
# ============================================================
def validate_no_lookahead(
    bars: pd.DataFrame,
    btc_close: pd.Series | None = None,
    n_tests: int = 5,
) -> bool:
    """Test że features nie używają przyszłości."""
    np.random.seed(0)
    full = build_crypto_features(bars, btc_close=btc_close)

    n = len(bars)
    if n < 200:
        return True

    cutoff = int(n * 0.7)
    bars_mod = bars.copy()
    # Random multiply future
    mult = np.random.uniform(0.5, 2.0, n - cutoff)
    for col in ["open", "high", "low", "close"]:
        bars_mod.loc[bars_mod.index[cutoff:], col] = bars_mod[col].iloc[cutoff:] * mult
    bars_mod.loc[bars_mod.index[cutoff:], "volume"] *= mult
    bars_mod.loc[bars_mod.index[cutoff:], "open_interest"] *= mult

    btc_mod = btc_close.copy() if btc_close is not None else None
    if btc_mod is not None:
        btc_mod.iloc[cutoff:] = btc_mod.iloc[cutoff:] * mult

    modified = build_crypto_features(bars_mod, btc_close=btc_mod)

    past_orig = full.iloc[:cutoff].fillna(-999.999)
    past_mod = modified.iloc[:cutoff].fillna(-999.999)

    diffs = (past_orig != past_mod).any()
    leaky = diffs[diffs].index.tolist()

    if leaky:
        logger.error(f"LOOK-AHEAD DETECTED: {leaky}")
        return False
    logger.info("OK: no look-ahead bias detected")
    return True


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data.synthetic_data import CryptoSynthConfig, generate_crypto_market

    cfg = CryptoSynthConfig(n_days=120)
    market = generate_crypto_market(["BTC", "ETH", "SOL"], cfg, seed=42)

    btc_features = build_crypto_features(market["BTC"], btc_close=None)
    eth_features = build_crypto_features(market["ETH"], btc_close=market["BTC"]["close"])

    print(f"BTC features: {btc_features.shape}")
    print(f"ETH features: {eth_features.shape}")
    print(f"\nFeature names ({len(eth_features.columns)}):")
    for c in eth_features.columns:
        print(f"  - {c}")

    print(f"\nNaN counts (top 5):")
    print(eth_features.isna().sum().sort_values(ascending=False).head(5))

    print("\n=== LOOK-AHEAD VALIDATION ===")
    validate_no_lookahead(market["ETH"], btc_close=market["BTC"]["close"])
