"""
Crypto Synthetic Data Generator.

REALIZM dla SWING crypto strategy:
  - REGIME SWITCHING: bull / bear / chop, każdy z innym driftem i vol
  - FAT TAILS: zwroty z mixture of Gaussians, occasional extreme jumps
  - FUNDING CYCLES: every 8h funding rate, koreluje z trendem
  - OI DYNAMICS: open interest rośnie podczas trendu, dump po liquidations
  - BASIS: spot-perp premium koreluje z sentiment i OI
  - HIGH BTC CORRELATION: alts są mocno skorelowane z BTC (0.6-0.9)
  - LIQUIDATION CASCADES: szybkie spadki po przebiciu OI clusters

Generujemy:
  - Klines (OHLCV) per coin
  - Funding rates (every 8h, per coin)
  - Open Interest (per hour, per coin)
  - Long/Short ratio (proxy for sentiment)
  - Synthetic news z timestampami
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CryptoSynthConfig:
    n_days: int = 365
    bars_per_day: int = 24              # 1h bars
    base_price_btc: float = 30000.0
    base_price_eth: float = 2000.0

    # Regime switching parameters
    bull_drift_annual: float = 1.5      # +150% annual w bull
    bear_drift_annual: float = -0.4     # -40% annual w bear
    chop_drift_annual: float = 0.0
    bull_vol_annual: float = 0.6        # 60% annual vol w bull
    bear_vol_annual: float = 1.0        # higher w bear (panic)
    chop_vol_annual: float = 0.4

    # Reżimy: avg długość per regime (dni)
    bull_avg_days: int = 90
    bear_avg_days: int = 60
    chop_avg_days: int = 45

    # Fat tail jumps
    jump_prob_per_bar: float = 0.005
    jump_size_std: float = 0.04

    # Funding rate dynamics
    base_funding_per_8h: float = 0.0001  # 0.01% baseline
    funding_trend_sensitivity: float = 0.0005

    # OI dynamics
    base_oi_btc: float = 5e9
    oi_growth_in_trend: float = 0.005   # 0.5%/h podczas trendu

    # Cross-correlation
    btc_alt_correlation_bull: float = 0.85
    btc_alt_correlation_bear: float = 0.95   # alts crash together harder

    # Volume
    base_volume_btc: float = 1e9        # daily volume
    volume_vol_correlation: float = 0.7


# ============================================================
# REGIME GENERATION
# ============================================================
class RegimeGenerator:
    """Generuje sekwencję reżimów (bull/bear/chop) z markov-like switching."""

    REGIMES = ["bull", "bear", "chop"]

    # Transition matrix: row=from, col=to
    # Po bull częściej idzie chop niż bear (top is process not event)
    TRANSITION = {
        "bull": {"bull": 0.0, "chop": 0.7, "bear": 0.3},
        "bear": {"bull": 0.2, "chop": 0.5, "bear": 0.0},
        "chop": {"bull": 0.5, "chop": 0.0, "bear": 0.5},
    }

    def __init__(self, config: CryptoSynthConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng

    def generate(self, n_days: int) -> list[tuple[str, int]]:
        """Lista (regime_name, n_days) sumującą się do n_days."""
        avg_days = {
            "bull": self.config.bull_avg_days,
            "bear": self.config.bear_avg_days,
            "chop": self.config.chop_avg_days,
        }

        regimes = []
        days_left = n_days
        current = self.rng.choice(self.REGIMES)
        while days_left > 0:
            # Sample length z exponential
            length = max(7, int(self.rng.exponential(avg_days[current])))
            length = min(length, days_left)
            regimes.append((current, length))
            days_left -= length
            # Transition - normalize żeby uniknąć FP drift
            probs = np.array(list(self.TRANSITION[current].values()), dtype=float)
            probs = probs / probs.sum()
            keys = list(self.TRANSITION[current].keys())
            current = self.rng.choice(keys, p=probs)
        return regimes


# ============================================================
# CORE GENERATOR
# ============================================================
class CryptoMarketGenerator:
    """Generuje skorelowane crypto market: BTC factor + alty + funding + OI."""

    def __init__(self, config: CryptoSynthConfig, seed: int = 42):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.regime_gen = RegimeGenerator(config, self.rng)

    def _regime_params(self, regime: str) -> dict:
        cfg = self.config
        if regime == "bull":
            return {
                "drift": cfg.bull_drift_annual / (365 * 24),
                "vol": cfg.bull_vol_annual / np.sqrt(365 * 24),
                "alt_corr": cfg.btc_alt_correlation_bull,
            }
        elif regime == "bear":
            return {
                "drift": cfg.bear_drift_annual / (365 * 24),
                "vol": cfg.bear_vol_annual / np.sqrt(365 * 24),
                "alt_corr": cfg.btc_alt_correlation_bear,
            }
        else:  # chop
            return {
                "drift": cfg.chop_drift_annual / (365 * 24),
                "vol": cfg.chop_vol_annual / np.sqrt(365 * 24),
                "alt_corr": 0.7,
            }

    def generate_btc(self) -> pd.DataFrame:
        """Generuje BTC jako 'market factor' + funding + OI."""
        cfg = self.config
        n_days = cfg.n_days
        n_bars = n_days * cfg.bars_per_day

        # Reżimy
        regime_seq = self.regime_gen.generate(n_days)
        regime_per_bar = []
        for reg, days in regime_seq:
            regime_per_bar.extend([reg] * (days * cfg.bars_per_day))
        regime_per_bar = regime_per_bar[:n_bars]

        # Returns
        returns = np.zeros(n_bars)
        for i, reg in enumerate(regime_per_bar):
            params = self._regime_params(reg)
            # Mixture: small Gaussian + tail
            if self.rng.random() < cfg.jump_prob_per_bar:
                jump = self.rng.normal(0, cfg.jump_size_std)
                # W bear marketach, ujemne jumpy częstsze
                if reg == "bear" and self.rng.random() < 0.6:
                    jump = -abs(jump)
                returns[i] = jump
            else:
                returns[i] = self.rng.normal(params["drift"], params["vol"])

        # Cumulative price
        log_price = np.log(cfg.base_price_btc) + np.cumsum(returns)
        close = np.exp(log_price)

        # OHLC
        open_ = np.empty(n_bars)
        open_[0] = cfg.base_price_btc
        intra_vol = np.array([self._regime_params(r)["vol"] for r in regime_per_bar]) * 0.5
        open_[1:] = close[:-1] * (1 + self.rng.normal(0, intra_vol[1:] * 0.1))
        wiggle = np.abs(self.rng.normal(0, intra_vol * 1.5, n_bars))
        max_oc = np.maximum(open_, close)
        min_oc = np.minimum(open_, close)
        high = max_oc * (1 + wiggle)
        low = min_oc * (1 - wiggle)

        # Volume - lognormal z volatility correlation
        abs_returns = np.abs(returns)
        vol_factor = 1 + 4 * abs_returns / (abs_returns.std() + 1e-9)
        log_vol_innov = self.rng.normal(0, 0.4, n_bars)
        volume = (cfg.base_volume_btc / cfg.bars_per_day * vol_factor *
                  np.exp(log_vol_innov)).astype(float)

        # Funding rate per 8h - rośnie z rajdem (longi płacą)
        n_funding = n_bars // 8 + 1
        # Trend lookback per funding period
        funding_rates = []
        for f_idx in range(n_funding):
            start = f_idx * 8
            end = min(start + 8, n_bars)
            recent_ret = returns[max(0, end - 24):end].sum()
            base_funding = cfg.base_funding_per_8h
            trend_component = recent_ret * cfg.funding_trend_sensitivity * 100
            noise = self.rng.normal(0, cfg.base_funding_per_8h * 2)
            funding_rates.append(base_funding + trend_component + noise)
        # Expand do per-bar (constant w obrebie 8h cyklu)
        funding_per_bar = np.repeat(funding_rates, 8)[:n_bars]

        # Open Interest - rośnie podczas trendów, dumps na big down moves
        oi = np.zeros(n_bars)
        oi[0] = cfg.base_oi_btc
        for i in range(1, n_bars):
            params = self._regime_params(regime_per_bar[i])
            growth = cfg.oi_growth_in_trend * (1 if params["drift"] > 0 else -0.5)
            shock = self.rng.normal(0, 0.005)
            # Big down moves trigger liquidation cascades (OI dump)
            if returns[i] < -0.03:
                shock -= 0.05
            oi[i] = oi[i - 1] * (1 + growth + shock)
            oi[i] = max(oi[i], oi[i - 1] * 0.5)  # nie spada więcej niż 50%

        # Long/Short ratio (sentiment proxy)
        # W bullu więcej longów, w bearze więcej shortów (ale top-heavy contrary indicator)
        ls_ratio = np.zeros(n_bars)
        for i in range(n_bars):
            params = self._regime_params(regime_per_bar[i])
            base = 1.0 + (params["drift"] * 1000)  # bull -> >1, bear -> <1
            ls_ratio[i] = max(0.3, base + self.rng.normal(0, 0.1))

        # Generate timestamps
        start_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        timestamps = pd.date_range(start_time, periods=n_bars, freq="1h")

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "funding_rate": funding_per_bar,
            "open_interest": oi,
            "long_short_ratio": ls_ratio,
            "regime": regime_per_bar,
        }, index=timestamps)
        df.index.name = "timestamp"
        df.attrs["symbol"] = "BTCUSDT"
        # Zachowaj returns dla generowania altów
        df.attrs["log_returns"] = returns

        return df

    def generate_alt(self, symbol: str, btc_df: pd.DataFrame, beta_base: float) -> pd.DataFrame:
        """Generuje alt skorelowany z BTC z idiosyncratic noise."""
        cfg = self.config
        n = len(btc_df)
        btc_returns = btc_df.attrs["log_returns"]
        regimes = btc_df["regime"].values

        # Beta varies z reżimem
        idio_returns = np.zeros(n)
        alt_returns = np.zeros(n)
        for i, reg in enumerate(regimes):
            params = self._regime_params(reg)
            corr = params["alt_corr"]
            # Idio component
            idio_vol = params["vol"] * 1.3   # alts są bardziej vol
            idio_returns[i] = self.rng.normal(0, idio_vol)
            # Combine
            beta = beta_base + self.rng.normal(0, 0.05)
            alt_returns[i] = beta * btc_returns[i] * corr + idio_returns[i] * np.sqrt(1 - corr**2)

        # Add coin-specific jumps (own news cycle)
        jumps_n = self.rng.poisson(cfg.jump_prob_per_bar * n)
        jump_indices = self.rng.choice(n, size=jumps_n, replace=False)
        for ji in jump_indices:
            alt_returns[ji] += self.rng.normal(0, cfg.jump_size_std * 1.5)

        # Initial price scaled
        base_price_alt = cfg.base_price_btc * 0.001 if symbol != "ETH" else cfg.base_price_eth
        log_price = np.log(base_price_alt) + np.cumsum(alt_returns)
        close = np.exp(log_price)

        # OHLC
        open_ = np.empty(n)
        open_[0] = base_price_alt
        intra_vol = 0.005
        open_[1:] = close[:-1] * (1 + self.rng.normal(0, intra_vol, n - 1))
        wiggle = np.abs(self.rng.normal(0, 0.01, n))
        high = np.maximum(open_, close) * (1 + wiggle)
        low = np.minimum(open_, close) * (1 - wiggle)

        # Volume scaled
        scale = 0.05 if symbol != "ETH" else 0.5
        abs_ret = np.abs(alt_returns)
        vol_factor = 1 + 4 * abs_ret / (abs_ret.std() + 1e-9)
        log_vol_innov = self.rng.normal(0, 0.5, n)
        volume = (cfg.base_volume_btc / cfg.bars_per_day * scale *
                  vol_factor * np.exp(log_vol_innov)).astype(float)

        # Funding (mniej skorelowany z trendem niż BTC, więcej noise)
        funding = btc_df["funding_rate"].values + self.rng.normal(0, 5e-5, n)

        # OI scaled
        oi_scale = 0.1 if symbol != "ETH" else 0.4
        oi = btc_df["open_interest"].values * oi_scale * (1 + self.rng.normal(0, 0.05, n))

        # Long/short ratio
        ls = btc_df["long_short_ratio"].values + self.rng.normal(0, 0.15, n)
        ls = np.maximum(ls, 0.2)

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "funding_rate": funding,
            "open_interest": oi,
            "long_short_ratio": ls,
            "regime": regimes,
        }, index=btc_df.index)
        df.attrs["symbol"] = f"{symbol}USDT"
        df.attrs["log_returns"] = alt_returns
        return df


# ============================================================
# TOP-LEVEL
# ============================================================
def generate_crypto_market(
    symbols: list[str],
    config: CryptoSynthConfig,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generuje pełen market: BTC jako anchor + alts."""
    gen = CryptoMarketGenerator(config, seed=seed)

    btc_df = gen.generate_btc()
    result = {"BTC": btc_df}

    # Beta presets dla różnych alts
    beta_map = {
        "ETH": 1.0,
        "SOL": 1.6,
        "BNB": 0.8,
        "AVAX": 1.5,
        "ADA": 1.3,
        "DOT": 1.2,
        "LINK": 1.4,
        "UNI": 1.3,
        "XRP": 0.9,
        "DOGE": 1.8,   # most volatile, meme
        "MATIC": 1.4,
    }

    for symbol in symbols:
        if symbol == "BTC":
            continue
        beta = beta_map.get(symbol, 1.2)
        result[symbol] = gen.generate_alt(symbol, btc_df, beta)

    return result


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == "__main__":
    cfg = CryptoSynthConfig(n_days=180)
    market = generate_crypto_market(
        symbols=["BTC", "ETH", "SOL", "DOGE", "AVAX"],
        config=cfg,
        seed=42,
    )

    print("=== GENERATED MARKET ===")
    for sym, df in market.items():
        rets = df["close"].pct_change().dropna()
        regimes = df["regime"].value_counts(normalize=True)
        print(f"\n{sym}: {len(df)} bars")
        print(f"  Price range: [{df['close'].min():.2f}, {df['close'].max():.2f}]")
        print(f"  Hourly return std: {rets.std()*100:.2f}%")
        print(f"  Regime distribution: {regimes.to_dict()}")
        print(f"  Funding rate: mean={df['funding_rate'].mean()*100:.4f}%/8h, "
              f"std={df['funding_rate'].std()*100:.4f}%")
        print(f"  L/S ratio: mean={df['long_short_ratio'].mean():.2f}")

    # Check correlation BTC vs alts
    print("\n=== CORRELATIONS (returns vs BTC) ===")
    btc_rets = market["BTC"]["close"].pct_change().dropna()
    for sym, df in market.items():
        if sym == "BTC":
            continue
        alt_rets = df["close"].pct_change().dropna()
        common = btc_rets.index.intersection(alt_rets.index)
        corr = btc_rets.loc[common].corr(alt_rets.loc[common])
        print(f"  {sym}: corr={corr:.3f}")

    # BTC total return per regime - sanity check
    print("\n=== BTC RETURNS PER REGIME ===")
    btc = market["BTC"]
    btc["log_ret"] = np.log(btc["close"] / btc["close"].shift(1))
    for reg in ["bull", "bear", "chop"]:
        mask = btc["regime"] == reg
        if mask.sum() > 0:
            total_ret = btc.loc[mask, "log_ret"].sum() * 100
            n_bars = mask.sum()
            n_days = n_bars / 24
            ann_ret = total_ret / n_days * 365
            print(f"  {reg}: {n_bars} bars ({n_days:.0f} days), "
                  f"total log-ret={total_ret:.1f}%, annualized~{ann_ret:.0f}%")
