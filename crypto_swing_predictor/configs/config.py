"""
Konfig dla Crypto Swing Predictor.

SETUP:
  - Universe: top 10-15 crypto by liquidity
  - Direction: Long + Short na perpetuals 1x (no leverage)
  - Holding: 4h rebalancing
  - Position sizing: continuous (proportional to confidence)
  - Strategy: news/sentiment-driven swing
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data_storage"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

for d in [RAW_DIR, PROCESSED_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# UNIVERSE - top 12 crypto by liquidity & data availability
# ============================================================
# Wybór: top płynność na Binance Perpetuals + diverse coverage sektorów
UNIVERSE: List[str] = [
    # Layer-1 majors (najlepiej "blue chip" exposure)
    "BTC", "ETH", "SOL", "BNB",
    # Smart contract platforms / Alt L1s
    "AVAX", "ADA", "DOT",
    # DeFi
    "LINK", "UNI",
    # High-vol majors
    "XRP", "DOGE",
    # Layer-2
    "MATIC",
]

# Quote currency dla perpetuals
QUOTE_CURRENCY = "USDT"
EXCHANGE = "binance"  # docelowo: binance perp futures


# ============================================================
# TIME / FREQUENCY
# ============================================================
@dataclass
class TimeConfig:
    # 1h bary jako primary, agregacja do 4h decision window
    bar_frequency: str = "1h"
    decision_frequency_hours: int = 4   # rebalancing co 4h

    # Crypto = 24/7 - brak session
    timezone: str = "UTC"

    # Train period - zaczynamy od post-2020 (post-COVID, dojrzały rynek)
    train_start: str = "2021-01-01"
    train_end: str = "2023-12-31"
    val_start: str = "2024-01-01"
    val_end: str = "2024-12-31"
    test_start: str = "2025-01-01"
    test_end: str = "2026-04-01"


# ============================================================
# TARGET / LABELS
# ============================================================
@dataclass
class TargetConfig:
    """
    Dla 4h rebalancing: predict P(up) w oknie 4h.

    NIE używamy triple barrier z volatility-adjusted - w krypto vol
    skacze tak gwałtownie że rolling vol estimate jest często fałszywa.

    Zamiast tego: stałe bps barriers + vertical timeout.
    """
    horizon_hours: int = 4              # 4h forward

    # Barriery w bps zamiast sigm (krypto vol jest zbyt niestabilna)
    upper_barrier_bps: int = 200        # +2% take-profit
    lower_barrier_bps: int = 200        # -2% stop-loss
    neutral_zone_bps: int = 50          # |ret| < 0.5% -> drop sample

    # Czy używać triple barrier czy prosty "P(price up po 4h)"
    use_triple_barrier: bool = False    # False = simple direction


# ============================================================
# CRYPTO-SPECIFIC FEATURES
# ============================================================
@dataclass
class FeatureConfig:
    # Standard technical (przeniesione z equities)
    use_returns: bool = True
    use_momentum: bool = True
    use_volatility: bool = True
    use_volume: bool = True
    use_technical: bool = True   # RSI, MACD, BB

    # Crypto-specific
    use_funding_rate: bool = True
    use_open_interest: bool = True
    use_long_short_ratio: bool = True
    use_basis: bool = True              # spot-perp premium
    use_taker_buy_ratio: bool = True    # buy taker / total taker

    # Cross-sectional
    use_btc_correlation: bool = True    # beta vs BTC
    use_eth_correlation: bool = True    # alpha vs ETH
    use_relative_strength: bool = True  # vs market basket

    # Time features (limited, 24/7)
    use_hour_of_day: bool = True        # crypto ma wzorce per UTC hour
    use_funding_window: bool = True     # 8h przed funding ma significant flow

    # Lags
    return_lags_hours: List[int] = field(default_factory=lambda: [1, 4, 12, 24, 72, 168])
    funding_lags: List[int] = field(default_factory=lambda: [1, 3, 9])
    oi_lags: List[int] = field(default_factory=lambda: [1, 4, 24])


# ============================================================
# NLP / SENTIMENT
# ============================================================
@dataclass
class NLPConfig:
    # Crypto-specific sentiment - FinBERT vanilla nie zna "wagmi"
    # Najlepsze opcje (wymagają torch + transformers w prod):
    #   - ElKulako/cryptobert
    #   - kk08/CryptoBERT
    #   - distilbert finetuned na crypto (custom)
    base_model: str = "ElKulako/cryptobert"

    # Window agregacji per coin
    sentiment_window_hours: int = 24    # 1 dzień

    # Tweet-specific
    min_tweet_followers: int = 1000     # spam filter
    use_influencer_weights: bool = True
    influencer_list: List[str] = field(default_factory=lambda: [
        "elonmusk", "VitalikButerin", "cz_binance", "saylor",
        "APompliano", "cathiedwood", "balajis",
    ])

    # Source priority
    news_sources: List[str] = field(default_factory=lambda: [
        "twitter", "reddit_r_cryptocurrency", "coindesk", "cointelegraph",
        "theblock", "decrypt",
    ])


# ============================================================
# STRATEGY / TRADING
# ============================================================
@dataclass
class StrategyConfig:
    # Direction
    allow_long: bool = True
    allow_short: bool = True
    allow_flat: bool = True             # czasem nie ma sygnału

    # Position sizing (continuous, Kelly-capped)
    max_position_pct: float = 0.20      # 20% kapitału per coin max
    kelly_fraction_cap: float = 0.25    # max 25% Kelly (very conservative)
    min_confidence_to_trade: float = 0.55  # P(up)<0.55 i P(up)>0.45 -> flat

    # Concurrency
    max_concurrent_positions: int = 5   # max 5 coinów na raz

    # Rebalancing
    rebalance_threshold_pct: float = 0.30  # target_pos zmieni o 30%+ -> rebalansuj
    
    # Risk limits
    daily_loss_limit_pct: float = 0.03  # -3% w dniu = stop trading
    max_drawdown_pct: float = 0.20      # -20% portfolio = stop until manual review


# ============================================================
# COSTS (Binance Futures realistic)
# ============================================================
@dataclass
class CostsConfig:
    # Binance Perpetuals (VIP 0)
    maker_fee_bps: float = -1.0         # rebate -0.01% (negative = zarabiasz)
    taker_fee_bps: float = 4.0          # 0.04%

    # Slippage estimate (zależy od coina, top 10 ~3-5 bps)
    slippage_bps_btc: float = 1.0
    slippage_bps_top10: float = 3.0
    slippage_bps_top50: float = 8.0

    # Funding rate (annualized assumption ~10%)
    # Realnie: -0.01% to +0.01% per 8h, średnio ~0
    expected_annual_funding_pct: float = 5.0  # historicznie longowanie kosztuje

    # Default: zakładamy taker (market order) bo dla 4h decisions limit może nie wypełnić
    default_use_taker: bool = True


# ============================================================
# VALIDATION
# ============================================================
@dataclass
class ValidationConfig:
    n_splits: int = 5
    train_window_days: int = 365 * 2    # 2 lata train
    val_window_days: int = 90           # 3 miesiące val
    embargo_pct: float = 0.02           # 2% embargo (krypto ma silniejszą serial corr)

    # Performance gates
    min_sharpe_oos: float = 1.0         # wymagane na OOS
    max_drawdown_threshold: float = 0.25
    min_hit_rate: float = 0.52


# ============================================================
# GLOBAL
# ============================================================
@dataclass
class Config:
    time: TimeConfig = field(default_factory=TimeConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    nlp: NLPConfig = field(default_factory=NLPConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    costs: CostsConfig = field(default_factory=CostsConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    universe: List[str] = field(default_factory=lambda: UNIVERSE)
    quote_currency: str = QUOTE_CURRENCY
    exchange: str = EXCHANGE
    random_seed: int = 42


CONFIG = Config()


if __name__ == "__main__":
    print(f"Universe: {len(CONFIG.universe)} coins: {CONFIG.universe}")
    print(f"Bar freq: {CONFIG.time.bar_frequency}, "
          f"decision: {CONFIG.time.decision_frequency_hours}h")
    print(f"Target: {CONFIG.target.upper_barrier_bps}bps barriers, "
          f"horizon {CONFIG.target.horizon_hours}h")
    print(f"Costs: taker={CONFIG.costs.taker_fee_bps}bps, "
          f"slippage={CONFIG.costs.slippage_bps_top10}bps")
    print(f"Strategy: max_pos={CONFIG.strategy.max_position_pct*100}%, "
          f"long={CONFIG.strategy.allow_long}, short={CONFIG.strategy.allow_short}")
