"""
Crypto Swing End-to-End Pipeline.

Setup:
  - Top crypto coins (BTC, ETH, SOL, BNB, ...)
  - 1h bars, 4h decision frequency
  - Long+Short na perpetuals 1x leverage
  - Continuous position sizing based on P(up)
  - Walk-forward validation
  - Realistic Binance Futures costs

Outputs:
  - CV results per fold (AUC, hit rate)
  - Backtest comparison: Random / Always-long / Tech only
  - Per-coin breakdown
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from data.synthetic_data import CryptoSynthConfig, generate_crypto_market
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels
from utils.cross_validation import WalkForwardSplitter
from models.trainer import assemble_training_dataset, train_walk_forward
from backtest.backtester import (
    CryptoBacktestConfig, run_crypto_backtest, calculate_target_position,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pipeline")


def run_pipeline(
    n_days: int = 365,
    symbols: list[str] | None = None,
    seed: int = 42,
):
    if symbols is None:
        symbols = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]

    logger.info("=" * 70)
    logger.info(f"CRYPTO SWING PIPELINE: {n_days} days, {len(symbols)} coins")
    logger.info("=" * 70)

    # 1. SYNTHETIC DATA
    logger.info("[1/7] Generating synthetic crypto market...")
    sd_cfg = CryptoSynthConfig(n_days=n_days)
    market = generate_crypto_market(symbols, sd_cfg, seed=seed)
    logger.info(f"  Generated {len(market)} coins, "
                f"{sum(len(df) for df in market.values())} bars total")

    # Regime distribution
    btc_regimes = market["BTC"]["regime"].value_counts(normalize=True).to_dict()
    logger.info(f"  Regime split: {dict((k, round(v, 2)) for k, v in btc_regimes.items())}")

    # 2. FEATURES per symbol
    logger.info("[2/7] Building features (technical + crypto-specific)...")
    btc_close = market["BTC"]["close"]
    features_per_symbol = {}
    for sym, df in market.items():
        ref_btc = None if sym == "BTC" else btc_close
        features_per_symbol[sym] = build_crypto_features(df, btc_close=ref_btc)
    n_feats = features_per_symbol[symbols[0]].shape[1]
    logger.info(f"  {n_feats} features per coin")

    # 3. LABELS per symbol
    logger.info("[3/7] Computing 4h-rebalancing labels...")
    label_cfg = CryptoLabelConfig(
        horizon_hours=4,
        decision_frequency_hours=4,
        upper_barrier_bps=200,
        lower_barrier_bps=200,
        neutral_zone_bps=50,
        use_triple_barrier=False,  # simple direction prediction
        subtract_funding=True,
    )
    labels_per_symbol = {}
    for sym, df in market.items():
        labels_per_symbol[sym] = make_labels(df["close"], df["funding_rate"], label_cfg)
    total_labels = sum(len(d) for d in labels_per_symbol.values())
    avg_balance = np.mean([d["label"].mean() for d in labels_per_symbol.values()])
    logger.info(f"  Total samples: {total_labels}, avg P(up)={avg_balance:.3f}")

    # 4. ASSEMBLE DATASET
    logger.info("[4/7] Assembling cross-coin dataset...")
    dataset = assemble_training_dataset(
        features_per_ticker=features_per_symbol,
        labels_per_ticker=labels_per_symbol,
        news_features_per_ticker=None,
    )
    logger.info(f"  Dataset shape: {dataset.X.shape}, "
                f"label mean={dataset.y.mean():.3f}")

    # 5. WALK-FORWARD TRAINING
    logger.info("[5/7] Walk-forward training...")
    splitter = WalkForwardSplitter(
        n_splits=4,
        train_ratio=0.5,
        val_ratio=0.1,
        mode="rolling",
    )
    model_params = {
        "max_iter": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
        "random_state": seed,
    }
    result = train_walk_forward(
        dataset, splitter, model_params=model_params, use_sample_weights=True,
    )

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 70)
    print(result.summary().to_string())

    # 6. PREP DATA DLA BACKTESTERA
    logger.info("[6/7] Preparing backtest data...")

    # Predictions: konwertuj all_predictions (z duplicate timestamps cross-symbol)
    # do wide format: index=timestamp, columns=symbol
    all_preds = result.all_predictions
    all_tickers = pd.concat([f.val_tickers for f in result.folds])

    # Build long-format: timestamp, symbol, p_up
    pred_long = pd.DataFrame({
        "timestamp": all_preds.index,
        "symbol": all_tickers.values,
        "p_up": all_preds.values,
    }).reset_index(drop=True)
    # Drop duplicates keeping last (overlapping folds)
    pred_long = pred_long.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    pred_wide = pred_long.pivot(index="timestamp", columns="symbol", values="p_up")

    # Prices wide
    prices_wide = pd.DataFrame({sym: df["close"] for sym, df in market.items()})
    funding_wide = pd.DataFrame({sym: df["funding_rate"] for sym, df in market.items()})

    # 7. BACKTEST porównanie strategii
    logger.info("[7/7] Backtesting...")

    bt_cfg = CryptoBacktestConfig(
        max_position_pct=0.20,
        min_confidence_to_trade=0.55,
        rebalance_threshold_pct=0.30,
        allow_long=True, allow_short=True,
        taker_fee_bps=4.0, slippage_bps=3.0,
        apply_funding=True,
        initial_capital=10_000.0,
        max_concurrent_positions=4,
    )

    print("\n" + "=" * 70)
    print("BACKTEST RESULTS")
    print("=" * 70)

    # ML strategy
    res_ml = run_crypto_backtest(pred_wide, prices_wide, funding_wide, bt_cfg)

    # Random baseline
    rng = np.random.default_rng(seed)
    pred_random = pred_wide.copy()
    pred_random.iloc[:, :] = rng.uniform(0, 1, pred_wide.shape)
    res_random = run_crypto_backtest(pred_random, prices_wide, funding_wide, bt_cfg)

    # Always long
    pred_long_only = pred_wide.copy()
    pred_long_only.iloc[:, :] = 0.85  # high confidence long
    res_long = run_crypto_backtest(pred_long_only, prices_wide, funding_wide, bt_cfg)

    # Always short
    pred_short_only = pred_wide.copy()
    pred_short_only.iloc[:, :] = 0.15
    res_short = run_crypto_backtest(pred_short_only, prices_wide, funding_wide, bt_cfg)

    # Buy and hold BTC (passive)
    pred_bnh = pred_wide.copy()
    pred_bnh.iloc[:, :] = 0.5  # neutral
    pred_bnh["BTC"] = 0.85
    res_bnh = run_crypto_backtest(pred_bnh, prices_wide, funding_wide, bt_cfg)

    comparison = pd.DataFrame({
        "ML Model":      res_ml.metrics,
        "Random":        res_random.metrics,
        "Always Long":   res_long.metrics,
        "Always Short":  res_short.metrics,
        "BTC HODL":      res_bnh.metrics,
    }).T

    priority = ["n_trades", "total_return_pct", "sharpe_ratio", "sortino_ratio",
                "max_drawdown", "cagr", "calmar_ratio", "hours_positive_pct",
                "n_long_trades", "n_short_trades", "trades_per_day"]
    cols = [c for c in priority if c in comparison.columns]
    print("\n" + comparison[cols].round(4).to_string())

    return {
        "result": result,
        "backtests": {
            "ML": res_ml, "Random": res_random,
            "Long": res_long, "Short": res_short, "BTC_HODL": res_bnh,
        },
        "comparison": comparison[cols],
        "market": market,
    }


if __name__ == "__main__":
    out = run_pipeline(n_days=365, seed=42)
