"""
Run pipeline on REAL Binance data.
Same architecture as run_pipeline.py, but uses real_data_loader instead of synthetic.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from data.real_data_loader import load_all_symbols
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels
from utils.cross_validation import WalkForwardSplitter
from models.trainer import assemble_training_dataset, train_walk_forward
from backtest.backtester import CryptoBacktestConfig, run_crypto_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pipeline_real")


def run():
    symbols = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]

    logger.info("=" * 70)
    logger.info("CRYPTO SWING PIPELINE - REAL BINANCE DATA")
    logger.info("=" * 70)

    # 1. LOAD REAL DATA
    logger.info("[1/7] Loading real Binance data...")
    market = load_all_symbols(symbols)

    btc = market["BTC"]
    n_days = (btc.index.max() - btc.index.min()).days
    btc_return = (btc["close"].iloc[-1] / btc["close"].iloc[0] - 1) * 100
    logger.info(f"  Period: {btc.index.min().date()} -> {btc.index.max().date()} ({n_days} days)")
    logger.info(f"  BTC buy-and-hold return: {btc_return:+.1f}%")

    # 2. FEATURES
    logger.info("[2/7] Building features...")
    btc_close = market["BTC"]["close"]
    features_per_sym = {
        sym: build_crypto_features(df, btc_close=None if sym == "BTC" else btc_close)
        for sym, df in market.items()
    }
    logger.info(f"  {features_per_sym[symbols[0]].shape[1]} features per coin")

    # 3. LABELS
    logger.info("[3/7] Computing 4h labels...")
    label_cfg = CryptoLabelConfig(
        horizon_hours=4, decision_frequency_hours=4,
        upper_barrier_bps=200, lower_barrier_bps=200,
        neutral_zone_bps=50, use_triple_barrier=False,
        subtract_funding=True,
    )
    labels_per_sym = {
        sym: make_labels(df["close"], df["funding_rate"], label_cfg)
        for sym, df in market.items()
    }
    total = sum(len(d) for d in labels_per_sym.values())
    avg_balance = np.mean([d["label"].mean() for d in labels_per_sym.values()])
    logger.info(f"  {total} samples, avg P(up)={avg_balance:.3f}")

    # 4. ASSEMBLE
    logger.info("[4/7] Assembling dataset...")
    dataset = assemble_training_dataset(
        features_per_ticker=features_per_sym,
        labels_per_ticker=labels_per_sym,
        news_features_per_ticker=None,
    )
    logger.info(f"  Dataset shape: {dataset.X.shape}")

    # 5. TRAIN
    logger.info("[5/7] Walk-forward training...")
    splitter = WalkForwardSplitter(
        n_splits=4, train_ratio=0.5, val_ratio=0.1, mode="rolling",
    )
    model_params = {
        "max_iter": 200, "max_depth": 5, "learning_rate": 0.05,
        "min_samples_leaf": 30, "l2_regularization": 1.0, "random_state": 42,
    }
    result = train_walk_forward(
        dataset, splitter, model_params=model_params, use_sample_weights=True,
    )

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION RESULTS (REAL DATA)")
    print("=" * 70)
    print(result.summary().to_string())

    # 6. PREP BACKTEST DATA
    all_preds = result.all_predictions
    all_tickers = pd.concat([f.val_tickers for f in result.folds])
    pred_long = pd.DataFrame({
        "timestamp": all_preds.index,
        "symbol": all_tickers.values,
        "p_up": all_preds.values,
    }).reset_index(drop=True).drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    pred_wide = pred_long.pivot(index="timestamp", columns="symbol", values="p_up")

    prices_wide = pd.DataFrame({sym: df["close"] for sym, df in market.items()})
    funding_wide = pd.DataFrame({sym: df["funding_rate"] for sym, df in market.items()})

    # 7. BACKTEST
    logger.info("[6/7] Backtesting strategies...")
    bt_cfg = CryptoBacktestConfig(
        max_position_pct=0.20, min_confidence_to_trade=0.55,
        rebalance_threshold_pct=0.30, allow_long=True, allow_short=True,
        taker_fee_bps=4.0, slippage_bps=3.0, apply_funding=True,
        initial_capital=10_000.0, max_concurrent_positions=4,
    )

    res_ml = run_crypto_backtest(pred_wide, prices_wide, funding_wide, bt_cfg)

    # Random baseline
    rng = np.random.default_rng(42)
    pred_random = pred_wide.copy()
    pred_random.iloc[:, :] = rng.uniform(0, 1, pred_wide.shape)
    res_random = run_crypto_backtest(pred_random, prices_wide, funding_wide, bt_cfg)

    # BTC HODL
    pred_bnh = pred_wide.copy()
    pred_bnh.iloc[:, :] = 0.5
    pred_bnh["BTC"] = 0.85
    res_bnh = run_crypto_backtest(pred_bnh, prices_wide, funding_wide, bt_cfg)

    # Always long all
    pred_long_all = pred_wide.copy()
    pred_long_all.iloc[:, :] = 0.85
    res_long = run_crypto_backtest(pred_long_all, prices_wide, funding_wide, bt_cfg)

    print("\n" + "=" * 70)
    print("BACKTEST RESULTS - REAL BINANCE DATA")
    print(f"Period: {btc.index.min().date()} -> {btc.index.max().date()} ({n_days} days)")
    print(f"BTC buy-and-hold: {btc_return:+.1f}%")
    print("=" * 70)

    comparison = pd.DataFrame({
        "ML Model":     res_ml.metrics,
        "Random":       res_random.metrics,
        "BTC HODL":     res_bnh.metrics,
        "All Long":     res_long.metrics,
    }).T
    priority = ["n_trades", "total_return_pct", "sharpe_ratio", "sortino_ratio",
                "max_drawdown", "cagr", "calmar_ratio", "hours_positive_pct",
                "n_long_trades", "n_short_trades"]
    cols = [c for c in priority if c in comparison.columns]
    print("\n" + comparison[cols].round(4).to_string())

    # Realistic interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    ml_sharpe = res_ml.metrics.get("sharpe_ratio", 0)
    ml_return = res_ml.metrics.get("total_return_pct", 0)
    ml_dd = res_ml.metrics.get("max_drawdown", 0)
    print(f"\nML Model real-data Sharpe: {ml_sharpe:.2f}")
    print(f"  Synthetic Sharpe was 31, real ~{ml_sharpe:.1f} = {abs(ml_sharpe/31)*100:.0f}% of synth")

    if ml_sharpe > 2.0:
        print("  🚀 EXCELLENT - >2.0 Sharpe na real data to rare")
        print("  ⚠️  CAVEAT: 1 rok to mała próbka. Walidacja na 3+ latach przed real money.")
    elif ml_sharpe > 1.0:
        print("  ✅ GOOD - Sharpe >1.0 to realistyczne profitable territory dla retail")
    elif ml_sharpe > 0.5:
        print("  📊 MARGINAL - jest sygnał ale słaby. Wymaga improvements (news, OI, more data)")
    elif ml_sharpe > 0:
        print("  ⚠️  WEAK - mały edge nie pokrywa kosztów konsystentnie")
    else:
        print("  ❌ NO EDGE - model nie znajduje sygnału na realnych danych")
        print("  Co dalej: dodać sentiment features, więcej historii, fine-tuning")

    return res_ml, comparison


if __name__ == "__main__":
    run()