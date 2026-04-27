"""
Final test: model z TYLKO top features vs full features.

Hipoteza: drop'owanie 50 useless features powinno:
  - Nie zmniejszyć Sharpe (top features zawierają cały sygnał)
  - Zmniejszyć overfit (mniej parametrów do dopasowania)
  - Przyspieszyć trening
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from data.synthetic_data import CryptoSynthConfig, generate_crypto_market
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels
from utils.cross_validation import WalkForwardSplitter
from models.trainer import assemble_training_dataset, train_walk_forward
from backtest.backtester import CryptoBacktestConfig, run_crypto_backtest

logging.basicConfig(level=logging.WARNING, format="%(message)s")


# Top features wybrane na podstawie permutation importance
TOP_FEATURES_TIER_1 = [  # Importance > 0.005
    "funding_zscore_24", "funding_rate", "funding_zscore_168",
    "funding_rate_abs", "rs_change_24h", "ls_zscore_72",
    "funding_mean_72", "funding_zscore_72", "ret_72h",
]

TOP_FEATURES_TIER_2 = TOP_FEATURES_TIER_1 + [  # Importance > 0.002
    "ls_zscore_24", "realized_vol_72h", "rs_change_72h",
    "vol_of_vol_72h", "bb_position_20", "realized_vol_720h",
    "funding_lag_1", "macd_hist", "oi_change_4h",
    "rsi_72", "ls_ratio", "alpha_btc_24h",
    "oi_zscore_72", "funding_sign", "funding_lag_3",
    "funding_cumul_72h",
]


def quick_eval(
    market: dict,
    label_cfg: CryptoLabelConfig,
    bt_cfg: CryptoBacktestConfig,
    feature_subset: list[str] | None = None,
    label_str: str = "",
) -> dict:
    btc_close = market["BTC"]["close"]
    features_per_sym = {}
    for sym, df in market.items():
        full_feats = build_crypto_features(df, btc_close=None if sym == "BTC" else btc_close)
        if feature_subset is not None:
            available = [f for f in feature_subset if f in full_feats.columns]
            features_per_sym[sym] = full_feats[available]
        else:
            features_per_sym[sym] = full_feats

    labels_per_sym = {
        sym: make_labels(df["close"], df["funding_rate"], label_cfg)
        for sym, df in market.items()
    }

    dataset = assemble_training_dataset(
        features_per_ticker=features_per_sym,
        labels_per_ticker=labels_per_sym,
        news_features_per_ticker=None,
    )

    splitter = WalkForwardSplitter(n_splits=4, train_ratio=0.5, val_ratio=0.1, mode="rolling")
    model_params = {
        "max_iter": 200, "max_depth": 5, "learning_rate": 0.05,
        "min_samples_leaf": 30, "l2_regularization": 1.0, "random_state": 42,
    }
    result = train_walk_forward(dataset, splitter, model_params=model_params, use_sample_weights=True)

    all_preds = result.all_predictions
    all_tickers = pd.concat([f.val_tickers for f in result.folds])
    pred_long = pd.DataFrame({
        "timestamp": all_preds.index, "symbol": all_tickers.values, "p_up": all_preds.values,
    }).reset_index(drop=True).drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    pred_wide = pred_long.pivot(index="timestamp", columns="symbol", values="p_up")

    prices_wide = pd.DataFrame({sym: df["close"] for sym, df in market.items()})
    funding_wide = pd.DataFrame({sym: df["funding_rate"] for sym, df in market.items()})
    bt_result = run_crypto_backtest(pred_wide, prices_wide, funding_wide, bt_cfg)

    avg_auc = float(np.mean([f.auc for f in result.folds]))
    return {
        "label": label_str,
        "n_features": dataset.X.shape[1],
        "cv_auc": avg_auc,
        "n_trades": bt_result.metrics.get("n_trades", 0),
        "total_return_pct": bt_result.metrics.get("total_return_pct", 0),
        "sharpe": bt_result.metrics.get("sharpe_ratio", 0),
        "sortino": bt_result.metrics.get("sortino_ratio", 0),
        "max_dd": bt_result.metrics.get("max_drawdown", 0),
    }


def main():
    print("=" * 80)
    print("FEATURE REDUCTION TEST")
    print("=" * 80)

    sd_cfg = CryptoSynthConfig(n_days=120)
    symbols = ["BTC", "ETH", "SOL"]
    market = generate_crypto_market(symbols, sd_cfg, seed=42)

    label_cfg = CryptoLabelConfig(
        horizon_hours=4, decision_frequency_hours=4,
        upper_barrier_bps=200, lower_barrier_bps=200,
        neutral_zone_bps=50, use_triple_barrier=False, subtract_funding=True,
    )
    bt_cfg = CryptoBacktestConfig(
        max_position_pct=0.20, min_confidence_to_trade=0.55,
        rebalance_threshold_pct=0.30, allow_long=True, allow_short=True,
        taker_fee_bps=4.0, slippage_bps=3.0, apply_funding=True,
        initial_capital=10_000.0, max_concurrent_positions=3,
    )

    results = []

    print("\n[1/3] All features (~83)")
    res = quick_eval(market, label_cfg, bt_cfg, label_str="All features")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, n_feat={res['n_features']}")

    print("\n[2/3] Top 25 features (importance > 0.002)")
    res = quick_eval(market, label_cfg, bt_cfg, feature_subset=TOP_FEATURES_TIER_2,
                     label_str="Top 25")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, n_feat={res['n_features']}")

    print("\n[3/3] Top 9 features (importance > 0.005) - minimal model")
    res = quick_eval(market, label_cfg, bt_cfg, feature_subset=TOP_FEATURES_TIER_1,
                     label_str="Top 9")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, n_feat={res['n_features']}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    full = results[0]
    minimal = results[2]
    sharpe_change = (minimal["sharpe"] / full["sharpe"] - 1) * 100 if full["sharpe"] != 0 else 0
    print(f"\nFull → Minimal model:")
    print(f"  Features:  {full['n_features']} → {minimal['n_features']}  ({minimal['n_features']/full['n_features']:.0%})")
    print(f"  Sharpe:    {full['sharpe']:.2f} → {minimal['sharpe']:.2f}  ({sharpe_change:+.1f}%)")
    print(f"  AUC:       {full['cv_auc']:.3f} → {minimal['cv_auc']:.3f}")

    if minimal["sharpe"] >= full["sharpe"] * 0.8:
        print("\n✅ Drastycznie zredukowany model = praktycznie ten sam edge.")
        print("   Top 9 features zawiera ~80%+ sygnału. Ogromna redukcja overfit risk.")
    else:
        print("\n⚠️  Redukcja zaszkodziła - sygnał jest rozproszony, potrzeba więcej features")


if __name__ == "__main__":
    main()
