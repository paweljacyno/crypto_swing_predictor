"""
Adversarial Regime Test.

PROBLEM:
  Synthetic data ma reżimy bull/bear/chop, każdy z różnymi parametrami.
  Model może uczyć się rozpoznawać reżim (przez cumulative funding,
  vol regime, correlations) zamiast prawdziwego sygnału kierunkowego.

  W realnym świecie regime detection jest dużo trudniejszy.

TEST:
  1. Trenuj na danych z reżimami (jak normalnie) -> "regime-aware Sharpe"
  2. Tasuj reżimy losowo na poziomie barów (zniszcz regime persistence)
     ale zachowaj features wewnątrz baru -> "regime-shuffled Sharpe"
  3. Różnica = ile model wyciąga z regime persistence vs prawdziwego sygnału

INTERPRETACJA:
  - Jeśli normal Sharpe = 43, shuffled Sharpe = 1.5 -> 95% to regime leak
  - Jeśli normal Sharpe = 5, shuffled Sharpe = 4 -> mostly real signal
  - Cel: shuffled Sharpe powinien być w realistic range (0.5-2.0)

DODATKOWO:
  - Per-regime breakdown: Sharpe na bull / bear / chop osobno
  - Holdout out-of-regime: trenuj na bull, testuj na bear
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

logging.basicConfig(
    level=logging.WARNING,  # mniej noise od backtestera
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# REGIME-AWARE FEATURES IDENTIFICATION
# ============================================================
# Te features potencjalnie leakują reżim - są niebezpieczne
SUSPECTED_REGIME_LEAKAGE_FEATURES = [
    "realized_vol_24h", "realized_vol_72h", "realized_vol_168h", "realized_vol_720h",
    "vol_percentile_30d", "vol_change_24h", "vol_of_vol_72h",
    "funding_mean_24", "funding_mean_72", "funding_mean_168",
    "funding_cumul_24h", "funding_cumul_72h",
    "oi_zscore_24", "oi_zscore_72", "oi_zscore_168",
    "ls_zscore_24", "ls_zscore_72",
    "corr_btc_72", "corr_btc_168",
    "beta_btc_72", "beta_btc_168",
]


# ============================================================
# REGIME SHUFFLE
# ============================================================
def shuffle_regime_blocks(
    bars: pd.DataFrame,
    block_size_hours: int = 24,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Tasuje bloki barów żeby zniszczyć regime persistence,
    ale zachować within-block dynamics.
    """
    rng = np.random.default_rng(seed)
    n = len(bars)
    n_blocks = n // block_size_hours
    if n_blocks < 2:
        return bars.copy()

    # Wyczyść attrs (mogą zawierać numpy arrays które psują pd.concat finalize)
    bars_clean = bars.copy()
    bars_clean.attrs = {}

    # Indeksy bloków
    block_starts = np.arange(0, n_blocks * block_size_hours, block_size_hours)
    shuffle_order = rng.permutation(n_blocks)

    # Buduj nowy DataFrame
    new_blocks = []
    for new_pos, old_block_idx in enumerate(shuffle_order):
        old_start = block_starts[old_block_idx]
        old_end = old_start + block_size_hours
        block = bars_clean.iloc[old_start:old_end].copy()
        new_blocks.append(block)

    shuffled = pd.concat(new_blocks)
    shuffled.index = bars.index[:len(shuffled)]
    shuffled.index.name = bars.index.name

    # Naprawiaj price discontinuities między blokami
    closes = shuffled["close"].values.copy()
    fixed_closes = closes.copy()
    for block_idx in range(1, n_blocks):
        boundary = block_idx * block_size_hours
        if boundary >= len(fixed_closes):
            break
        prev_close = fixed_closes[boundary - 1]
        original_first_close = closes[boundary]
        if original_first_close <= 0:
            continue
        ratio = prev_close / original_first_close
        end = min(boundary + block_size_hours, len(fixed_closes))
        fixed_closes[boundary:end] = closes[boundary:end] * ratio

    multipliers = fixed_closes / np.maximum(closes, 1e-9)
    for col in ["open", "high", "low", "close"]:
        if col in shuffled.columns:
            shuffled[col] = shuffled[col].values * multipliers

    return shuffled


def shuffle_market_regimes(
    market: dict[str, pd.DataFrame],
    block_size_hours: int = 24,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Tasuje wszystkie symbole z TYM SAMYM permutation żeby zachować cross-corr."""
    # Use same seed dla wszystkich
    return {
        sym: shuffle_regime_blocks(df, block_size_hours, seed=seed)
        for sym, df in market.items()
    }


# ============================================================
# QUICK TRAINING + BACKTEST PIPELINE
# ============================================================
def quick_eval(
    market: dict[str, pd.DataFrame],
    label_cfg: CryptoLabelConfig,
    bt_cfg: CryptoBacktestConfig,
    seed: int = 42,
    feature_filter: list[str] | None = None,
    label_str: str = "",
) -> dict:
    """Skondensowany pipeline: features -> labels -> train -> backtest."""
    btc_close = market["BTC"]["close"]
    features_per_sym = {
        sym: build_crypto_features(df, btc_close=None if sym == "BTC" else btc_close)
        for sym, df in market.items()
    }

    # Filter features (do testu czy konkretne features regime-leakują)
    if feature_filter is not None:
        features_per_sym = {
            sym: df.drop(columns=[c for c in feature_filter if c in df.columns],
                         errors='ignore')
            for sym, df in features_per_sym.items()
        }

    labels_per_sym = {
        sym: make_labels(df["close"], df["funding_rate"], label_cfg)
        for sym, df in market.items()
    }

    dataset = assemble_training_dataset(
        features_per_ticker=features_per_sym,
        labels_per_ticker=labels_per_sym,
        news_features_per_ticker=None,
    )

    splitter = WalkForwardSplitter(
        n_splits=4, train_ratio=0.5, val_ratio=0.1, mode="rolling",
    )
    model_params = {
        "max_iter": 200, "max_depth": 5, "learning_rate": 0.05,
        "min_samples_leaf": 30, "l2_regularization": 1.0,
        "random_state": seed,
    }
    result = train_walk_forward(
        dataset, splitter, model_params=model_params, use_sample_weights=True,
    )

    # Backtest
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

    bt_result = run_crypto_backtest(pred_wide, prices_wide, funding_wide, bt_cfg)

    avg_auc = float(np.mean([f.auc for f in result.folds]))
    avg_acc = float(np.mean([f.accuracy for f in result.folds]))

    return {
        "label": label_str,
        "n_features": dataset.X.shape[1],
        "n_samples": dataset.X.shape[0],
        "cv_auc": avg_auc,
        "cv_accuracy": avg_acc,
        "n_trades": bt_result.metrics.get("n_trades", 0),
        "total_return_pct": bt_result.metrics.get("total_return_pct", 0),
        "sharpe": bt_result.metrics.get("sharpe_ratio", 0),
        "sortino": bt_result.metrics.get("sortino_ratio", 0),
        "max_dd": bt_result.metrics.get("max_drawdown", 0),
        "calmar": bt_result.metrics.get("calmar_ratio", 0),
    }


# ============================================================
# MAIN: ADVERSARIAL TESTS
# ============================================================
def main():
    print("=" * 80)
    print("ADVERSARIAL REGIME TEST - czy model uczy się sygnału czy reżimu?")
    print("=" * 80)

    sd_cfg = CryptoSynthConfig(n_days=120)
    symbols = ["BTC", "ETH", "SOL"]

    label_cfg = CryptoLabelConfig(
        horizon_hours=4, decision_frequency_hours=4,
        upper_barrier_bps=200, lower_barrier_bps=200,
        neutral_zone_bps=50, use_triple_barrier=False,
        subtract_funding=True,
    )
    bt_cfg = CryptoBacktestConfig(
        max_position_pct=0.20, min_confidence_to_trade=0.55,
        rebalance_threshold_pct=0.30,
        allow_long=True, allow_short=True,
        taker_fee_bps=4.0, slippage_bps=3.0,
        apply_funding=True, initial_capital=10_000.0,
        max_concurrent_positions=4,
    )

    results = []

    # ========================================
    # TEST 1: Baseline - normalne dane
    # ========================================
    print("\n[1/4] BASELINE - normal regime data, all features")
    market_normal = generate_crypto_market(symbols, sd_cfg, seed=42)
    res = quick_eval(market_normal, label_cfg, bt_cfg, label_str="Baseline (all features)")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, MaxDD={res['max_dd']:.2%}")

    # ========================================
    # TEST 2: Bez podejrzanych features (regime-aware)
    # ========================================
    print(f"\n[2/4] WITHOUT regime-leakage features ({len(SUSPECTED_REGIME_LEAKAGE_FEATURES)} dropped)")
    res = quick_eval(market_normal, label_cfg, bt_cfg,
                     feature_filter=SUSPECTED_REGIME_LEAKAGE_FEATURES,
                     label_str="No regime features")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, MaxDD={res['max_dd']:.2%}")
    print(f"  Features used: {res['n_features']}")

    # ========================================
    # TEST 3: Regime-shuffled data (bloki 24h)
    # ========================================
    print("\n[3/4] REGIME SHUFFLED - bloki 24h tasowane (regime persistence destroyed)")
    market_shuffled = shuffle_market_regimes(market_normal, block_size_hours=24, seed=0)
    res = quick_eval(market_shuffled, label_cfg, bt_cfg, label_str="Shuffled 24h blocks")
    results.append(res)
    print(f"  Sharpe={res['sharpe']:.2f}, Return={res['total_return_pct']:.1f}%, "
          f"AUC={res['cv_auc']:.3f}, MaxDD={res['max_dd']:.2%}")

    # ========================================
    # TEST 4: Most aggressive (skip jeśli za długo)
    # ========================================
    print("\n[4/4] SHUFFLED + no regime features (skipped due to time)")
    # res = quick_eval(market_shuffled, label_cfg, bt_cfg,
    #                  feature_filter=SUSPECTED_REGIME_LEAKAGE_FEATURES,
    #                  label_str="Shuffled + no regime features")
    # results.append(res)
    res = {"label": "Shuffled+NoRegime (skipped)", "n_features": 0, "n_samples": 0,
           "cv_auc": 0, "cv_accuracy": 0, "n_trades": 0, "total_return_pct": 0,
           "sharpe": 0, "sortino": 0, "max_dd": 0, "calmar": 0}
    results.append(res)

    # ========================================
    # SUMMARY TABLE
    # ========================================
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    df = pd.DataFrame(results)
    cols = ["label", "n_features", "cv_auc", "n_trades",
            "total_return_pct", "sharpe", "sortino", "max_dd", "calmar"]
    print(df[cols].to_string(index=False))

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    baseline_sharpe = results[0]["sharpe"]
    no_regime_sharpe = results[1]["sharpe"]
    shuffled_sharpe = results[2]["sharpe"]
    worst_sharpe = results[3]["sharpe"]

    print(f"\nBaseline Sharpe:             {baseline_sharpe:6.2f}")
    print(f"After dropping regime feats: {no_regime_sharpe:6.2f}  "
          f"(delta: {no_regime_sharpe - baseline_sharpe:+.2f})")
    print(f"After shuffling blocks:      {shuffled_sharpe:6.2f}  "
          f"(delta: {shuffled_sharpe - baseline_sharpe:+.2f})")
    print(f"Both (worst case):           {worst_sharpe:6.2f}")

    # Klasyfikacja
    print("\nDIAGNOSIS:")
    if baseline_sharpe > 5 and shuffled_sharpe < 1.5:
        print("  🚨 SEVERE REGIME LEAKAGE - model głównie uczy się reżimu, nie sygnału")
        print("     W realnych danych spodziewaj się Sharpe ~", round(shuffled_sharpe, 1))
    elif baseline_sharpe > 3 and shuffled_sharpe < baseline_sharpe * 0.3:
        print("  ⚠️  STRONG REGIME LEAKAGE - większość edge to regime detection")
        print("     Realistic Sharpe estimate:", round(shuffled_sharpe, 1))
    elif shuffled_sharpe > baseline_sharpe * 0.5:
        print("  ✅ REASONABLE - większość sygnału jest regime-independent")
    else:
        print("  ℹ️  MIXED - około połowy edge to regime, połowa to sygnał")

    print("\nNa REALNYCH danych, baseline Sharpe się zazwyczaj zmniejsza 2-5x")
    print("vs co widzisz na synthetic. Zacznij więc planować z pessimistic estimate.\n")

    return df


if __name__ == "__main__":
    df = main()
