"""
Permutation Feature Importance.

Dla każdej feature:
  1. Permutuj wartości (shuffle w obrębie kolumny)
  2. Mierz spadek AUC vs baseline
  3. Większy spadek = ważniejsza feature

Uwaga: dla skorelowanych features importance bywa rozmyta między nimi.
Lepsza alternatywa: SHAP values, ale wymagają trochę więcej setupu.

Tu robimy szybką analizę:
  - Top 20 features
  - Kategorie (technical / funding / OI / ls / time / cross-section)
  - Czy news features (jak je dodamy) faktycznie pomagają

Output:
  - Ranked list features
  - Histogram per kategoria
  - Recommendation: które features wywalić bo nic nie wnoszą
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data.synthetic_data import CryptoSynthConfig, generate_crypto_market
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels
from models.trainer import assemble_training_dataset

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# CATEGORIZATION
# ============================================================
def categorize_feature(name: str) -> str:
    """Mapuje nazwy features na kategorie do agregacji importance."""
    name_lower = name.lower()
    if any(s in name_lower for s in ["funding"]):
        return "funding"
    if "oi_" in name_lower or "open_interest" in name_lower:
        return "open_interest"
    if "ls_" in name_lower or "long_short" in name_lower:
        return "ls_ratio"
    if any(s in name_lower for s in ["btc", "rs_vs", "alpha_btc", "beta_btc", "corr_btc"]):
        return "cross_sectional"
    if any(s in name_lower for s in ["rsi", "macd", "bb_"]):
        return "technical"
    if "vol" in name_lower:
        return "volatility"
    if "ret_" in name_lower or "momentum" in name_lower:
        return "returns"
    if "volume" in name_lower or "signed_vol" in name_lower:
        return "volume"
    if any(s in name_lower for s in ["hour", "session", "weekend", "funding_window"]):
        return "time"
    if "ticker_" in name_lower:
        return "ticker_dummy"
    return "other"


# ============================================================
# PERMUTATION IMPORTANCE (faster than sklearn's by being targeted)
# ============================================================
def fast_permutation_importance(
    model,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Szybka permutation importance bez n_jobs (sandbox single-thread).
    """
    rng = np.random.default_rng(seed)
    feature_names = X_val.columns.tolist()
    X_arr = X_val.values

    # Baseline
    baseline_proba = model.predict_proba(X_arr)[:, 1]
    try:
        baseline_auc = roc_auc_score(y_val, baseline_proba)
    except ValueError:
        baseline_auc = 0.5

    importances = {}
    for i, fname in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, i] = rng.permutation(X_perm[:, i])
            proba_perm = model.predict_proba(X_perm)[:, 1]
            try:
                auc_perm = roc_auc_score(y_val, proba_perm)
            except ValueError:
                auc_perm = 0.5
            deltas.append(baseline_auc - auc_perm)
        importances[fname] = {
            "importance_mean": float(np.mean(deltas)),
            "importance_std": float(np.std(deltas)),
            "category": categorize_feature(fname),
        }

    df = pd.DataFrame(importances).T
    df["importance_mean"] = df["importance_mean"].astype(float)
    df["importance_std"] = df["importance_std"].astype(float)
    df = df.sort_values("importance_mean", ascending=False)
    df["baseline_auc"] = baseline_auc
    return df


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 80)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 80)

    sd_cfg = CryptoSynthConfig(n_days=120)
    symbols = ["BTC", "ETH", "SOL"]
    market = generate_crypto_market(symbols, sd_cfg, seed=42)

    btc_close = market["BTC"]["close"]
    features_per_sym = {
        sym: build_crypto_features(df, btc_close=None if sym == "BTC" else btc_close)
        for sym, df in market.items()
    }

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

    dataset = assemble_training_dataset(
        features_per_ticker=features_per_sym,
        labels_per_ticker=labels_per_sym,
        news_features_per_ticker=None,
    )

    n = len(dataset.X)
    train_size = int(n * 0.7)
    print(f"\nTrain: {train_size}, Val: {n - train_size}")

    X_train = dataset.X.iloc[:train_size]
    y_train = dataset.y.iloc[:train_size]
    w_train = dataset.weights.iloc[:train_size]
    X_val = dataset.X.iloc[train_size:]
    y_val = dataset.y.iloc[train_size:]

    # Train model
    model = HistGradientBoostingClassifier(
        max_iter=200, max_depth=5, learning_rate=0.05,
        min_samples_leaf=30, l2_regularization=1.0,
        random_state=42,
    )
    w_norm = (w_train * len(w_train) / w_train.sum()).values
    model.fit(X_train.values, y_train.values, sample_weight=w_norm)

    # Compute importance
    print("\nComputing permutation importance (3 repeats per feature)...")
    imp = fast_permutation_importance(model, X_val, y_val, n_repeats=3, seed=42)

    # Top 20
    print("\n" + "=" * 80)
    print("TOP 20 FEATURES (by AUC drop after permutation)")
    print("=" * 80)
    top = imp.head(20)
    print(f"{'Feature':<35} {'Imp':>8} {'Std':>8} {'Category':<20}")
    print("-" * 75)
    for fname, row in top.iterrows():
        print(f"{fname:<35} {row['importance_mean']:+8.4f} {row['importance_std']:8.4f} {row['category']:<20}")

    # Bottom 10 (najmniej ważne, kandydaci do usunięcia)
    print("\n" + "=" * 80)
    print("BOTTOM 10 FEATURES (do potencjalnego usunięcia)")
    print("=" * 80)
    bottom = imp.tail(10)
    print(f"{'Feature':<35} {'Imp':>8} {'Std':>8}")
    for fname, row in bottom.iterrows():
        print(f"{fname:<35} {row['importance_mean']:+8.4f} {row['importance_std']:8.4f}")

    # Aggregate per category
    print("\n" + "=" * 80)
    print("IMPORTANCE PER CATEGORY (sum of all features in category)")
    print("=" * 80)
    cat_summary = imp.groupby("category").agg(
        total_importance=("importance_mean", "sum"),
        avg_importance=("importance_mean", "mean"),
        max_importance=("importance_mean", "max"),
        n_features=("importance_mean", "count"),
    ).sort_values("total_importance", ascending=False)
    print(cat_summary.round(4).to_string())

    # Statistics
    n_useful = (imp["importance_mean"] > 0.001).sum()
    n_useless = (imp["importance_mean"] <= 0.0).sum()
    n_total = len(imp)

    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total features:          {n_total}")
    print(f"Useful (imp > 0.001):    {n_useful} ({n_useful/n_total:.0%})")
    print(f"Useless (imp ≤ 0):       {n_useless} ({n_useless/n_total:.0%})")
    print(f"Baseline AUC:            {imp['baseline_auc'].iloc[0]:.4f}")
    print(f"Top feature drop:        {imp['importance_mean'].max():.4f}")

    # Save full results
    out_path = Path(__file__).parent.parent / "data_storage" / "feature_importance.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imp.to_csv(out_path)
    print(f"\nFull results saved: {out_path}")

    return imp


if __name__ == "__main__":
    imp = main()
