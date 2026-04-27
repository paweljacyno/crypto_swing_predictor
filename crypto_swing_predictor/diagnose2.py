# Stwórz nowy plik diagnose2.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from data.real_data_loader import load_all_symbols
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels
from models.trainer import assemble_training_dataset

symbols = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
market = load_all_symbols(symbols)

# Build features
print("Building features...")
btc_close = market["BTC"]["close"]
features_per_sym = {
    sym: build_crypto_features(df, btc_close=None if sym == "BTC" else btc_close)
    for sym, df in market.items()
}
for sym, f in features_per_sym.items():
    print(f"{sym}: features shape={f.shape}, NaN rows={f.isna().any(axis=1).sum()}")

# Build labels
print("\nBuilding labels...")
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
for sym, l in labels_per_sym.items():
    print(f"{sym}: labels={len(l)}, label cols={list(l.columns)}")
    if len(l) > 0:
        print(f"   t1 dtype: {l['t1'].dtype}, sample: {l['t1'].iloc[0]}")
        print(f"   index dtype: {l.index.dtype}, sample: {l.index[0]}")

# Try assembly
print("\nAssembling dataset...")
dataset = assemble_training_dataset(
    features_per_ticker=features_per_sym,
    labels_per_ticker=labels_per_sym,
    news_features_per_ticker=None,
)
print(f"Dataset X shape: {dataset.X.shape}")
print(f"Dataset y shape: {dataset.y.shape}")
print(f"Dataset t1 shape: {dataset.t1.shape}")
print(f"Dataset t1 sample:\n{dataset.t1.head()}")
print(f"\nFirst 5 t1 values:\n{dataset.t1.head().values}")