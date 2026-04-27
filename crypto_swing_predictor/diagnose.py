"""
Diagnostyka real data - sprawdza co psuje labeling.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from data.real_data_loader import load_all_symbols
from features.crypto_features import build_crypto_features
from features.labeling import CryptoLabelConfig, make_labels

symbols = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
market = load_all_symbols(symbols)

print("=" * 70)
print("DIAGNOSTYKA REAL DATA")
print("=" * 70)

for sym, df in market.items():
    print(f"\n--- {sym} ---")
    print(f"Bars: {len(df)}")
    print(f"NaN per column:")
    print(df.isna().sum())
    print(f"\nClose price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"Funding rate stats:")
    print(f"  mean: {df['funding_rate'].mean()*100:.5f}%")
    print(f"  std:  {df['funding_rate'].std()*100:.5f}%")
    print(f"  min:  {df['funding_rate'].min()*100:.5f}%")
    print(f"  max:  {df['funding_rate'].max()*100:.5f}%")
    print(f"  zeros: {(df['funding_rate']==0).sum()}/{len(df)}")
    print(f"\n4h returns distribution:")
    ret_4h = df['close'].pct_change(4).dropna()
    print(f"  mean: {ret_4h.mean()*100:.4f}%")
    print(f"  std:  {ret_4h.std()*100:.4f}%")
    print(f"  abs mean: {ret_4h.abs().mean()*100:.4f}%")
    print(f"  pct of moves > 50bps: {(ret_4h.abs() > 0.005).mean()*100:.1f}%")

# Test labelingu na BTC
print("\n" + "=" * 70)
print("TEST LABELINGU NA BTC")
print("=" * 70)

btc = market["BTC"]

# Test 1: bez subtract funding
cfg1 = CryptoLabelConfig(
    horizon_hours=4, decision_frequency_hours=4,
    upper_barrier_bps=200, lower_barrier_bps=200,
    neutral_zone_bps=50, use_triple_barrier=False,
    subtract_funding=False,
)
labels1 = make_labels(btc["close"], btc["funding_rate"], cfg1)
print(f"\nBez subtract_funding:    {len(labels1)} labels")

# Test 2: z subtract funding
cfg2 = CryptoLabelConfig(
    horizon_hours=4, decision_frequency_hours=4,
    upper_barrier_bps=200, lower_barrier_bps=200,
    neutral_zone_bps=50, use_triple_barrier=False,
    subtract_funding=True,
)
labels2 = make_labels(btc["close"], btc["funding_rate"], cfg2)
print(f"Z subtract_funding:      {len(labels2)} labels")

# Test 3: niski neutral zone
cfg3 = CryptoLabelConfig(
    horizon_hours=4, decision_frequency_hours=4,
    upper_barrier_bps=200, lower_barrier_bps=200,
    neutral_zone_bps=10,  # 0.1% zamiast 0.5%
    use_triple_barrier=False,
    subtract_funding=False,
)
labels3 = make_labels(btc["close"], btc["funding_rate"], cfg3)
print(f"neutral_zone=10bps:      {len(labels3)} labels")

# Test 4: zero neutral zone
cfg4 = CryptoLabelConfig(
    horizon_hours=4, decision_frequency_hours=4,
    upper_barrier_bps=200, lower_barrier_bps=200,
    neutral_zone_bps=0,
    use_triple_barrier=False,
    subtract_funding=False,
)
labels4 = make_labels(btc["close"], btc["funding_rate"], cfg4)
print(f"neutral_zone=0:          {len(labels4)} labels")

if len(labels4) > 0:
    print(f"\nClass balance (neutral_zone=0): {labels4['label'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"Avg ret: {labels4['ret'].mean()*100:.4f}%")