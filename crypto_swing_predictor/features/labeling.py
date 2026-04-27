"""
Labeling dla 4h rebalancing strategy.

W przeciwieństwie do equities triple barrier, tutaj:
  - Sample co 4h (decision points)
  - Target: P(price up po 4h) lub P(touch upper barrier first)
  - Barriers w bps, NIE w sigmach (krypto vol zbyt niestabilna)
  - Pomijamy neutralne (|ret| < 50bps po 4h) jako "no signal"

OPCJONALNIE:
  - Triple barrier z bps barriers (jak preferujesz path-dependent)
  - Kwantylowe labels (top 30% / bottom 30% jako 1/-1)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CryptoLabelConfig:
    horizon_hours: int = 4
    decision_frequency_hours: int = 4   # co 4h wybieramy decyzję

    # Bps barriers
    upper_barrier_bps: int = 200        # +2%
    lower_barrier_bps: int = 200        # -2%
    neutral_zone_bps: int = 50          # |ret|<0.5% -> drop

    # Funding cost subtraction
    subtract_funding: bool = True

    # Method
    use_triple_barrier: bool = False    # False = simple sign po N godz


def make_4h_labels_simple(
    close: pd.Series,
    funding_rate: pd.Series,
    config: CryptoLabelConfig,
) -> pd.DataFrame:
    """
    Simple labeling: predict P(price up po 4h), uwzględniając funding cost.

    Podpróbkujemy do co 4h decision points (rebalancing rate).

    Returns DataFrame z kolumnami:
      t1: timestamp end window
      ret: realized return po N godzinach (po odjęciu funding)
      raw_ret: surowy zwrot bez funding adjustment
      label: 0/1 (down/up)
      sample_weight: |ret|, żeby model uczył się bardziej z dużych ruchów
    """
    if not close.index.is_monotonic_increasing:
        close = close.sort_index()
        funding_rate = funding_rate.reindex(close.index)

    H = config.horizon_hours

    # Decision points - co 4h
    # Bierzemy sample co decision_frequency_hours
    freq = config.decision_frequency_hours
    sample_mask = np.arange(len(close)) % freq == 0
    sample_indices = np.where(sample_mask)[0]
    # Tylko te które mają wystarczającą historię i przyszłość
    sample_indices = sample_indices[(sample_indices > 0) & (sample_indices + H < len(close))]

    rows = []
    close_vals = close.values
    timestamps = close.index
    funding_vals = funding_rate.fillna(0).values

    for i in sample_indices:
        t0 = timestamps[i]
        t1_idx = i + H
        t1 = timestamps[t1_idx]
        p0 = close_vals[i]
        p1 = close_vals[t1_idx]

        raw_ret = (p1 - p0) / p0

        # Funding cost over the holding period
        # Funding paid co 8h, więc liczymy ile funding events w oknie
        funding_in_window = funding_vals[i:t1_idx]
        # Sum funding payments (positive = long pays)
        # Aproksymacja: funding rate per bar * fraction (bo funding settled per 8h)
        cumulative_funding = funding_in_window.sum() / 8.0  # rough estimate
        # Long position: subtract funding (jeśli > 0); Short: add (zarabiasz)
        # Dla labelingu kierunku - patrzymy na adjusted ret z perspektywy long
        adj_ret = raw_ret - cumulative_funding if config.subtract_funding else raw_ret

        # Drop sample jeśli neutral
        if abs(adj_ret) * 1e4 < config.neutral_zone_bps:
            continue

        label = 1 if adj_ret > 0 else 0
        rows.append({
            "t0": t0,
            "t1": t1,
            "ret": adj_ret,
            "raw_ret": raw_ret,
            "funding_cost": cumulative_funding,
            "label": label,
            "sample_weight": abs(adj_ret),  # informativeness weight
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.set_index("t0")
    # Normalizuj sample weights
    if df["sample_weight"].sum() > 0:
        df["sample_weight"] = df["sample_weight"] * len(df) / df["sample_weight"].sum()

    return df


def make_4h_labels_triple_barrier(
    close: pd.Series,
    funding_rate: pd.Series,
    config: CryptoLabelConfig,
) -> pd.DataFrame:
    """
    Triple barrier z bps barriers (path-dependent).

    Co 4h definiujemy:
      - Upper barrier: +X bps
      - Lower barrier: -X bps
      - Vertical: 4h
    Label = pierwsza dotknięta bariera.
    """
    if not close.index.is_monotonic_increasing:
        close = close.sort_index()
        funding_rate = funding_rate.reindex(close.index)

    H = config.horizon_hours
    freq = config.decision_frequency_hours
    sample_indices = np.where(np.arange(len(close)) % freq == 0)[0]
    sample_indices = sample_indices[(sample_indices > 0) & (sample_indices + H < len(close))]

    upper_bp = config.upper_barrier_bps / 1e4
    lower_bp = config.lower_barrier_bps / 1e4

    rows = []
    close_vals = close.values
    timestamps = close.index
    funding_vals = funding_rate.fillna(0).values

    for i in sample_indices:
        t0 = timestamps[i]
        p0 = close_vals[i]
        window = close_vals[i + 1 : i + H + 1]
        if len(window) == 0:
            continue
        rets = (window - p0) / p0

        upper_hit = np.where(rets >= upper_bp)[0]
        lower_hit = np.where(rets <= -lower_bp)[0]

        if len(upper_hit) and (not len(lower_hit) or upper_hit[0] < lower_hit[0]):
            t1_offset = int(upper_hit[0]) + 1
            label = 1
            barrier = "upper"
        elif len(lower_hit):
            t1_offset = int(lower_hit[0]) + 1
            label = 0
            barrier = "lower"
        else:
            # Vertical timeout - oznacz znakiem ostatniego ret
            t1_offset = len(window)
            final_ret = rets[-1]
            if abs(final_ret) * 1e4 < config.neutral_zone_bps:
                continue  # neutralne -> drop
            label = 1 if final_ret > 0 else 0
            barrier = "vertical"

        t1_idx = i + t1_offset
        t1 = timestamps[t1_idx]
        ret = (close_vals[t1_idx] - p0) / p0

        funding_cost = funding_vals[i:t1_idx].sum() / 8.0
        adj_ret = ret - funding_cost if config.subtract_funding else ret

        rows.append({
            "t0": t0,
            "t1": t1,
            "ret": adj_ret,
            "raw_ret": ret,
            "funding_cost": funding_cost,
            "label": label,
            "barrier_type": barrier,
            "sample_weight": abs(adj_ret),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.set_index("t0")
    if df["sample_weight"].sum() > 0:
        df["sample_weight"] = df["sample_weight"] * len(df) / df["sample_weight"].sum()
    return df


def make_labels(
    close: pd.Series,
    funding_rate: pd.Series,
    config: CryptoLabelConfig | None = None,
) -> pd.DataFrame:
    """Top-level helper - wybiera strategię na podstawie configu."""
    if config is None:
        config = CryptoLabelConfig()
    if config.use_triple_barrier:
        return make_4h_labels_triple_barrier(close, funding_rate, config)
    return make_4h_labels_simple(close, funding_rate, config)


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data.synthetic_data import CryptoSynthConfig, generate_crypto_market

    cfg = CryptoSynthConfig(n_days=180)
    market = generate_crypto_market(["BTC", "ETH"], cfg, seed=42)
    eth = market["ETH"]

    label_cfg_simple = CryptoLabelConfig(
        horizon_hours=4,
        decision_frequency_hours=4,
        upper_barrier_bps=200,
        lower_barrier_bps=200,
        neutral_zone_bps=50,
        use_triple_barrier=False,
    )

    labels_simple = make_labels(eth["close"], eth["funding_rate"], label_cfg_simple)
    print(f"=== SIMPLE LABELS ===")
    print(f"Total samples: {len(labels_simple)}")
    print(f"Class balance: {labels_simple['label'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"Avg adj_ret: {labels_simple['ret'].mean()*100:.3f}%")
    print(f"Avg |ret|: {labels_simple['ret'].abs().mean()*100:.3f}%")

    label_cfg_tb = CryptoLabelConfig(
        horizon_hours=4,
        decision_frequency_hours=4,
        use_triple_barrier=True,
    )
    labels_tb = make_labels(eth["close"], eth["funding_rate"], label_cfg_tb)
    print(f"\n=== TRIPLE BARRIER LABELS ===")
    print(f"Total samples: {len(labels_tb)}")
    print(f"Class balance: {labels_tb['label'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"Barrier distribution: {labels_tb['barrier_type'].value_counts(normalize=True).round(3).to_dict()}")
