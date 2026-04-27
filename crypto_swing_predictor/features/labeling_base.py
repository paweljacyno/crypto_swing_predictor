"""
Triple Barrier Labeling Method.

Źródło: Marcos Lopez de Prado - "Advances in Financial Machine Learning",
rozdział 3 "Labeling".

DLACZEGO TO MA ZNACZENIE:
  Naiwne labelowanie typu "czy cena za N minut wyższa" ignoruje:
    - Volatility - sygnał +0.1% w niskiej zmienności != +0.1% w wysokiej
    - Path dependency - cena może zaliczyć stop-loss zanim dotrze do TP
    - Risk asymmetry - chcemy uczyć model rozróżniać "tradeable moves"
                       od szumu

  Triple barrier definiuje TRZY bariery:
    1. Upper (take-profit) - zwykle k * sigma w górę
    2. Lower (stop-loss)   - zwykle k * sigma w dół
    3. Vertical (timeout)  - max hold time

  Label = pierwsza dotknięta bariera:
    +1 jeśli upper hit first
    -1 jeśli lower hit first
     0 jeśli timeout (i ostatni return < neutralna strefa)

DODATKOWO:
  - Sample weights na podstawie zwrotu i unikalności
  - Meta-labeling do drugiego stage (orientacja vs size)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================
# VOLATILITY ESTIMATION
# ============================================================
def daily_volatility(close: pd.Series, span: int = 20) -> pd.Series:
    """
    EWM volatility daily-rescaled. Używamy jej jako jednostki barier.

    Implementacja zgodna z AFML rozdz. 3.1.
    """
    # 1-dniowe zwroty - dla intraday potrzebujemy mapowania bar -> previous day same time
    # Uproszczenie: bierzemy returns na barach i skalujemy
    returns = close.pct_change()
    # EWM std z half-life
    vol = returns.ewm(span=span, min_periods=max(5, span // 4)).std()
    return vol


def intraday_volatility(close: pd.Series, lookback_bars: int = 60) -> pd.Series:
    """
    Volatility liczona na ostatnich N barach intraday.
    Bardziej responsywna niż daily dla 5-min predykcji.
    """
    returns = close.pct_change()
    return returns.rolling(window=lookback_bars, min_periods=20).std()


# ============================================================
# TRIPLE BARRIER
# ============================================================
@dataclass
class BarrierConfig:
    upper_mult: float = 1.0       # take-profit jako k * sigma
    lower_mult: float = 1.0       # stop-loss jako k * sigma
    vertical_bars: int = 12       # timeout horizon (bary)
    neutral_zone_mult: float = 0.3  # poniżej tego dropujemy próbkę


def apply_triple_barrier(
    close: pd.Series,
    volatility: pd.Series,
    barrier_config: BarrierConfig,
    side: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Aplikuje triple barrier method.

    Args:
        close: szereg cen close (DatetimeIndex)
        volatility: rolling volatility (jednostka barier)
        barrier_config: parametry barier
        side: opcjonalny szereg {-1, 1} z preferowaną stroną
              (do meta-labeling - klasyfikujemy czy WEJŚĆ na sygnał).
              Jeśli None - symetryczne bariery (bet on direction).

    Returns:
        DataFrame z kolumnami:
            t1: timestamp dotknięcia bariery (lub vertical)
            ret: realized return od t0 do t1
            label: -1, 0, +1
            barrier_type: 'upper' | 'lower' | 'vertical'
            sample_weight: do propagacji do trenera
    """
    if not close.index.is_monotonic_increasing:
        raise ValueError("close index must be monotonic increasing")

    # Align volatility z close
    volatility = volatility.reindex(close.index).ffill()

    # Output
    n = len(close)
    out = pd.DataFrame(
        index=close.index,
        columns=["t1", "ret", "label", "barrier_type"],
        dtype=object,
    )

    close_values = close.values
    timestamps = close.index
    vol_values = volatility.values
    H = barrier_config.vertical_bars

    has_side = side is not None
    if has_side:
        side = side.reindex(close.index).fillna(0).values

    for i in range(n - 1):
        # Vertical barrier - timeout
        t_vertical_idx = min(i + H, n - 1)
        t0 = timestamps[i]
        p0 = close_values[i]
        sigma = vol_values[i]

        if np.isnan(sigma) or sigma <= 0:
            continue  # za mało historii

        # Window cen do timeout
        window = close_values[i + 1 : t_vertical_idx + 1]
        if len(window) == 0:
            continue
        window_returns = (window - p0) / p0

        # Bariery
        if has_side and side[i] != 0:
            # Meta-labeling: znamy stronę, klasyfikujemy czy zysk/strata
            s = side[i]
            upper = s * barrier_config.upper_mult * sigma
            lower = -s * barrier_config.lower_mult * sigma
            # Znormalizuj returns do strony (oczekujemy że ret*s rośnie)
            signed_returns = window_returns * s
            upper_hit = np.where(signed_returns >= barrier_config.upper_mult * sigma)[0]
            lower_hit = np.where(signed_returns <= -barrier_config.lower_mult * sigma)[0]
        else:
            upper_hit = np.where(window_returns >= barrier_config.upper_mult * sigma)[0]
            lower_hit = np.where(window_returns <= -barrier_config.lower_mult * sigma)[0]

        # Pierwszy hit
        first_upper = upper_hit[0] if len(upper_hit) else np.inf
        first_lower = lower_hit[0] if len(lower_hit) else np.inf

        if first_upper < first_lower:
            t1_offset = int(first_upper) + 1
            label = 1
            btype = "upper"
        elif first_lower < first_upper:
            t1_offset = int(first_lower) + 1
            label = -1
            btype = "lower"
        else:
            # Vertical timeout - oznaczamy znakiem ostatniego zwrotu jeśli > neutral zone
            t1_offset = len(window)
            final_ret = window_returns[-1]
            if abs(final_ret) < barrier_config.neutral_zone_mult * sigma:
                label = 0  # neutralne - zostanie zdropowane
            else:
                label = 1 if final_ret > 0 else -1
            btype = "vertical"

        t1_idx = i + t1_offset
        if t1_idx >= n:
            t1_idx = n - 1
        ret = (close_values[t1_idx] - p0) / p0

        out.iloc[i] = [timestamps[t1_idx], ret, label, btype]

    out = out.dropna(subset=["label"])
    out["label"] = out["label"].astype(int)
    out["ret"] = out["ret"].astype(float)
    # Zachowaj TZ zgodne z close.index
    t1_values = pd.to_datetime(out["t1"].values)
    if close.index.tz is not None:
        if t1_values.tz is None:
            t1_values = t1_values.tz_localize(close.index.tz)
        else:
            t1_values = t1_values.tz_convert(close.index.tz)
    out["t1"] = t1_values

    return out


# ============================================================
# SAMPLE WEIGHTS - kluczowe dla overlapping labels!
# ============================================================
def get_concurrent_events(
    close_index: pd.DatetimeIndex,
    t1: pd.Series,
) -> pd.Series:
    """
    Liczy ile labeli "trzyma" daną świeczkę - overlapping events.
    Im więcej overlap, tym mniejsza unikalność próbek.
    """
    # Konwersja t1 do DatetimeIndex zachowując TZ
    t1_idx = pd.DatetimeIndex(t1.values)
    if close_index.tz is not None and t1_idx.tz is None:
        t1_idx = t1_idx.tz_localize(close_index.tz)

    # searchsorted działa pod warunkiem zgodnych TZ
    iloc_starts = close_index.searchsorted(pd.DatetimeIndex(t1.index))
    iloc_ends = close_index.searchsorted(t1_idx)

    count = pd.Series(0, index=close_index, dtype=int)
    n = len(count)
    for s, e in zip(iloc_starts, iloc_ends):
        if e >= n:
            e = n - 1
        if s >= n:
            continue
        count.iloc[s : e + 1] += 1
    return count


def get_sample_uniqueness(
    t1: pd.Series,
    concurrent: pd.Series,
) -> pd.Series:
    """
    Średnia unikalność próbki - 1/concurrent na barach które jej dotyczą.
    AFML rozdz. 4.
    """
    weights = pd.Series(0.0, index=t1.index)
    for t0, t1_val in t1.items():
        slc = concurrent.loc[t0:t1_val]
        if len(slc) == 0 or (slc == 0).all():
            continue
        weights.loc[t0] = (1.0 / slc.replace(0, np.nan)).mean()
    return weights


def get_return_attribution_weights(
    close: pd.Series,
    t1: pd.Series,
    concurrent: pd.Series,
) -> pd.Series:
    """
    Wagi proporcjonalne do log-return / concurrent count.
    Próbki z większym ruchem ważą więcej (są bardziej "informatywne").
    """
    log_ret = np.log(close / close.shift(1))
    weights = pd.Series(0.0, index=t1.index)
    for t0, t1_val in t1.items():
        slc_ret = log_ret.loc[t0:t1_val]
        slc_conc = concurrent.loc[t0:t1_val].replace(0, np.nan)
        if len(slc_ret) == 0:
            continue
        weights.loc[t0] = (slc_ret / slc_conc).sum()
    return weights.abs()


# ============================================================
# TOP-LEVEL HELPER
# ============================================================
def make_labels(
    close: pd.Series,
    barrier_config: BarrierConfig,
    volatility_lookback: int = 60,
    drop_neutral: bool = True,
    binary: bool = True,
) -> pd.DataFrame:
    """
    End-to-end labeling: vol estimate + barriers + weights.

    Returns DataFrame z kolumnami: t1, ret, label, barrier_type,
    uniqueness, attribution_weight, sample_weight
    """
    vol = intraday_volatility(close, lookback_bars=volatility_lookback)

    labels = apply_triple_barrier(close, vol, barrier_config)

    if drop_neutral:
        labels = labels[labels["label"] != 0]

    # Wagi
    concurrent = get_concurrent_events(close.index, labels["t1"])
    labels["uniqueness"] = get_sample_uniqueness(labels["t1"], concurrent)
    labels["attribution_weight"] = get_return_attribution_weights(
        close, labels["t1"], concurrent
    )
    labels["sample_weight"] = labels["uniqueness"] * labels["attribution_weight"]
    # Normalizacja
    if labels["sample_weight"].sum() > 0:
        labels["sample_weight"] *= len(labels) / labels["sample_weight"].sum()

    if binary:
        # Konwersja {-1, +1} -> {0, 1} dla klasyfikatorów binarnych
        labels["label"] = (labels["label"] > 0).astype(int)

    return labels


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == "__main__":
    # Generuj syntetyczne ceny żeby sprawdzić logikę
    np.random.seed(42)
    n = 500
    idx = pd.date_range("2024-01-01 09:30", periods=n, freq="5min", tz="UTC")
    rets = np.random.randn(n) * 0.002
    price = 100 * np.exp(np.cumsum(rets))
    close = pd.Series(price, index=idx, name="close")

    cfg = BarrierConfig(upper_mult=1.0, lower_mult=1.0, vertical_bars=12)
    labels = make_labels(close, cfg, binary=True)

    print(f"Total labels: {len(labels)}")
    print(f"Class balance:\n{labels['label'].value_counts()}")
    print(f"\nBarrier types:\n{labels['barrier_type'].value_counts()}")
    print(f"\nSample weight stats:\n{labels['sample_weight'].describe()}")
    print(f"\nFirst 5 labels:\n{labels.head()}")
