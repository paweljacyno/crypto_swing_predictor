"""
Walk-Forward Validation z Purged K-Fold + Embargo.

Źródło: Lopez de Prado, AFML rozdz. 7 "Cross-Validation in Finance".

DLACZEGO ZWYKŁY CV NIE DZIAŁA W FINANSACH:
  1. Szeregi czasowe są autoskorelowane - i.i.d. assumption KFold jest fałszywe
  2. Labele z triple-barrier mają OVERLAPPING horyzonty - label w czasie t może
     używać informacji z [t, t+H], który leakuje do val foldu
  3. Random shuffle zniszczyłby chronologię, oczywiste

ROZWIĄZANIE:
  - Walk-forward: trenuj na okresie 1, waliduj na okresie 2, slide window
  - Purging: usuń z train wszystkie sample których label_endtime (t1) wpada w val
  - Embargo: dodatkowy bufor po val żeby uniknąć leak przez serial corr

DODATKOWO:
  - Combinatorial Purged Cross-Validation (CPCV) - bardziej zaawansowane
  - Tu zaczynamy od standard PKF + walk-forward, dodamy CPCV w v2
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================
# PURGED K-FOLD
# ============================================================
@dataclass
class FoldIndices:
    train_idx: np.ndarray
    val_idx: np.ndarray
    fold_id: int
    train_range: tuple[pd.Timestamp, pd.Timestamp]
    val_range: tuple[pd.Timestamp, pd.Timestamp]
    n_train: int
    n_val: int
    n_purged: int = 0
    n_embargoed: int = 0


def purge_train_set(
    train_times: pd.Series,  # index=t0, values=t1
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
) -> np.ndarray:
    """
    Zwraca boolean mask: True = ZACHOWAJ w train, False = USUŃ (purge).

    Sample MUSI być purged jeśli zachodzi JAKAKOLWIEK z poniższych:
      A) t0 i t1 oba w val window (sample całkowicie w val)
      B) t0 < val_start i t1 >= val_start (zaczyna się przed, kończy w/po val)
      C) t0 <= val_end i t0 >= val_start (zaczyna w val window)

    Innymi słowy: jeśli interval [t0, t1] przecina się z [val_start, val_end],
    sample jest skażony i musi zniknąć z train.
    """
    # Konwertuj t1 values do tz-aware DatetimeIndex jeśli trzeba
    t1_idx = pd.DatetimeIndex(train_times.values)
    t0_idx = train_times.index
    if t0_idx.tz is not None and t1_idx.tz is None:
        t1_idx = t1_idx.tz_localize(t0_idx.tz)
    elif t0_idx.tz is None and t1_idx.tz is not None:
        t1_idx = t1_idx.tz_localize(None)

    # Interval [t0, t1] przecina [val_start, val_end] iff:
    #   t0 <= val_end AND t1 >= val_start
    overlaps = (t0_idx <= val_end) & (t1_idx >= val_start)
    keep_mask = ~overlaps
    return np.asarray(keep_mask)


def apply_embargo(
    train_times: pd.Series,
    val_end: pd.Timestamp,
    embargo_pct: float,
    full_range: pd.Timedelta,
) -> np.ndarray:
    """
    Embargo: usuwamy z train sample których t0 jest w embargo window
    PO val_end. Brokuje to leak przez serial autocorrelation.
    """
    embargo_window = full_range * embargo_pct
    embargo_end = val_end + embargo_window
    keep = ~((train_times.index > val_end) & (train_times.index < embargo_end))
    return keep.values if hasattr(keep, "values") else np.asarray(keep)


class PurgedKFold:
    """
    Purged K-Fold dla danych z label horyzontem.

    Splits są kontigualne w czasie (NIE shuffle).
    Per fold: usuwa overlap purge'owanych sampli + dodaje embargo.
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_pct: float = 0.01,
    ):
        if n_splits < 2:
            raise ValueError("n_splits >= 2")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        t1: pd.Series,  # index=t0 (sample event start), values=t1 (event end)
    ) -> Iterator[FoldIndices]:
        """
        Yieldsuje FoldIndices.

        Args:
            t1: pd.Series z index=DatetimeIndex (t0) i values=Timestamp (t1)
        """
        if not t1.index.is_monotonic_increasing:
            raise ValueError("t1 index musi być posortowany rosnąco")

        n = len(t1)
        fold_size = n // self.n_splits
        full_range = t1.index[-1] - t1.index[0]

        for fold_id in range(self.n_splits):
            val_start_idx = fold_id * fold_size
            val_end_idx = (fold_id + 1) * fold_size if fold_id < self.n_splits - 1 else n
            val_idx = np.arange(val_start_idx, val_end_idx)
            val_start = t1.index[val_idx[0]]
            val_end = t1.index[val_idx[-1]]

            # Train = wszystkie inne
            all_idx = np.arange(n)
            non_val = np.setdiff1d(all_idx, val_idx)

            # Purge: train samples których [t0, t1] overlaps z val
            train_t1 = t1.iloc[non_val]
            keep_purge = purge_train_set(train_t1, val_start, val_end)
            n_purged = (~keep_purge).sum()

            # Embargo
            keep_embargo = apply_embargo(train_t1, val_end, self.embargo_pct, full_range)
            n_embargoed = (~keep_embargo).sum() - n_purged
            n_embargoed = max(0, n_embargoed)

            keep = keep_purge & keep_embargo
            train_idx = non_val[keep]

            yield FoldIndices(
                train_idx=train_idx,
                val_idx=val_idx,
                fold_id=fold_id,
                train_range=(t1.index[train_idx[0]] if len(train_idx) else val_start,
                             t1.index[train_idx[-1]] if len(train_idx) else val_start),
                val_range=(val_start, val_end),
                n_train=len(train_idx),
                n_val=len(val_idx),
                n_purged=int(n_purged),
                n_embargoed=int(n_embargoed),
            )


# ============================================================
# WALK-FORWARD
# ============================================================
class WalkForwardSplitter:
    """
    Walk-forward (anchored or rolling).

    'anchored' = train rośnie, val przesuwa się
    'rolling' = train ma stały rozmiar, oba przesuwają się
    """

    def __init__(
        self,
        n_splits: int = 5,
        train_ratio: float = 0.6,
        val_ratio: float = 0.1,
        mode: str = "rolling",  # 'rolling' | 'anchored'
        embargo_pct: float = 0.01,
    ):
        self.n_splits = n_splits
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.mode = mode
        self.embargo_pct = embargo_pct

    def split(self, t1: pd.Series) -> Iterator[FoldIndices]:
        if not t1.index.is_monotonic_increasing:
            raise ValueError("t1 musi być sorted")
        n = len(t1)
        train_size = int(n * self.train_ratio)
        val_size = int(n * self.val_ratio)
        if train_size + val_size > n:
            raise ValueError("train+val > n")

        # Slide val window through remaining (1 - train_ratio) of data
        slidable_n = n - train_size
        step = max(val_size, slidable_n // self.n_splits)
        full_range = t1.index[-1] - t1.index[0]

        for fold_id in range(self.n_splits):
            val_start_idx = train_size + fold_id * step
            val_end_idx = val_start_idx + val_size
            if val_end_idx > n:
                break
            val_idx = np.arange(val_start_idx, val_end_idx)

            if self.mode == "anchored":
                train_idx = np.arange(0, val_start_idx)
            else:  # rolling
                train_start = max(0, val_start_idx - train_size)
                train_idx = np.arange(train_start, val_start_idx)

            val_start = t1.index[val_idx[0]]
            val_end = t1.index[val_idx[-1]]

            # Purge tail of train (overlap z val przez t1)
            train_t1_vals = pd.DatetimeIndex(t1.iloc[train_idx].values)
            if t1.index.tz is not None and train_t1_vals.tz is None:
                train_t1_vals = train_t1_vals.tz_localize(t1.index.tz)
            keep_purge = np.asarray(train_t1_vals < val_start)
            n_purged = int((~keep_purge).sum())

            # Embargo: tylko relevantne dla rolling forwards (tutaj train zawsze przed val)
            # Pomijamy bo train zawsze < val w walk-forward
            keep = keep_purge
            train_idx = train_idx[keep]

            if len(train_idx) == 0:
                continue

            yield FoldIndices(
                train_idx=train_idx,
                val_idx=val_idx,
                fold_id=fold_id,
                train_range=(t1.index[train_idx[0]], t1.index[train_idx[-1]]),
                val_range=(val_start, val_end),
                n_train=len(train_idx),
                n_val=len(val_idx),
                n_purged=int(n_purged),
            )


# ============================================================
# DIAGNOSTYKA - sprawdź czy nie ma leaków
# ============================================================
def diagnose_split(fold: FoldIndices, t1: pd.Series) -> dict:
    """Sprawdza fold pod kątem podstawowych warunków."""
    issues = []
    train_t0 = t1.index[fold.train_idx]
    train_t1_idx = pd.DatetimeIndex(t1.iloc[fold.train_idx].values)
    if t1.index.tz is not None and train_t1_idx.tz is None:
        train_t1_idx = train_t1_idx.tz_localize(t1.index.tz)

    val_start, val_end = fold.val_range

    # 1. Żaden train t1 nie powinien być w val window
    bad = (train_t1_idx >= val_start) & (train_t0 < val_end)
    bad_arr = np.asarray(bad)
    if bad_arr.any():
        issues.append(f"LEAK: {bad_arr.sum()} train samples mają t1 wewnątrz val window")

    # 2. Train i val nie powinny się przecinać
    overlap = np.intersect1d(fold.train_idx, fold.val_idx)
    if len(overlap):
        issues.append(f"OVERLAP: {len(overlap)} sampli w train i val jednocześnie")

    return {
        "fold_id": fold.fold_id,
        "n_train": fold.n_train,
        "n_val": fold.n_val,
        "n_purged": fold.n_purged,
        "issues": issues,
        "ok": len(issues) == 0,
    }


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == "__main__":
    # Generuj fake t1 series - 1000 sampli, każdy z horyzontem 12 barów po 5 min
    np.random.seed(0)
    n = 1000
    t0_idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    t1_offsets = pd.to_timedelta(np.random.randint(8, 16, n), unit="m") * 5
    t1 = pd.Series(t0_idx + t1_offsets, index=t0_idx)

    print("=== PURGED K-FOLD ===")
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.02)
    for fold in pkf.split(t1):
        diag = diagnose_split(fold, t1)
        print(f"Fold {fold.fold_id}: train={fold.n_train}, val={fold.n_val}, "
              f"purged={fold.n_purged}, embargoed={fold.n_embargoed}, "
              f"OK={diag['ok']}")
        if diag['issues']:
            print(f"  ISSUES: {diag['issues']}")

    print("\n=== WALK-FORWARD ROLLING ===")
    wfs = WalkForwardSplitter(n_splits=4, train_ratio=0.5, val_ratio=0.1, mode="rolling")
    for fold in wfs.split(t1):
        diag = diagnose_split(fold, t1)
        print(f"Fold {fold.fold_id}: train_range={fold.train_range[0].date()}->{fold.train_range[1].date()}, "
              f"val_range={fold.val_range[0].date()}->{fold.val_range[1].date()}, "
              f"n_train={fold.n_train}, n_val={fold.n_val}, "
              f"purged={fold.n_purged}, OK={diag['ok']}")
