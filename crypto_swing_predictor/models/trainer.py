"""
Trainer dla Modelu 1: Gradient Boosting na features.

Domyślnie HistGradientBoostingClassifier (sklearn) - dropowy zamiennik za xgboost
gdy nie ma go w środowisku. W produkcji podmienić na xgb.XGBClassifier.

WORKFLOW:
  1. Buduj X (features) i y (labels) per ticker, scal cross-ticker
  2. Walk-forward split z Purged K-Fold dla CV w obrębie train (HPO)
  3. Trening z sample_weight (uniqueness * attribution)
  4. Predykcja na każdym foldzie out-of-sample
  5. Zbiera predykcje i metryki

WAŻNE METRYKI:
  Accuracy to BARDZO mylące w finansach. Patrzymy na:
    - AUC-ROC (ranking quality)
    - Precision @ top-k (czy najwyżej-confidence predictions naprawdę zarabiają)
    - Sharpe z paper trading
    - Calibration (czy probability=0.7 oznacza naprawdę 70% hit rate)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve

logger = logging.getLogger(__name__)


# ============================================================
# TRAINING ARTIFACTS
# ============================================================
@dataclass
class FoldResult:
    fold_id: int
    train_range: tuple[pd.Timestamp, pd.Timestamp]
    val_range: tuple[pd.Timestamp, pd.Timestamp]
    n_train: int
    n_val: int
    auc: float
    accuracy: float
    brier: float
    log_loss: float
    val_predictions: pd.Series  # index = val_idx timestamps, values = P(up)
    val_labels: pd.Series
    val_returns: pd.Series       # rzeczywiste zwroty (do liczenia PnL)
    val_t1: pd.Series            # t1 (event end time) - do backtestera
    val_tickers: pd.Series       # ticker per sample - do backtestera
    feature_importance: pd.Series


@dataclass
class TrainingResult:
    folds: list[FoldResult] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    final_model: Optional[HistGradientBoostingClassifier] = None

    @property
    def all_predictions(self) -> pd.Series:
        return pd.concat([f.val_predictions for f in self.folds]).sort_index()

    @property
    def all_labels(self) -> pd.Series:
        return pd.concat([f.val_labels for f in self.folds]).sort_index()

    @property
    def all_returns(self) -> pd.Series:
        return pd.concat([f.val_returns for f in self.folds]).sort_index()

    def summary(self) -> pd.DataFrame:
        """Podsumowanie per fold + average."""
        rows = []
        for f in self.folds:
            rows.append({
                "fold": f.fold_id,
                "n_train": f.n_train,
                "n_val": f.n_val,
                "auc": f.auc,
                "accuracy": f.accuracy,
                "brier": f.brier,
                "log_loss": f.log_loss,
            })
        df = pd.DataFrame(rows)
        # Ostatni rząd "mean" - tylko dla numeric metrics
        mean_row = pd.DataFrame({
            "fold": [np.nan],
            "n_train": [np.nan],
            "n_val": [np.nan],
            "auc": [df["auc"].mean()],
            "accuracy": [df["accuracy"].mean()],
            "brier": [df["brier"].mean()],
            "log_loss": [df["log_loss"].mean()],
        }, index=["mean"])
        df = pd.concat([df, mean_row])
        return df


# ============================================================
# DATASET ASSEMBLY (multi-ticker)
# ============================================================
@dataclass
class TrainingDataset:
    """Skonsolidowany dataset z wielu tickerów."""
    X: pd.DataFrame  # features
    y: pd.Series     # binary labels {0, 1}
    weights: pd.Series  # sample weights
    t1: pd.Series    # event end times (do CV purging)
    returns: pd.Series  # realized returns (do PnL)
    tickers: pd.Series  # ticker per sample
    feature_names: list[str]


def assemble_training_dataset(
    features_per_ticker: dict[str, pd.DataFrame],
    labels_per_ticker: dict[str, pd.DataFrame],
    news_features_per_ticker: dict[str, pd.DataFrame] | None = None,
) -> TrainingDataset:
    """
    Łączy features + news_features + labels w jeden dataset cross-ticker.

    Każdy sample ma swój t0 (timestamp) i t1 (label endtime).
    """
    parts_X = []
    parts_y = []
    parts_w = []
    parts_t1 = []
    parts_ret = []
    parts_ticker = []

    for ticker, X_t in features_per_ticker.items():
        if ticker not in labels_per_ticker:
            continue
        y_t = labels_per_ticker[ticker]

        # Inner join na timestamp - tylko sample które mają labels
        X_aligned = X_t.reindex(y_t.index)
        # NIE dropujemy rzędów z NaN w features - HistGradientBoosting obsługuje NaN natywnie
        # Dropujemy tylko rzędy gdzie WSZYSTKIE features są NaN (warm-up period)
        keep = ~X_aligned.isna().all(axis=1)
        X_aligned = X_aligned.loc[keep]
        y_aligned = y_t.loc[keep]

        # Dołącz news features
        if news_features_per_ticker and ticker in news_features_per_ticker:
            news_X = news_features_per_ticker[ticker].reindex(X_aligned.index)
            news_X = news_X.fillna(0.0)
            # Prefix kolumn news_*
            news_X.columns = [c if c.startswith("news_") else f"news_{c}"
                              for c in news_X.columns]
            X_aligned = pd.concat([X_aligned, news_X], axis=1)

        # Dodaj ticker dummy/embedding (one-hot - simple version)
        # W production lepiej z embedding learnable, ale na start OK
        X_aligned[f"ticker_{ticker}"] = 1.0

        parts_X.append(X_aligned)
        parts_y.append(y_aligned["label"])
        parts_w.append(y_aligned["sample_weight"])
        parts_t1.append(y_aligned["t1"])
        parts_ret.append(y_aligned["ret"])
        parts_ticker.append(pd.Series(ticker, index=X_aligned.index))

    if not parts_X:
        raise ValueError("No data to train on")

    # Concat - może generować NaN w ticker_* kolumnach z innych tickerów
    X = pd.concat(parts_X, axis=0).fillna(0.0)
    y = pd.concat(parts_y, axis=0)
    w = pd.concat(parts_w, axis=0)
    t1 = pd.concat(parts_t1, axis=0)
    ret = pd.concat(parts_ret, axis=0)
    ticker = pd.concat(parts_ticker, axis=0)

    # KRYTYCZNE: Sortuj po timestamp żeby walk-forward działał chronologicznie!
    sort_idx = X.index.argsort()
    X = X.iloc[sort_idx]
    y = y.iloc[sort_idx]
    w = w.iloc[sort_idx]
    t1 = t1.iloc[sort_idx]
    ret = ret.iloc[sort_idx]
    ticker = ticker.iloc[sort_idx]

    feature_names = list(X.columns)
    logger.info(f"Dataset: {len(X)} samples, {len(feature_names)} features, "
                f"{ticker.nunique()} tickers")
    logger.info(f"Class balance: {y.value_counts().to_dict()}")

    return TrainingDataset(
        X=X, y=y, weights=w, t1=t1, returns=ret, tickers=ticker,
        feature_names=feature_names,
    )


# ============================================================
# TRAINER
# ============================================================
def train_walk_forward(
    dataset: TrainingDataset,
    splitter,
    model_params: dict | None = None,
    use_sample_weights: bool = True,
) -> TrainingResult:
    """
    Trenuje model z walk-forward / purged k-fold.
    """
    if model_params is None:
        model_params = {
            "max_iter": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_samples_leaf": 30,
            "l2_regularization": 1.0,
            "random_state": 42,
        }

    result = TrainingResult(feature_names=dataset.feature_names)

    for fold in splitter.split(dataset.t1):
        if fold.n_train < 100 or fold.n_val < 20:
            logger.warning(f"Fold {fold.fold_id}: za mało sampli "
                           f"(train={fold.n_train}, val={fold.n_val}), skip")
            continue

        X_tr = dataset.X.iloc[fold.train_idx]
        y_tr = dataset.y.iloc[fold.train_idx]
        w_tr = dataset.weights.iloc[fold.train_idx]

        X_val = dataset.X.iloc[fold.val_idx]
        y_val = dataset.y.iloc[fold.val_idx]
        ret_val = dataset.returns.iloc[fold.val_idx]
        t1_val = dataset.t1.iloc[fold.val_idx]
        tk_val = dataset.tickers.iloc[fold.val_idx]

        model = HistGradientBoostingClassifier(**model_params)

        if use_sample_weights:
            # Normalizacja wag żeby suma była == n
            w_norm = w_tr * len(w_tr) / w_tr.sum() if w_tr.sum() > 0 else None
            model.fit(X_tr.values, y_tr.values, sample_weight=w_norm.values if w_norm is not None else None)
        else:
            model.fit(X_tr.values, y_tr.values)

        # Predict
        val_proba = model.predict_proba(X_val.values)[:, 1]
        val_pred = (val_proba >= 0.5).astype(int)

        # Metryki
        try:
            auc = float(roc_auc_score(y_val, val_proba))
        except ValueError:
            auc = float("nan")
        accuracy = float(accuracy_score(y_val, val_pred))
        brier = float(brier_score_loss(y_val, val_proba))
        try:
            ll = float(log_loss(y_val, np.clip(val_proba, 1e-7, 1 - 1e-7)))
        except Exception:
            ll = float("nan")

        # Feature importance - HistGBM nie ma natywnie, ale możemy zrobić permutation
        # Na start pomijamy (kosztowne), pokażemy jak zrobić w v2
        feat_imp = pd.Series(0.0, index=dataset.feature_names)

        result.folds.append(FoldResult(
            fold_id=fold.fold_id,
            train_range=fold.train_range,
            val_range=fold.val_range,
            n_train=fold.n_train,
            n_val=fold.n_val,
            auc=auc,
            accuracy=accuracy,
            brier=brier,
            log_loss=ll,
            val_predictions=pd.Series(val_proba, index=X_val.index),
            val_labels=y_val,
            val_returns=ret_val,
            val_t1=t1_val,
            val_tickers=tk_val,
            feature_importance=feat_imp,
        ))
        logger.info(
            f"Fold {fold.fold_id}: n_tr={fold.n_train}, n_val={fold.n_val}, "
            f"AUC={auc:.3f}, ACC={accuracy:.3f}, Brier={brier:.3f}"
        )

    # Final model na całości (do zapisu)
    if use_sample_weights:
        w_full = dataset.weights * len(dataset.weights) / dataset.weights.sum()
        final = HistGradientBoostingClassifier(**model_params)
        final.fit(dataset.X.values, dataset.y.values, sample_weight=w_full.values)
    else:
        final = HistGradientBoostingClassifier(**model_params)
        final.fit(dataset.X.values, dataset.y.values)
    result.final_model = final

    return result


# ============================================================
# CALIBRATION DIAGNOSTICS
# ============================================================
def calibration_diagnostics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Zwraca DataFrame z reliability diagram data."""
    fraction_pos, mean_pred = calibration_curve(labels, probs, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({
        "mean_predicted": mean_pred,
        "fraction_positive": fraction_pos,
        "calibration_error": np.abs(mean_pred - fraction_pos),
    })


if __name__ == "__main__":
    print("Trainer module loaded. Run train_pipeline.py for end-to-end test.")
