"""
Crypto Rebalancing Backtester.

KLUCZOWE RÓŻNICE vs equities backtester:
  1. Continuous position sizing: pos = (P_up - 0.5) * 2 * max_position
     P=0.5 -> 0 pos, P=0.9 -> +80%, P=0.1 -> -80%
  2. Rebalancing co 4h - calculate target, compare to current, trade delta
  3. Funding cost - co 8h płacisz/dostajesz proporcjonalnie do pozycji
  4. Long+Short symmetric
  5. Maker fee = rebate (-0.01%) - zarabiasz spread jeśli używasz limit orders

KOSZTY (Binance Futures VIP 0):
  - Maker: -0.01% (rebate, dostajesz)
  - Taker: +0.04% (płacisz)
  - Slippage: 1-5 bps zależnie od coina
  - Funding: -0.01% to +0.05% per 8h, zazwyczaj +0.01%

POSITION SIZING:
  target_pos[t] = clip((P_up[t] - 0.5) * 2 * max_pos, -max_pos, +max_pos)
  trade_size[t] = target_pos[t] - current_pos[t-1]
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CryptoBacktestConfig:
    # Position sizing
    max_position_pct: float = 0.20      # 20% kapitału per coin
    min_confidence_to_trade: float = 0.55  # P>0.55 lub P<0.45
    rebalance_threshold_pct: float = 0.30  # tylko trade jeśli zmiana >30% target

    # Direction
    allow_long: bool = True
    allow_short: bool = True

    # Costs (Binance Futures, taker default)
    taker_fee_bps: float = 4.0          # 0.04%
    maker_fee_bps: float = -1.0         # -0.01% rebate
    slippage_bps: float = 3.0           # avg dla top 10 coins
    use_taker: bool = True              # market orders default

    # Funding
    apply_funding: bool = True

    # Capital
    initial_capital: float = 10_000.0

    # Concurrency
    max_concurrent_positions: int = 5

    # Risk limits (stop trading triggers)
    daily_loss_limit_pct: float = 0.03
    max_drawdown_stop_pct: float = 0.20

    # Annualization
    bars_per_year: int = 365 * 24       # hourly bars
    decisions_per_year: int = 365 * 6   # 6 decisions/day (every 4h)


@dataclass
class CryptoTrade:
    timestamp: pd.Timestamp
    symbol: str
    side: str                           # 'long', 'short', 'flat'
    pos_change: float                   # zmiana pozycji jako % kapitału
    target_position: float              # docelowa pozycja po trade
    confidence: float                   # P(up) z modelu
    cost_bps: float                     # koszt tego rebalansu
    price: float


@dataclass
class CryptoBacktestResult:
    trades: list[CryptoTrade] = field(default_factory=list)
    portfolio_history: pd.DataFrame | None = None
    metrics: dict = field(default_factory=dict)
    equity_curve: pd.Series | None = None


def calculate_target_position(
    p_up: float,
    config: CryptoBacktestConfig,
) -> float:
    """
    Continuous sizing: position size proporcjonalna do confidence.

    P(up) = 0.5 -> 0 (no info)
    P(up) = 1.0 -> +max_pos (full long)
    P(up) = 0.0 -> -max_pos (full short)

    Z minimum confidence threshold (poniżej = flat).
    """
    # Threshold filter
    if abs(p_up - 0.5) < (config.min_confidence_to_trade - 0.5):
        return 0.0

    # Linear scaling z thresholdu
    sign = 1 if p_up > 0.5 else -1
    if sign > 0 and not config.allow_long:
        return 0.0
    if sign < 0 and not config.allow_short:
        return 0.0

    # Map z [min_conf, 1.0] do [0, max_pos]
    excess = abs(p_up - 0.5) - (config.min_confidence_to_trade - 0.5)
    range_ = 0.5 - (config.min_confidence_to_trade - 0.5)
    if range_ <= 0:
        return sign * config.max_position_pct
    fraction = excess / range_
    fraction = min(fraction, 1.0)
    return sign * fraction * config.max_position_pct


def run_crypto_backtest(
    predictions: pd.DataFrame,    # MultiIndex (timestamp, symbol) -> P(up)
    prices: pd.DataFrame,          # DataFrame z kolumną close per symbol
    funding_rates: pd.DataFrame,   # DataFrame z funding per symbol
    config: CryptoBacktestConfig,
) -> CryptoBacktestResult:
    """
    Symuluje rebalancing strategy.

    Args:
        predictions: long-format DataFrame z columnami [timestamp, symbol, p_up]
                     LUB pivoted DataFrame z timestamp index i symbol columns
        prices: pivoted DataFrame timestamp x symbols, values = close prices
        funding_rates: pivoted, w tym samym indeksie co prices

    Returns:
        CryptoBacktestResult z trades, equity curve, metrics
    """
    # Normalize predictions to wide format
    if isinstance(predictions, pd.DataFrame) and "p_up" in predictions.columns:
        if "symbol" in predictions.columns and "timestamp" in predictions.columns:
            preds_wide = predictions.pivot(
                index="timestamp", columns="symbol", values="p_up"
            )
        else:
            preds_wide = predictions
    else:
        preds_wide = predictions

    # Align all
    common_timestamps = (preds_wide.index
                         .intersection(prices.index)
                         .intersection(funding_rates.index))
    common_symbols = (set(preds_wide.columns)
                      & set(prices.columns)
                      & set(funding_rates.columns))
    common_timestamps = sorted(common_timestamps)
    common_symbols = sorted(common_symbols)

    preds_wide = preds_wide.loc[common_timestamps, common_symbols]
    prices = prices.loc[common_timestamps, common_symbols]
    funding_rates = funding_rates.loc[common_timestamps, common_symbols]

    if len(preds_wide) == 0:
        logger.warning("No data after alignment")
        return CryptoBacktestResult()

    # State
    capital = config.initial_capital
    positions = {sym: 0.0 for sym in common_symbols}  # pos jako % kapitału
    trades: list[CryptoTrade] = []
    portfolio_records = []
    cost_bps = (config.taker_fee_bps if config.use_taker else config.maker_fee_bps) + config.slippage_bps

    daily_pnl = 0.0
    current_day = common_timestamps[0].date() if hasattr(common_timestamps[0], 'date') else None
    halted = False
    peak_equity = capital

    for t_idx, t in enumerate(common_timestamps):
        # Track daily P&L for risk limit
        t_date = t.date() if hasattr(t, 'date') else None
        if current_day is not None and t_date != current_day:
            daily_pnl = 0.0
            current_day = t_date
            halted = False  # reset daily halt

        # Mark-to-market BEFORE rebalancing (PnL z poprzedniego cyklu)
        if t_idx > 0:
            prev_t = common_timestamps[t_idx - 1]
            for sym in common_symbols:
                pos = positions[sym]
                if pos == 0:
                    continue
                p_now = prices.loc[t, sym]
                p_prev = prices.loc[prev_t, sym]
                if pd.isna(p_now) or pd.isna(p_prev) or p_prev == 0:
                    continue
                ret = (p_now - p_prev) / p_prev
                pnl_pct = pos * ret  # % kapitału (nie absolute)
                pnl_dollar = capital * pnl_pct
                capital += pnl_dollar
                daily_pnl += pnl_pct

                # Funding cost (apply each bar - rough proxy)
                if config.apply_funding:
                    funding = funding_rates.loc[t, sym]
                    if pd.notna(funding):
                        # Funding paid co 8h w realu, my aplikujemy proporcjonalnie per bar
                        # Long positions płaca funding jeśli > 0
                        funding_cost_pct = pos * funding / 8.0  # proportional za 1h
                        capital -= capital * funding_cost_pct
                        daily_pnl -= funding_cost_pct

        # Check risk limits
        peak_equity = max(peak_equity, capital)
        current_dd = (capital - peak_equity) / peak_equity
        if abs(current_dd) > config.max_drawdown_stop_pct:
            if not halted:
                logger.warning(f"Max DD breached at {t}: {current_dd:.2%}, HALTED")
            halted = True

        if abs(daily_pnl) > config.daily_loss_limit_pct and daily_pnl < 0:
            halted = True

        # Snapshot
        portfolio_records.append({
            "timestamp": t,
            "capital": capital,
            "total_position": sum(abs(p) for p in positions.values()),
            "n_positions": sum(1 for p in positions.values() if abs(p) > 0.01),
            "halted": halted,
        })

        if halted:
            # Close all positions (forced)
            for sym in common_symbols:
                if abs(positions[sym]) > 0.001:
                    cost_to_close = abs(positions[sym]) * cost_bps / 1e4
                    capital -= capital * cost_to_close
                    positions[sym] = 0.0
            continue

        # REBALANCE - calculate targets
        targets = {}
        for sym in common_symbols:
            p_up = preds_wide.loc[t, sym]
            if pd.isna(p_up):
                targets[sym] = positions[sym]  # keep current
                continue
            target = calculate_target_position(p_up, config)
            targets[sym] = target

        # Apply max concurrent positions constraint
        # Sort by absolute target, keep top N
        target_items = [(sym, t) for sym, t in targets.items() if abs(t) > 0.01]
        target_items.sort(key=lambda x: abs(x[1]), reverse=True)
        active_syms = set(s for s, _ in target_items[:config.max_concurrent_positions])
        for sym in common_symbols:
            if sym not in active_syms:
                targets[sym] = 0.0  # close jeśli nie w top N

        # Execute trades
        for sym in common_symbols:
            current = positions[sym]
            target = targets[sym]
            change = target - current
            # Threshold - tylko trade jeśli zmiana > 30% magnitude pozycji
            if abs(change) < 0.001:
                continue
            relative_change = abs(change) / max(abs(current), abs(target), 0.01)
            if relative_change < config.rebalance_threshold_pct and abs(target) > 0.01:
                continue

            # Cost = |change| * cost_bps
            cost_pct = abs(change) * cost_bps / 1e4
            capital -= capital * cost_pct

            positions[sym] = target

            side = "long" if target > 0 else ("short" if target < 0 else "flat")
            p_up = preds_wide.loc[t, sym] if pd.notna(preds_wide.loc[t, sym]) else 0.5
            trades.append(CryptoTrade(
                timestamp=t,
                symbol=sym,
                side=side,
                pos_change=change,
                target_position=target,
                confidence=float(p_up),
                cost_bps=cost_bps,
                price=float(prices.loc[t, sym]) if pd.notna(prices.loc[t, sym]) else 0.0,
            ))

    # Build outputs
    portfolio_df = pd.DataFrame(portfolio_records).set_index("timestamp")
    equity_curve = portfolio_df["capital"]

    metrics = compute_crypto_metrics(equity_curve, trades, config)

    return CryptoBacktestResult(
        trades=trades,
        portfolio_history=portfolio_df,
        metrics=metrics,
        equity_curve=equity_curve,
    )


def compute_crypto_metrics(
    equity: pd.Series,
    trades: list[CryptoTrade],
    config: CryptoBacktestConfig,
) -> dict:
    """Sharpe, Sortino, Max DD, Hit rate, Profit Factor, Calmar."""
    if equity.empty:
        return {"n_trades": 0}

    # Hourly returns z equity curve
    eq_returns = equity.pct_change().dropna()
    n_hours = len(eq_returns)
    annualized_factor = np.sqrt(config.bars_per_year)

    metrics = {
        "n_trades": len(trades),
        "n_long_trades": sum(1 for t in trades if t.side == "long"),
        "n_short_trades": sum(1 for t in trades if t.side == "short"),
        "n_flat_trades": sum(1 for t in trades if t.side == "flat"),
        "initial_capital": config.initial_capital,
        "final_capital": float(equity.iloc[-1]),
        "total_return_pct": float((equity.iloc[-1] / config.initial_capital - 1) * 100),
    }

    # Sharpe
    if eq_returns.std() > 0:
        metrics["sharpe_ratio"] = float(eq_returns.mean() / eq_returns.std() * annualized_factor)
    else:
        metrics["sharpe_ratio"] = 0.0

    # Sortino
    downside = eq_returns[eq_returns < 0]
    if len(downside) > 1 and downside.std() > 0:
        metrics["sortino_ratio"] = float(eq_returns.mean() / downside.std() * annualized_factor)
    else:
        metrics["sortino_ratio"] = 0.0

    # Max DD
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    metrics["max_drawdown"] = float(dd.min())

    # Calmar (annualized return / max DD)
    n_years = n_hours / config.bars_per_year
    if n_years > 0 and metrics["max_drawdown"] < 0:
        cagr = (equity.iloc[-1] / config.initial_capital) ** (1 / n_years) - 1
        metrics["cagr"] = float(cagr)
        metrics["calmar_ratio"] = float(cagr / abs(metrics["max_drawdown"]))
    else:
        metrics["cagr"] = 0.0
        metrics["calmar_ratio"] = 0.0

    # Hit rate (z trades): % rebalans-windows które zarabiały
    # Liczone z eq_returns - hours w plus vs minus
    metrics["hours_positive_pct"] = float((eq_returns > 0).mean())

    # Avg trades per day
    if n_hours > 0:
        metrics["trades_per_day"] = len(trades) / (n_hours / 24)
    else:
        metrics["trades_per_day"] = 0

    # Average position concentration
    portfolio_df = pd.DataFrame()  # placeholder

    return metrics


if __name__ == "__main__":
    print("Crypto backtester loaded.")
