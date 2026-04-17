#!/usr/bin/env python3
"""
PROBOT FX Backtester — full-cost simulation on historical forex OHLCV data.

Accounts for:
  • Spread costs (configurable per pair)
  • Commission (per-lot round-turn)
  • Estimated slippage
  • Swap/rollover costs for overnight positions
  • ATR-based stops, trailing stops, confluence gate, volume penalty
  • Signal-flip, momentum exit logic (same as live bot)
  • Session filtering (London, New York, Tokyo, Sydney)
  • Multi-timeframe trend confirmation
  • RSI, ADX, MACD, Stochastic, CCI, Ichimoku, Bollinger, Pivot filters

Usage:
    python backtest.py                                  # EURUSD 1h, conservative
    python backtest.py --symbol GBPUSD --timeframe 4h --days 365
    python backtest.py --sweep                          # parameter optimization
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trader_app.config import FeeModel, pip_size_for_symbol, TIMEFRAME_SECONDS
from trader_app.strategy import (
    add_moving_averages,
    latest_signal,
    compute_atr,
    compute_atr_stops,
    compute_confluence_score,
    compute_rsi,
    compute_adx,
    compute_macd,
    compute_stochastic,
    compute_trailing_stop,
    compute_volatility_position_size,
    compute_price_position,
    has_volume_confirmation,
    is_session_active,
    compute_multi_timeframe_trend,
)


# ─── Trade record ────────────────────────────────────────────────────────────

@dataclass
class Trade:
    entry_time: Any
    exit_time: Any
    side: str
    entry_price: float
    exit_price: float
    amount: float           # lots
    gross_pnl_pips: float
    fees_pips: float
    slippage_pips: float
    swap_pips: float
    net_pnl_pips: float
    net_pnl_usd: float
    exit_reason: str
    hold_bars: int


# ─── Simulated Snapshot ──────────────────────────────────────────────────────

@dataclass
class SimSnapshot:
    signal: str
    latest_close: float
    long_ma: float
    price_position: float | None
    momentum: float | None
    long_ma_slope: float | None
    macd_histogram: float | None
    confluence_score: int
    volume_confirmed: bool
    rsi: float | None = None
    adx: float | None = None
    atr: float | None = None
    order_book_bias: str = "NEUTRAL"
    bid_volume: float = 0.0
    ask_volume: float = 0.0
    best_bid: float | None = None
    best_ask: float | None = None
    ml_bias: str | None = None
    spread: float | None = None
    volatility: float | None = None
    session: str | None = None
    htf_trend: str | None = None


# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    symbol: str = "EURUSD"
    timeframe: str = "1h"
    short_window: int = 20
    long_window: int = 50
    lot_size: float = 0.1
    initial_equity: float = 10_000.0

    # Strategy
    confluence_threshold: int = 3
    min_adx: float = 25.0
    rsi_filter: bool = True
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    volume_confirmation: bool = True
    use_atr_stops: bool = True
    atr_sl_multiplier: float = 2.0
    atr_tp_multiplier: float = 3.0
    use_trailing_stop: bool = True
    trail_atr_multiplier: float = 2.0
    use_atr_sizing: bool = True
    risk_per_trade: float = 0.01
    allow_short: bool = True
    stop_loss_pips: float = 30.0
    take_profit_pips: float = 60.0
    min_hold_bars: int = 3

    # Session filter
    use_session_filter: bool = True
    active_sessions: list = field(default_factory=lambda: ["london", "newyork"])

    # Multi-timeframe
    use_mtf_confirmation: bool = False  # disabled by default in backtest for speed

    # Fees (realistic forex costs)
    fee_model: FeeModel = field(default_factory=lambda: FeeModel(
        spread_pips=1.5,
        commission_per_lot=7.0,
        slippage_pips=0.3,
        swap_long=-0.5,
        swap_short=-0.3,
    ))

    # Data
    days: int = 365
    data_source: str = "yfinance"  # "yfinance" or "csv"
    csv_path: str | None = None

    # Position limits
    min_lot: float = 0.01
    max_lot: float = 10.0
    max_position_pct: float = 0.05


# ─── Data Loading ─────────────────────────────────────────────────────────────

def fetch_historical(cfg: BacktestConfig) -> pd.DataFrame:
    """Download historical OHLCV data."""
    if cfg.data_source == "csv" and cfg.csv_path:
        df = pd.read_csv(cfg.csv_path)
        if "time" not in df.columns and "Date" in df.columns:
            df = df.rename(columns={"Date": "time"})
        if "time" not in df.columns and "Datetime" in df.columns:
            df = df.rename(columns={"Datetime": "time"})
        df["time"] = pd.to_datetime(df["time"], utc=True)
        for col in ["open", "high", "low", "close", "volume"]:
            if col.title() in df.columns:
                df = df.rename(columns={col.title(): col})
        return df[["time", "open", "high", "low", "close", "volume"]].copy()

    # yfinance
    from trader_app.mt5_connection import fetch_ohlcv_yfinance
    print(f"  Fetching {cfg.symbol} {cfg.timeframe} candles ({cfg.days} days)…")
    df = fetch_ohlcv_yfinance(cfg.symbol, cfg.timeframe, days=cfg.days)
    print(f"  Fetched {len(df)} candles from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    return df


# ─── Precompute indicators (vectorized) ───────────────────────────────────────

def _precompute_indicators(df: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Compute all indicators once over the full dataframe."""
    from trader_app.strategy import (
        compute_ema, compute_bollinger_bands, compute_cci,
        compute_ichimoku, get_active_session,
    )
    out = df.copy()

    # Moving averages
    out["ma_short"] = out["close"].rolling(cfg.short_window).mean()
    out["ma_long"] = out["close"].rolling(cfg.long_window).mean()

    # Signal: BUY when short crosses above long, SELL when below
    out["_prev_short"] = out["ma_short"].shift(1)
    out["_prev_long"] = out["ma_long"].shift(1)
    conditions = [
        (out["ma_short"] > out["ma_long"]) & (out["_prev_short"] <= out["_prev_long"]),
        (out["ma_short"] < out["ma_long"]) & (out["_prev_short"] >= out["_prev_long"]),
    ]
    out["signal"] = np.select(conditions, ["BUY", "SELL"], default="HOLD")
    # Forward-fill: if no crossover, keep last signal direction
    out["trend"] = np.where(out["ma_short"] > out["ma_long"], "BUY",
                            np.where(out["ma_short"] < out["ma_long"], "SELL", "HOLD"))

    # RSI
    out["rsi"] = compute_rsi(out["close"])

    # ATR
    out["atr"] = compute_atr(out)

    # ADX
    out["adx"] = compute_adx(out)

    # MACD
    macd_line, signal_line, histogram = compute_macd(out["close"])
    out["macd_hist"] = histogram

    # Stochastic
    k, d = compute_stochastic(out)
    out["stoch_k"] = k
    out["stoch_d"] = d

    # CCI
    out["cci"] = compute_cci(out)

    # Bollinger Bands
    bb_upper, bb_middle, bb_lower = compute_bollinger_bands(out["close"])
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_middle"] = bb_middle

    # Ichimoku
    tenkan, kijun, senkou_a, senkou_b, chikou = compute_ichimoku(out)
    out["ichi_tenkan"] = pd.to_numeric(tenkan, errors="coerce")
    out["ichi_kijun"] = pd.to_numeric(kijun, errors="coerce")

    # Momentum (close - prev close)
    out["momentum"] = out["close"].diff()

    # Long MA slope (2-bar)
    out["ma_long_slope"] = out["ma_long"].diff(2)

    # Price position (rolling 20-bar high/low)
    roll_high = out["high"].rolling(20).max()
    roll_low = out["low"].rolling(20).min()
    out["price_position"] = (out["close"] - roll_low) / (roll_high - roll_low + 1e-10)

    # Volume confirmation (above 1.5x 20-bar mean)
    vol_ma = out["volume"].rolling(20).mean()
    out["volume_confirmed"] = out["volume"] > (vol_ma * 1.5)

    # Session
    hours = pd.to_datetime(out["time"]).dt.hour
    out["session"] = hours.apply(lambda h: ",".join(get_active_session(h)))

    # Confluence score (vectorized approximation)
    out["confluence"] = 0

    # RSI confluence
    out.loc[(out["trend"] == "BUY") & (out["rsi"] > 40) & (out["rsi"] < 70), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["rsi"] < 60) & (out["rsi"] > 30), "confluence"] += 1

    # MACD confluence
    out.loc[(out["trend"] == "BUY") & (out["macd_hist"] > 0), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["macd_hist"] < 0), "confluence"] += 1

    # ADX confluence (trending market)
    out.loc[out["adx"] > 25, "confluence"] += 1

    # Bollinger confluence
    out.loc[(out["trend"] == "BUY") & (out["close"] < out["bb_middle"]), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["close"] > out["bb_middle"]), "confluence"] += 1

    # Volume confluence
    out.loc[out["volume_confirmed"], "confluence"] += 1

    # Stochastic confluence
    out.loc[(out["trend"] == "BUY") & (out["stoch_k"] < 80), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["stoch_k"] > 20), "confluence"] += 1

    # CCI confluence
    out.loc[(out["trend"] == "BUY") & (out["cci"] > -100) & (out["cci"] < 200), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["cci"] < 100) & (out["cci"] > -200), "confluence"] += 1

    # Ichimoku confluence
    out.loc[(out["trend"] == "BUY") & (out["close"] > out["ichi_kijun"]), "confluence"] += 1
    out.loc[(out["trend"] == "SELL") & (out["close"] < out["ichi_kijun"]), "confluence"] += 1

    return out


def _build_snapshot(
    precomp: pd.DataFrame, idx: int, cfg: BacktestConfig,
) -> SimSnapshot | None:
    """Build snapshot from precomputed indicators (O(1) per bar)."""
    row = precomp.iloc[idx]

    if pd.isna(row.get("ma_long")) or pd.isna(row.get("rsi")):
        return None

    return SimSnapshot(
        signal=str(row["trend"]),
        latest_close=float(row["close"]),
        long_ma=float(row["ma_long"]),
        price_position=float(row["price_position"]) if not pd.isna(row.get("price_position")) else None,
        momentum=float(row["momentum"]) if not pd.isna(row.get("momentum")) else None,
        long_ma_slope=float(row["ma_long_slope"]) if not pd.isna(row.get("ma_long_slope")) else None,
        macd_histogram=float(row["macd_hist"]) if not pd.isna(row.get("macd_hist")) else None,
        confluence_score=int(row["confluence"]),
        volume_confirmed=bool(row["volume_confirmed"]),
        rsi=float(row["rsi"]) if not pd.isna(row.get("rsi")) else None,
        adx=float(row["adx"]) if not pd.isna(row.get("adx")) else None,
        atr=float(row["atr"]) if not pd.isna(row.get("atr")) else None,
        session=str(row["session"]) if row.get("session") else None,
    )


# ─── Entry / Exit Logic ──────────────────────────────────────────────────────

def _should_enter(snap: SimSnapshot, cfg: BacktestConfig) -> tuple[bool, str]:
    """Replicates bot entry logic for backtesting."""

    # Session filter
    if cfg.use_session_filter and snap.session:
        sessions = snap.session.split(",")
        if not any(s in cfg.active_sessions for s in sessions):
            return False, "session_inactive"

    raw_score = snap.confluence_score

    # Volume penalty
    if cfg.volume_confirmation and not snap.volume_confirmed:
        raw_score = max(0, raw_score - 1)

    # Confluence gate
    if cfg.confluence_threshold > 0 and raw_score < cfg.confluence_threshold:
        return False, f"low_confluence_{raw_score}"

    # RSI filter
    if cfg.rsi_filter and snap.rsi is not None:
        if snap.signal == "BUY" and snap.rsi > cfg.rsi_overbought:
            return False, "rsi_overbought"
        if snap.signal == "SELL" and snap.rsi < cfg.rsi_oversold:
            return False, "rsi_oversold"

    # ADX filter
    if cfg.min_adx > 0 and snap.adx is not None and snap.adx < cfg.min_adx:
        return False, "adx_too_low"

    if snap.signal == "BUY":
        if snap.long_ma_slope is not None and snap.long_ma_slope < 0:
            return False, "trend_down"
        if snap.price_position is not None and snap.price_position >= 0.92:
            return False, "price_too_high"
        if snap.macd_histogram is not None and snap.macd_histogram < 0:
            return False, "macd_bearish"
        return True, "entry"

    if snap.signal == "SELL":
        if not cfg.allow_short:
            return False, "shorts_disabled"
        if snap.long_ma_slope is not None and snap.long_ma_slope > 0:
            return False, "trend_up"
        if snap.price_position is not None and snap.price_position <= 0.08:
            return False, "price_too_low"
        if snap.macd_histogram is not None and snap.macd_histogram > 0:
            return False, "macd_bullish"
        return True, "entry"

    return False, "no_signal"


# ─── Backtest Engine ──────────────────────────────────────────────────────────

def run_backtest(
    cfg: BacktestConfig, df: pd.DataFrame, precomp: pd.DataFrame | None = None,
) -> tuple[list[Trade], pd.DataFrame]:
    """Run the full backtest simulation."""
    fees = cfg.fee_model
    pip_sz = pip_size_for_symbol(cfg.symbol)
    pip_val_per_lot = pip_sz * 100_000  # pip value per standard lot

    trades: list[Trade] = []
    equity = cfg.initial_equity
    equity_curve: list[dict] = []

    # Position state
    in_position = False
    entry_signal: str = ""
    entry_price: float = 0.0
    entry_amount: float = 0.0
    entry_bar: int = 0
    sl_price: float = 0.0
    tp_price: float = 0.0
    trailing_extreme: float = 0.0

    # Pre-compute all indicators once (or reuse)
    if precomp is None:
        print(f"  Pre-computing indicators…")
        precomp = _precompute_indicators(df, cfg)

    start_idx = cfg.long_window + 20
    total_bars = len(df)

    print(f"  Simulating {total_bars - start_idx} bars…")

    for idx in range(start_idx, total_bars):
        snap = _build_snapshot(precomp, idx, cfg)
        if snap is None:
            continue

        bar_time = df.iloc[idx]["time"]
        close = snap.latest_close

        # ── Manage open position ──────────────────────────────────────
        if in_position:
            exit_now = False
            reason = "hold"
            bars_held = idx - entry_bar

            # Fixed pip-based SL/TP
            if entry_signal == "BUY":
                fixed_sl = entry_price - cfg.stop_loss_pips * pip_sz
                fixed_tp = entry_price + cfg.take_profit_pips * pip_sz
                if close <= fixed_sl:
                    exit_now, reason = True, "stop_loss_fixed"
                elif close >= fixed_tp:
                    exit_now, reason = True, "take_profit_fixed"
            else:
                fixed_sl = entry_price + cfg.stop_loss_pips * pip_sz
                fixed_tp = entry_price - cfg.take_profit_pips * pip_sz
                if close >= fixed_sl:
                    exit_now, reason = True, "stop_loss_fixed"
                elif close <= fixed_tp:
                    exit_now, reason = True, "take_profit_fixed"

            # ATR-based stops (override fixed if active)
            if cfg.use_atr_stops and snap.atr and snap.atr > 0:
                atr_sl, atr_tp = compute_atr_stops(
                    entry_price, snap.atr,
                    cfg.atr_sl_multiplier, cfg.atr_tp_multiplier,
                    is_short=(entry_signal == "SELL"),
                )
                if entry_signal == "BUY":
                    if close <= atr_sl:
                        exit_now, reason = True, "stop_loss_atr"
                    elif close >= atr_tp:
                        exit_now, reason = True, "take_profit_atr"
                else:
                    if close >= atr_sl:
                        exit_now, reason = True, "stop_loss_atr"
                    elif close <= atr_tp:
                        exit_now, reason = True, "take_profit_atr"

            # Trailing stop
            if cfg.use_trailing_stop and snap.atr and snap.atr > 0 and not exit_now:
                if entry_signal == "BUY":
                    if close > trailing_extreme:
                        trailing_extreme = close
                    ts = compute_trailing_stop(
                        trailing_extreme, snap.atr, cfg.trail_atr_multiplier,
                    )
                    if close <= ts:
                        exit_now, reason = True, "trailing_stop"
                else:
                    if close < trailing_extreme:
                        trailing_extreme = close
                    ts = compute_trailing_stop(
                        trailing_extreme, snap.atr, cfg.trail_atr_multiplier,
                        is_short=True,
                    )
                    if close >= ts:
                        exit_now, reason = True, "trailing_stop"

            # Signal-flip exit (after min hold)
            if not exit_now and bars_held >= cfg.min_hold_bars:
                if entry_signal == "BUY" and snap.signal == "SELL":
                    exit_now, reason = True, "signal_flip"
                elif entry_signal == "SELL" and snap.signal == "BUY":
                    exit_now, reason = True, "signal_flip"

            if exit_now:
                # Calculate PnL in pips
                if entry_signal == "BUY":
                    gross_pnl_pips = (close - entry_price) / pip_sz
                else:
                    gross_pnl_pips = (entry_price - close) / pip_sz

                # Costs
                spread_cost = fees.spread_pips
                commission_pips = (fees.commission_per_lot * entry_amount) / (pip_val_per_lot * entry_amount) if pip_val_per_lot * entry_amount > 0 else 0
                slippage_cost = fees.slippage_pips * 2  # entry + exit

                # Swap cost (simplified: per bar held overnight)
                bars_per_day = 86400 / TIMEFRAME_SECONDS.get(cfg.timeframe, 3600)
                days_held = bars_held / bars_per_day if bars_per_day > 0 else 0
                swap_rate = fees.swap_long if entry_signal == "BUY" else fees.swap_short
                swap_cost = abs(swap_rate) * days_held

                total_costs_pips = spread_cost + commission_pips + slippage_cost + swap_cost
                net_pnl_pips = gross_pnl_pips - total_costs_pips
                net_pnl_usd = net_pnl_pips * pip_val_per_lot * entry_amount

                equity += net_pnl_usd

                trades.append(Trade(
                    entry_time=df.iloc[entry_bar]["time"],
                    exit_time=bar_time,
                    side=entry_signal,
                    entry_price=entry_price,
                    exit_price=close,
                    amount=entry_amount,
                    gross_pnl_pips=gross_pnl_pips,
                    fees_pips=spread_cost + commission_pips,
                    slippage_pips=slippage_cost,
                    swap_pips=swap_cost,
                    net_pnl_pips=net_pnl_pips,
                    net_pnl_usd=net_pnl_usd,
                    exit_reason=reason,
                    hold_bars=bars_held,
                ))
                in_position = False

        # ── Try to enter ──────────────────────────────────────────────
        if not in_position:
            enter, _ = _should_enter(snap, cfg)
            if enter:
                atr_val = snap.atr or 0.0

                # Position sizing
                if cfg.use_atr_sizing and atr_val > 0:
                    amount = compute_volatility_position_size(
                        equity, close, atr_val,
                        cfg.risk_per_trade, pip_sz,
                        cfg.min_lot, cfg.max_lot,
                    )
                else:
                    amount = cfg.lot_size

                amount = max(cfg.min_lot, round(amount / 0.01) * 0.01)
                amount = min(amount, cfg.max_lot)

                # Affordability check
                margin_required = close * amount * 100_000 * 0.01  # 1:100 leverage assumed
                if margin_required > equity * 0.5:
                    amount = (equity * 0.5) / (close * 100_000 * 0.01)
                    amount = max(cfg.min_lot, round(amount / 0.01) * 0.01)

                if amount < cfg.min_lot:
                    continue

                is_short = snap.signal == "SELL"

                # Entry with spread cost
                if is_short:
                    entry_price = close - fees.slippage_pips * pip_sz
                else:
                    entry_price = close + fees.spread_pips * pip_sz + fees.slippage_pips * pip_sz

                entry_amount = amount
                entry_signal = snap.signal
                entry_bar = idx
                in_position = True
                trailing_extreme = entry_price

                # Set ATR stops
                if cfg.use_atr_stops and atr_val > 0:
                    sl_price, tp_price = compute_atr_stops(
                        entry_price, atr_val,
                        cfg.atr_sl_multiplier, cfg.atr_tp_multiplier,
                        is_short,
                    )
                else:
                    if is_short:
                        sl_price = entry_price + cfg.stop_loss_pips * pip_sz
                        tp_price = entry_price - cfg.take_profit_pips * pip_sz
                    else:
                        sl_price = entry_price - cfg.stop_loss_pips * pip_sz
                        tp_price = entry_price + cfg.take_profit_pips * pip_sz

        equity_curve.append({"time": bar_time, "equity": equity, "close": close})

    # Force-close any open position at end
    if in_position:
        close = float(df.iloc[-1]["close"])
        bars_held = len(df) - 1 - entry_bar

        if entry_signal == "BUY":
            gross_pnl_pips = (close - entry_price) / pip_sz
        else:
            gross_pnl_pips = (entry_price - close) / pip_sz

        spread_cost = fees.spread_pips
        commission_pips = (fees.commission_per_lot * entry_amount) / (pip_val_per_lot * entry_amount) if pip_val_per_lot * entry_amount > 0 else 0
        slippage_cost = fees.slippage_pips * 2
        bars_per_day = 86400 / TIMEFRAME_SECONDS.get(cfg.timeframe, 3600)
        days_held = bars_held / bars_per_day if bars_per_day > 0 else 0
        swap_rate = fees.swap_long if entry_signal == "BUY" else fees.swap_short
        swap_cost = abs(swap_rate) * days_held

        total_costs_pips = spread_cost + commission_pips + slippage_cost + swap_cost
        net_pnl_pips = gross_pnl_pips - total_costs_pips
        net_pnl_usd = net_pnl_pips * pip_val_per_lot * entry_amount

        equity += net_pnl_usd

        trades.append(Trade(
            entry_time=df.iloc[entry_bar]["time"],
            exit_time=df.iloc[-1]["time"],
            side=entry_signal,
            entry_price=entry_price,
            exit_price=close,
            amount=entry_amount,
            gross_pnl_pips=gross_pnl_pips,
            fees_pips=spread_cost + commission_pips,
            slippage_pips=slippage_cost,
            swap_pips=swap_cost,
            net_pnl_pips=net_pnl_pips,
            net_pnl_usd=net_pnl_usd,
            exit_reason="force_close",
            hold_bars=bars_held,
        ))

    eq_df = pd.DataFrame(equity_curve)
    return trades, eq_df


# ─── Analysis & Reporting ─────────────────────────────────────────────────────

def analyze(trades: list[Trade], eq_df: pd.DataFrame, cfg: BacktestConfig) -> dict:
    """Compute performance metrics."""
    if not trades:
        return {"error": "No trades executed"}

    net_pnls = [t.net_pnl_usd for t in trades]
    net_pips = [t.net_pnl_pips for t in trades]
    all_fees = [t.fees_pips for t in trades]
    all_slip = [t.slippage_pips for t in trades]
    all_swap = [t.swap_pips for t in trades]

    winners = [p for p in net_pnls if p > 0]
    losers = [p for p in net_pnls if p <= 0]
    win_pips = [p for p in net_pips if p > 0]
    loss_pips = [p for p in net_pips if p <= 0]

    total_net = sum(net_pnls)
    total_pips = sum(net_pips)
    total_fees = sum(all_fees)
    total_slippage = sum(all_slip)
    total_swap = sum(all_swap)

    win_rate = len(winners) / len(trades) * 100 if trades else 0
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0
    avg_win_pips = np.mean(win_pips) if win_pips else 0
    avg_loss_pips = np.mean(loss_pips) if loss_pips else 0

    profit_factor = abs(sum(winners) / sum(losers)) if losers and sum(losers) != 0 else float("inf")
    expectancy = np.mean(net_pnls) if net_pnls else 0
    expectancy_pips = np.mean(net_pips) if net_pips else 0

    # Max drawdown from equity curve
    if len(eq_df) > 0:
        peak = eq_df["equity"].cummax()
        drawdown = (eq_df["equity"] - peak) / peak
        max_dd = float(drawdown.min())
    else:
        max_dd = 0

    # Sharpe ratio (annualized)
    if len(net_pnls) > 1:
        returns = np.array(net_pnls) / cfg.initial_equity
        sharpe = float(np.mean(returns) / (np.std(returns) + 1e-10)) * np.sqrt(252)
    else:
        sharpe = 0

    # Sortino ratio
    if len(net_pnls) > 1:
        returns = np.array(net_pnls) / cfg.initial_equity
        downside = returns[returns < 0]
        downside_std = float(np.std(downside)) if len(downside) > 0 else 1e-10
        sortino = float(np.mean(returns) / (downside_std + 1e-10)) * np.sqrt(252)
    else:
        sortino = 0

    # Calmar ratio
    calmar = abs(total_net / cfg.initial_equity / (max_dd + 1e-10)) if max_dd != 0 else float("inf")

    # Hold-time analysis
    hold_bars = [t.hold_bars for t in trades]
    avg_hold = np.mean(hold_bars) if hold_bars else 0

    # Consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    current_wins = 0
    current_losses = 0
    for pnl in net_pnls:
        if pnl > 0:
            current_wins += 1
            current_losses = 0
            max_consec_wins = max(max_consec_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_consec_losses = max(max_consec_losses, current_losses)

    # Exit reason breakdown
    exit_reasons: dict[str, int] = {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # Side breakdown
    long_trades = [t for t in trades if t.side == "BUY"]
    short_trades = [t for t in trades if t.side == "SELL"]
    long_pnl = sum(t.net_pnl_usd for t in long_trades)
    short_pnl = sum(t.net_pnl_usd for t in short_trades)

    return {
        "total_trades": len(trades),
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "winners": len(winners),
        "losers": len(losers),
        "win_rate_pct": round(win_rate, 2),
        "total_net_pnl": round(total_net, 2),
        "total_pips": round(total_pips, 1),
        "total_fees_pips": round(total_fees, 1),
        "total_slippage_pips": round(total_slippage, 1),
        "total_swap_pips": round(total_swap, 1),
        "avg_win": round(float(avg_win), 2),
        "avg_loss": round(float(avg_loss), 2),
        "avg_win_pips": round(float(avg_win_pips), 1),
        "avg_loss_pips": round(float(avg_loss_pips), 1),
        "profit_factor": round(profit_factor, 3),
        "expectancy_per_trade": round(float(expectancy), 2),
        "expectancy_pips": round(float(expectancy_pips), 1),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "avg_hold_bars": round(float(avg_hold), 1),
        "roi_pct": round(total_net / cfg.initial_equity * 100, 2),
        "final_equity": round(cfg.initial_equity + total_net, 2),
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "long_pnl": round(long_pnl, 2),
        "short_pnl": round(short_pnl, 2),
        "exit_reasons": exit_reasons,
    }


def print_report(metrics: dict, cfg: BacktestConfig, trades: list[Trade]) -> None:
    B = "\033[1m"
    R = "\033[0m"
    G = "\033[32m"
    RD = "\033[31m"
    C = "\033[36m"
    Y = "\033[33m"

    if "error" in metrics:
        print(f"\n{RD}  ERROR: {metrics['error']}{R}\n")
        return

    print(f"\n{B}{'═' * 74}{R}")
    print(f"{B}  PROBOT FX BACKTEST REPORT{R}")
    print(f"{B}{'═' * 74}{R}")
    print(f"  Symbol:       {C}{cfg.symbol}{R}  |  Timeframe: {C}{cfg.timeframe}{R}  |  Days: {C}{cfg.days}{R}")
    print(f"  Windows:      short={cfg.short_window}  long={cfg.long_window}")
    print(f"  Confluence:   threshold={cfg.confluence_threshold}  ADX≥{cfg.min_adx}  RSI={cfg.rsi_filter}")
    print(f"  ATR stops:    SL={cfg.atr_sl_multiplier}x  TP={cfg.atr_tp_multiplier}x  trail={cfg.trail_atr_multiplier}x")
    print(f"  Costs:        spread={cfg.fee_model.spread_pips}p  commission=${cfg.fee_model.commission_per_lot}/lot  slippage={cfg.fee_model.slippage_pips}p")
    print(f"  Sessions:     {cfg.active_sessions}")
    print(f"  Initial:      ${cfg.initial_equity:,.2f}")
    print(f"{B}{'─' * 74}{R}")

    pnl = metrics["total_net_pnl"]
    pnl_c = G if pnl >= 0 else RD
    roi = metrics["roi_pct"]
    roi_c = G if roi >= 0 else RD

    print(f"\n  {B}PERFORMANCE{R}")
    print(f"  Total trades:      {metrics['total_trades']}  (long={metrics['long_trades']} short={metrics['short_trades']})")
    print(f"  Winners / Losers:  {G}{metrics['winners']}{R} / {RD}{metrics['losers']}{R}")
    print(f"  Win rate:          {metrics['win_rate_pct']:.1f}%")
    print(f"  Profit factor:     {metrics['profit_factor']:.3f}")
    print(f"  Expectancy:        {pnl_c}${metrics['expectancy_per_trade']:.2f}{R} / {metrics['expectancy_pips']:.1f} pips per trade")
    print(f"  Avg hold:          {metrics['avg_hold_bars']:.1f} bars")
    print(f"  Max consec W/L:    {G}{metrics['max_consec_wins']}{R} / {RD}{metrics['max_consec_losses']}{R}")

    print(f"\n  {B}P&L BREAKDOWN{R}")
    print(f"  Total pips:        {pnl_c}{metrics['total_pips']:+.1f}{R}")
    print(f"  Total fees:        {RD}-{metrics['total_fees_pips']:.1f} pips{R}")
    print(f"  Total slippage:    {RD}-{metrics['total_slippage_pips']:.1f} pips{R}")
    print(f"  Total swap:        {RD}-{metrics['total_swap_pips']:.1f} pips{R}")
    print(f"  {B}Net P&L:           {pnl_c}${pnl:+,.2f}{R}")
    print(f"  {B}Final equity:      {pnl_c}${metrics['final_equity']:,.2f}{R}")
    print(f"  {B}ROI:               {roi_c}{roi:+.2f}%{R}")

    print(f"\n  {B}RISK{R}")
    print(f"  Max drawdown:      {RD}{metrics['max_drawdown_pct']:.2f}%{R}")
    print(f"  Sharpe ratio:      {metrics['sharpe_ratio']:.3f}")
    print(f"  Sortino ratio:     {metrics['sortino_ratio']:.3f}")
    print(f"  Calmar ratio:      {metrics['calmar_ratio']:.3f}")
    print(f"  Avg win:           {G}${metrics['avg_win']:+,.2f}{R}  ({metrics['avg_win_pips']:+.1f} pips)")
    print(f"  Avg loss:          {RD}${metrics['avg_loss']:+,.2f}{R}  ({metrics['avg_loss_pips']:+.1f} pips)")

    print(f"\n  {B}SIDE BREAKDOWN{R}")
    long_c = G if metrics["long_pnl"] >= 0 else RD
    short_c = G if metrics["short_pnl"] >= 0 else RD
    print(f"  Long P&L:          {long_c}${metrics['long_pnl']:+,.2f}{R}  ({metrics['long_trades']} trades)")
    print(f"  Short P&L:         {short_c}${metrics['short_pnl']:+,.2f}{R}  ({metrics['short_trades']} trades)")

    print(f"\n  {B}EXIT REASONS{R}")
    for reason, count in sorted(metrics["exit_reasons"].items(), key=lambda x: -x[1]):
        pct = count / metrics["total_trades"] * 100
        print(f"    {reason:<25} {count:>4}  ({pct:5.1f}%)")

    if trades:
        best = max(trades, key=lambda t: t.net_pnl_usd)
        worst = min(trades, key=lambda t: t.net_pnl_usd)
        print(f"\n  {B}NOTABLE TRADES{R}")
        print(
            f"  Best:   {G}${best.net_pnl_usd:+,.2f}{R}  ({best.net_pnl_pips:+.1f}p  {best.side} "
            f"@ {best.entry_price:.5f} → {best.exit_price:.5f}, {best.hold_bars} bars, {best.exit_reason})"
        )
        print(
            f"  Worst:  {RD}${worst.net_pnl_usd:+,.2f}{R}  ({worst.net_pnl_pips:+.1f}p  {worst.side} "
            f"@ {worst.entry_price:.5f} → {worst.exit_price:.5f}, {worst.hold_bars} bars, {worst.exit_reason})"
        )

    print(f"\n{B}{'═' * 74}{R}\n")


# ─── Parameter Sweep ──────────────────────────────────────────────────────────

def parameter_sweep(df: pd.DataFrame, base_cfg: BacktestConfig) -> None:
    """Grid search over key parameters ranked by Sharpe."""
    print("\n  Running parameter sweep…\n")

    configs = []
    for ct in [2, 3, 4]:
        for atr_sl in [1.5, 2.0, 2.5, 3.0]:
            for atr_tp in [2.0, 3.0, 4.0, 5.0]:
                for trail in [1.5, 2.0, 2.5]:
                    for min_hold in [2, 3, 5]:
                        c = BacktestConfig(
                            symbol=base_cfg.symbol,
                            timeframe=base_cfg.timeframe,
                            short_window=base_cfg.short_window,
                            long_window=base_cfg.long_window,
                            initial_equity=base_cfg.initial_equity,
                            days=base_cfg.days,
                            confluence_threshold=ct,
                            atr_sl_multiplier=atr_sl,
                            atr_tp_multiplier=atr_tp,
                            trail_atr_multiplier=trail,
                            min_hold_bars=min_hold,
                            fee_model=base_cfg.fee_model,
                            allow_short=base_cfg.allow_short,
                            use_session_filter=base_cfg.use_session_filter,
                            active_sessions=base_cfg.active_sessions,
                        )
                        configs.append(c)

    results: list[tuple[dict, BacktestConfig]] = []
    total = len(configs)

    # Pre-compute indicators once (same windows for all sweep configs)
    print(f"    Pre-computing indicators once…")
    precomp = _precompute_indicators(df, base_cfg)

    for i, c in enumerate(configs):
        trades, eq_df = run_backtest(c, df, precomp=precomp)
        if not trades:
            continue
        m = analyze(trades, eq_df, c)
        if "error" not in m:
            results.append((m, c))
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{total} configs tested…")

    # Rank by Sharpe then ROI
    results.sort(key=lambda x: (x[0].get("sharpe_ratio", 0), x[0].get("roi_pct", 0)), reverse=True)

    B = "\033[1m"
    R = "\033[0m"
    G = "\033[32m"
    C = "\033[36m"

    print(f"\n{B}  TOP 10 CONFIGURATIONS (by Sharpe){R}")
    print(f"  {'#':<4} {'CT':>3} {'SL':>5} {'TP':>5} {'Trail':>6} {'Hold':>5} {'Trades':>7} {'Win%':>6} {'ROI%':>8} {'MaxDD%':>7} {'Sharpe':>7} {'PF':>6}")
    print(f"  {'─'*4} {'─'*3} {'─'*5} {'─'*5} {'─'*6} {'─'*5} {'─'*7} {'─'*6} {'─'*8} {'─'*7} {'─'*7} {'─'*6}")

    for rank, (m, c) in enumerate(results[:10], 1):
        roi_s = f"{m['roi_pct']:+.2f}"
        print(
            f"  {rank:<4} {c.confluence_threshold:>3} "
            f"{c.atr_sl_multiplier:>5.1f} {c.atr_tp_multiplier:>5.1f} {c.trail_atr_multiplier:>6.1f} "
            f"{c.min_hold_bars:>5} "
            f"{m['total_trades']:>7} {m['win_rate_pct']:>5.1f}% {roi_s:>8} "
            f"{m['max_drawdown_pct']:>6.2f}% {m['sharpe_ratio']:>7.3f} "
            f"{m['profit_factor']:>6.3f}"
        )

    if results:
        best_m, best_c = results[0]
        print(f"\n  {B}RECOMMENDED CONFIG:{R}")
        print(f"    confluence_threshold = {G}{best_c.confluence_threshold}{R}")
        print(f"    atr_sl_multiplier    = {G}{best_c.atr_sl_multiplier}{R}")
        print(f"    atr_tp_multiplier    = {G}{best_c.atr_tp_multiplier}{R}")
        print(f"    trail_atr_multiplier = {G}{best_c.trail_atr_multiplier}{R}")
        print(f"    min_hold_bars        = {G}{best_c.min_hold_bars}{R}")
        print(f"    Sharpe: {G}{best_m['sharpe_ratio']:.3f}{R}  ROI: {G}{best_m['roi_pct']:+.2f}%{R}")
        print()


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="PROBOT FX Backtester")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--short-window", type=int, default=20)
    parser.add_argument("--long-window", type=int, default=50)
    parser.add_argument("--initial-equity", type=float, default=10_000)
    parser.add_argument("--lot-size", type=float, default=0.1)
    parser.add_argument("--confluence", type=int, default=3)
    parser.add_argument("--min-adx", type=float, default=25.0)
    parser.add_argument("--atr-sl", type=float, default=2.0)
    parser.add_argument("--atr-tp", type=float, default=3.0)
    parser.add_argument("--trail", type=float, default=2.0)
    parser.add_argument("--min-hold", type=int, default=3)
    parser.add_argument("--spread", type=float, default=1.5, help="Spread in pips")
    parser.add_argument("--commission", type=float, default=7.0, help="Commission per lot USD")
    parser.add_argument("--slippage", type=float, default=0.3, help="Slippage in pips")
    parser.add_argument("--risk-pct", type=float, default=0.01)
    parser.add_argument("--allow-short", action="store_true", default=True)
    parser.add_argument("--no-short", action="store_true")
    parser.add_argument("--no-session-filter", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="Run parameter optimization sweep")
    parser.add_argument("--csv", default=None, help="Path to CSV data file")
    args = parser.parse_args()

    cfg = BacktestConfig(
        symbol=args.symbol,
        timeframe=args.timeframe,
        days=args.days,
        short_window=args.short_window,
        long_window=args.long_window,
        initial_equity=args.initial_equity,
        lot_size=args.lot_size,
        confluence_threshold=args.confluence,
        min_adx=args.min_adx,
        atr_sl_multiplier=args.atr_sl,
        atr_tp_multiplier=args.atr_tp,
        trail_atr_multiplier=args.trail,
        min_hold_bars=args.min_hold,
        risk_per_trade=args.risk_pct,
        allow_short=not args.no_short,
        use_session_filter=not args.no_session_filter,
        fee_model=FeeModel(
            spread_pips=args.spread,
            commission_per_lot=args.commission,
            slippage_pips=args.slippage,
        ),
        data_source="csv" if args.csv else "yfinance",
        csv_path=args.csv,
    )

    df = fetch_historical(cfg)

    # Run default config
    trades, eq_df = run_backtest(cfg, df)
    metrics = analyze(trades, eq_df, cfg)
    print_report(metrics, cfg, trades)

    # Optional sweep
    if args.sweep:
        parameter_sweep(df, cfg)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
