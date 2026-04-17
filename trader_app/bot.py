"""Bot loop, position supervision, execution logic, and dashboard."""
from __future__ import annotations

import csv
import json
import queue as _queue_module
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trader_app.config import Settings, TIMEFRAME_SECONDS, pip_size_for_symbol
from trader_app.strategy import (
    add_moving_averages,
    latest_signal,
    compute_atr,
    compute_atr_stops,
    compute_trailing_stop,
    compute_volatility_position_size,
    compute_confluence_score,
    compute_price_position,
    compute_latest_macd,
    has_volume_confirmation,
    compute_rsi,
    compute_adx,
    compute_ml_bias,
    reward_ml_model,
    is_session_active,
    compute_multi_timeframe_trend,
)

# ─── ANSI Codes ──────────────────────────────────────────────────────────────

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_BLUE = "\033[34m"
ANSI_MAGENTA = "\033[35m"
ANSI_CYAN = "\033[36m"
ANSI_WHITE = "\033[37m"
ANSI_CLEAR_SCREEN = "\033[2J\033[H"

_PROBOT_ART = [
    "██████╗ ██████╗  ██████╗ ██████╗  ██████╗ ████████╗",
    "██╔══██╗██╔══██╗██╔═══██╗██╔══██╗██╔═══██╗╚══██╔══╝",
    "██████╔╝██████╔╝██║   ██║██████╔╝██║   ██║   ██║   ",
    "██╔═══╝ ██╔══██╗██║   ██║██╔══██╗██║   ██║   ██║   ",
    "██║     ██║  ██║╚██████╔╝██████╔╝╚██████╔╝   ██║   ",
    "╚═╝     ╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝    ╚═╝   ",
]


def _color_text(text: str, *codes: str) -> str:
    if not sys.stdout.isatty():
        return text
    return "".join(codes) + text + ANSI_RESET


def _dashboard_label(text: str) -> str:
    return _color_text(text, ANSI_BOLD, ANSI_CYAN)


def _dashboard_value(text: str, color_code: str | None = None) -> str:
    if color_code:
        return _color_text(text, ANSI_BOLD, color_code)
    return _color_text(text, ANSI_BOLD, ANSI_WHITE)


# ─── Command Queue ───────────────────────────────────────────────────────────

_command_queue: _queue_module.Queue[str] = _queue_module.Queue()


def _run_input_thread() -> None:
    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd:
                _command_queue.put(cmd)
    except Exception:
        pass


def _start_input_thread() -> None:
    if not sys.stdin or sys.stdin.closed or not sys.stdin.isatty():
        return
    t = threading.Thread(target=_run_input_thread, daemon=True)
    t.start()


def read_user_command() -> str | None:
    try:
        return _command_queue.get_nowait()
    except _queue_module.Empty:
        return None


# ─── Bot State ───────────────────────────────────────────────────────────────

@dataclass
class BotState:
    has_position: bool = False
    last_entry_signal: str | None = None
    entry_timestamp: float | None = None
    entry_price: float | None = None
    entry_amount: float | None = None  # lots
    entry_cost: float | None = None
    last_total_equity: float | None = None
    last_candle_time: float | None = None
    peak_equity: float | None = None
    position_ticket: int | None = None
    daily_loss: float = 0.0
    daily_loss_date: str | None = None
    trade_count_today: int = 0
    last_loss_time: float | None = None
    trailing_extreme: float | None = None


@dataclass(frozen=True)
class OrderExecution:
    success: bool
    message: str
    filled_amount: float | None = None
    average_price: float | None = None
    cost: float | None = None
    order_id: int | None = None


@dataclass(frozen=True)
class MarketSnapshot:
    signal: str
    bid_volume: float
    ask_volume: float
    order_book_bias: str
    latest_close: float
    best_bid: float | None
    best_ask: float | None
    long_ma: float
    ml_bias: str | None = None
    recent_low: float | None = None
    recent_high: float | None = None
    price_position: float | None = None
    momentum: float | None = None
    volatility: float | None = None
    order_book_imbalance: float | None = None
    spread: float | None = None
    long_ma_slope: float | None = None
    latest_bar_time: float | None = None
    macd_histogram: float | None = None
    confluence_score: int | None = None
    volume_confirmed: bool | None = None
    rsi: float | None = None
    adx: float | None = None
    atr: float | None = None
    session: str | None = None
    htf_trend: str | None = None


@dataclass(frozen=True)
class CycleOutcome:
    message: str
    terminate: bool = False
    snapshot: MarketSnapshot | None = None


# ─── State Persistence ───────────────────────────────────────────────────────

def load_state(state_file: str) -> BotState:
    path = Path(state_file)
    if not path.exists():
        return BotState()
    data = json.loads(path.read_text())
    return BotState(
        has_position=bool(data.get("has_position", False)),
        last_entry_signal=data.get("last_entry_signal"),
        entry_timestamp=data.get("entry_timestamp"),
        entry_price=data.get("entry_price"),
        entry_amount=data.get("entry_amount"),
        entry_cost=data.get("entry_cost"),
        last_total_equity=data.get("last_total_equity"),
        last_candle_time=data.get("last_candle_time"),
        peak_equity=data.get("peak_equity"),
        position_ticket=data.get("position_ticket"),
        daily_loss=data.get("daily_loss", 0.0),
        daily_loss_date=data.get("daily_loss_date"),
        trade_count_today=data.get("trade_count_today", 0),
        last_loss_time=data.get("last_loss_time"),
        trailing_extreme=data.get("trailing_extreme"),
    )


def save_state(state_file: str, state: BotState) -> None:
    path = Path(state_file)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(state), indent=2, sort_keys=True) + "\n")


# ─── Trade Record Logging ────────────────────────────────────────────────────

def _write_trade_record(path: Path, record: dict[str, Any]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    fieldnames = [
        "timestamp", "signal", "order_book_bias", "latest_close",
        "best_bid", "best_ask", "long_ma", "price_position",
        "momentum", "volatility", "spread", "long_ma_slope",
        "order_book_imbalance", "has_position", "entry_signal",
        "entry_price", "entry_amount", "last_total_equity",
        "decision", "outcome", "rsi", "adx", "atr",
        "confluence_score", "session", "htf_trend",
    ]
    with path.open("a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def record_trade_snapshot(
    settings: Settings, state: BotState, snapshot: MarketSnapshot,
    decision: str | None = None, outcome: str = "",
) -> None:
    if not settings.record_file:
        return
    path = Path(settings.record_file)
    if path.parent and path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "signal": snapshot.signal,
        "order_book_bias": snapshot.order_book_bias,
        "latest_close": snapshot.latest_close,
        "best_bid": _fmt(snapshot.best_bid),
        "best_ask": _fmt(snapshot.best_ask),
        "long_ma": snapshot.long_ma,
        "price_position": _fmt(snapshot.price_position),
        "momentum": _fmt(snapshot.momentum),
        "volatility": _fmt(snapshot.volatility),
        "spread": _fmt(snapshot.spread),
        "long_ma_slope": _fmt(snapshot.long_ma_slope),
        "order_book_imbalance": _fmt(snapshot.order_book_imbalance),
        "has_position": state.has_position,
        "entry_signal": _fmt(state.last_entry_signal),
        "entry_price": _fmt(state.entry_price),
        "entry_amount": _fmt(state.entry_amount),
        "last_total_equity": _fmt(state.last_total_equity),
        "decision": decision or "",
        "outcome": outcome,
        "rsi": _fmt(snapshot.rsi),
        "adx": _fmt(snapshot.adx),
        "atr": _fmt(snapshot.atr),
        "confluence_score": _fmt(snapshot.confluence_score),
        "session": _fmt(snapshot.session),
        "htf_trend": _fmt(snapshot.htf_trend),
    }
    _write_trade_record(path, record)


# ─── Order Execution ─────────────────────────────────────────────────────────

def execute_trade(
    settings: Settings, signal: str, lots: float,
    fallback_price: float | None = None,
    sl_price: float | None = None,
    tp_price: float | None = None,
    connection: Any | None = None,
) -> OrderExecution:
    """Execute a trade either via MT5 or dry-run simulation."""
    side = signal.upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported signal: {signal}")
    if lots <= 0:
        raise ValueError("lot_size must be positive.")

    if not settings.execute_orders:
        # DRY RUN with spread + slippage simulation
        if fallback_price is not None:
            pip_sz = pip_size_for_symbol(settings.symbol)
            spread_adj = settings.fee_model.spread_pips * pip_sz
            slip_adj = settings.fee_model.slippage_pips * pip_sz
            if side == "BUY":
                sim_price = fallback_price + spread_adj / 2 + slip_adj
            else:
                sim_price = fallback_price - spread_adj / 2 - slip_adj
            cost = sim_price * lots * 100_000
        else:
            sim_price = None
            cost = None
        return OrderExecution(
            success=True,
            message=f"DRY_RUN {signal} {lots:.2f} lots {settings.symbol}",
            filled_amount=lots,
            average_price=sim_price,
            cost=cost,
        )

    # Live MT5 execution
    from trader_app.mt5_connection import place_order_mt5
    result = place_order_mt5(
        symbol=settings.symbol,
        order_type=side,
        lots=lots,
        sl_price=sl_price,
        tp_price=tp_price,
        magic=settings.magic_number,
    )

    if result["success"]:
        return OrderExecution(
            success=True,
            message=f"EXECUTED {signal} {lots:.2f} lots {settings.symbol}",
            filled_amount=result.get("volume", lots),
            average_price=result.get("price"),
            cost=result.get("price", 0) * lots * 100_000 if result.get("price") else None,
            order_id=result.get("order_id"),
        )
    else:
        return OrderExecution(
            success=False,
            message=f"FAILED {signal} {lots:.2f} lots: {result['message']}",
        )


# ─── Market Inspection ───────────────────────────────────────────────────────

def inspect_market(settings: Settings, data_source: Any = None) -> MarketSnapshot:
    """Build a MarketSnapshot from current market data.

    data_source: either an MT5Connection or a callable returning a DataFrame
    """
    from trader_app.mt5_connection import MT5_AVAILABLE

    if MT5_AVAILABLE and settings.execute_orders:
        from trader_app.mt5_connection import fetch_ohlcv_mt5, fetch_tick_data_mt5
        frame = fetch_ohlcv_mt5(
            settings.symbol, settings.timeframe,
            count=settings.long_window + 60,
        )
        tick_data = fetch_tick_data_mt5(settings.symbol)
    elif callable(data_source):
        frame = data_source()
        tick_data = {"bids": 0.0, "asks": 0.0, "bid_price": None, "ask_price": None}
    else:
        raise RuntimeError("No data source available. Connect MT5 or provide data.")

    analyzed = add_moving_averages(frame, settings.short_window, settings.long_window)
    signal = latest_signal(analyzed)
    latest_close = float(analyzed.iloc[-1]["close"])
    long_ma = float(analyzed.iloc[-1]["ma_long"])

    # Price position
    recent_low, recent_high, price_position = compute_price_position(frame)

    # Momentum
    previous_close = float(frame.iloc[-2]["close"]) if len(frame) >= 2 else latest_close
    momentum = latest_close - previous_close

    # Volatility
    volatility = float(frame["close"].rolling(10).std().iloc[-1]) if len(frame) >= 10 else 0.0

    # Tick data (order book proxy)
    bid_volume = tick_data["bids"]
    ask_volume = tick_data["asks"]
    best_bid = tick_data["bid_price"]
    best_ask = tick_data["ask_price"]

    # Order book bias from tick pressure
    if bid_volume + ask_volume > 0:
        if ask_volume >= bid_volume * settings.fee_model.spread_pips:
            order_book_bias = "SELL"
        elif bid_volume >= ask_volume * settings.fee_model.spread_pips:
            order_book_bias = "BUY"
        else:
            order_book_bias = "NEUTRAL"
        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
    else:
        order_book_bias = "NEUTRAL"
        imbalance = 0.0

    # Spread
    pip_sz = pip_size_for_symbol(settings.symbol)
    spread_val = 0.0
    if best_bid and best_ask and best_ask > best_bid:
        spread_val = (best_ask - best_bid) / pip_sz

    # Long MA slope
    long_ma_slope = None
    if len(analyzed) >= 3:
        long_ma_slope = float(analyzed["ma_long"].iloc[-1] - analyzed["ma_long"].iloc[-3])

    # Bar time
    latest_bar_time = float(frame["time"].iloc[-1].timestamp())

    # MACD
    _, _, macd_hist_val = compute_latest_macd(frame)

    # Confluence
    confluence = compute_confluence_score(frame, signal)

    # Volume
    vol_confirmed = has_volume_confirmation(frame)

    # RSI
    rsi_val = float(compute_rsi(frame["close"]).iloc[-1])

    # ADX
    adx_val = float(compute_adx(frame).iloc[-1])

    # ATR
    atr_val = float(compute_atr(frame).iloc[-1])

    # Session
    from datetime import datetime, timezone
    now_utc = datetime.now(timezone.utc)
    from trader_app.strategy import get_active_session
    active = get_active_session(now_utc.hour)
    session_str = ",".join(active)

    # Higher timeframe trend
    htf_trend = "NEUTRAL"
    if settings.use_mtf_confirmation:
        try:
            if MT5_AVAILABLE and settings.execute_orders:
                htf_frame = fetch_ohlcv_mt5(
                    settings.symbol, settings.htf_timeframe,
                    count=settings.long_window + 60,
                )
            elif callable(data_source):
                htf_frame = data_source()
            else:
                htf_frame = frame
            htf_trend = compute_multi_timeframe_trend(
                htf_frame, settings.short_window, settings.long_window,
            )
        except Exception:
            htf_trend = "NEUTRAL"

    # ML bias
    ml_bias = None
    if settings.use_xgboost:
        try:
            ml_bias = compute_ml_bias(
                analyzed, settings.short_window, settings.long_window,
                imbalance, spread_val,
            )
        except Exception:
            ml_bias = "UNAVAILABLE"

    return MarketSnapshot(
        signal=signal,
        bid_volume=bid_volume,
        ask_volume=ask_volume,
        order_book_bias=order_book_bias,
        latest_close=latest_close,
        best_bid=best_bid,
        best_ask=best_ask,
        long_ma=long_ma,
        ml_bias=ml_bias,
        recent_low=recent_low,
        recent_high=recent_high,
        price_position=price_position,
        momentum=momentum,
        volatility=volatility,
        order_book_imbalance=imbalance,
        spread=spread_val,
        long_ma_slope=long_ma_slope,
        latest_bar_time=latest_bar_time,
        macd_histogram=macd_hist_val,
        confluence_score=confluence,
        volume_confirmed=vol_confirmed,
        rsi=rsi_val,
        adx=adx_val,
        atr=atr_val,
        session=session_str,
        htf_trend=htf_trend,
    )


# ─── Entry / Exit Logic ─────────────────────────────────────────────────────

def should_enter_position(
    snapshot: MarketSnapshot, settings: Settings,
) -> tuple[bool, str]:
    """Determine whether to enter a position."""

    # Session filter
    if settings.use_session_filter and snapshot.session:
        sessions = snapshot.session.split(",")
        if not any(s in settings.active_sessions for s in sessions):
            return False, "session_inactive"

    # Multi-timeframe trend filter
    if settings.use_mtf_confirmation and snapshot.htf_trend:
        if snapshot.signal == "BUY" and snapshot.htf_trend == "SELL":
            return False, "htf_trend_conflict"
        if snapshot.signal == "SELL" and snapshot.htf_trend == "BUY":
            return False, "htf_trend_conflict"

    # Confluence gate (with volume penalty)
    raw_score = snapshot.confluence_score if snapshot.confluence_score is not None else 0
    if settings.volume_confirmation and snapshot.volume_confirmed is not None and not snapshot.volume_confirmed:
        raw_score = max(0, raw_score - 1)

    if settings.confluence_threshold > 0 and raw_score < settings.confluence_threshold:
        return False, f"low_confluence_{raw_score}"

    # RSI filter
    if settings.rsi_filter and snapshot.rsi is not None:
        if snapshot.signal == "BUY" and snapshot.rsi > settings.rsi_overbought:
            return False, "rsi_overbought"
        if snapshot.signal == "SELL" and snapshot.rsi < settings.rsi_oversold:
            return False, "rsi_oversold"

    # ADX filter
    if settings.min_adx > 0 and snapshot.adx is not None:
        if snapshot.adx < settings.min_adx:
            return False, "adx_too_low"

    if snapshot.signal == "BUY":
        # Trend filter: reject BUY if long MA slope is negative
        if snapshot.long_ma_slope is not None and snapshot.long_ma_slope < 0:
            return False, "trend_down"
        # Price too high
        if snapshot.price_position is not None and snapshot.price_position >= 0.92:
            return False, "price_too_high"
        # MACD confirmation
        if snapshot.macd_histogram is not None and snapshot.macd_histogram < 0 and snapshot.order_book_bias != "BUY":
            return False, "macd_bearish"
        # ML conflict
        if settings.use_xgboost and snapshot.ml_bias and snapshot.ml_bias not in ("BUY", "UNAVAILABLE"):
            if not (snapshot.price_position is not None and snapshot.price_position <= 0.10):
                return False, "ml_conflict"
        return True, "entry_signal"

    if snapshot.signal == "SELL":
        if not settings.allow_short:
            return False, "shorts_disabled"
        if snapshot.long_ma_slope is not None and snapshot.long_ma_slope > 0:
            return False, "trend_up"
        if snapshot.price_position is not None and snapshot.price_position <= 0.08:
            return False, "price_too_low"
        if snapshot.macd_histogram is not None and snapshot.macd_histogram > 0 and snapshot.order_book_bias != "SELL":
            return False, "macd_bullish"
        if settings.use_xgboost and snapshot.ml_bias and snapshot.ml_bias not in ("SELL", "UNAVAILABLE"):
            if not (snapshot.price_position is not None and snapshot.price_position >= 0.90):
                return False, "ml_conflict"
        return True, "entry_signal"

    return False, "no_entry_signal"


def should_exit_position(
    snapshot: MarketSnapshot, state: BotState,
    max_hold_seconds: int | None, now: float, settings: Settings,
) -> tuple[bool, str]:
    """Determine whether to exit current position."""

    # Max hold time
    if (max_hold_seconds is not None
        and state.entry_timestamp is not None
        and now - state.entry_timestamp >= max_hold_seconds):
        return True, "max_hold"

    entry_signal = state.last_entry_signal or "BUY"
    pip_sz = pip_size_for_symbol(settings.symbol)

    if state.entry_price is not None:
        current_price = snapshot.latest_close

        if settings.use_atr_stops and snapshot.atr and snapshot.atr > 0:
            # ATR-based stops
            sl_price, tp_price = compute_atr_stops(
                state.entry_price, snapshot.atr,
                settings.atr_sl_multiplier, settings.atr_tp_multiplier,
                is_short=(entry_signal == "SELL"),
            )
        else:
            # Fixed pip-based stops
            sl_pips_price = settings.stop_loss_pips * pip_sz
            tp_pips_price = settings.take_profit_pips * pip_sz
            if entry_signal == "BUY":
                sl_price = state.entry_price - sl_pips_price
                tp_price = state.entry_price + tp_pips_price
            else:
                sl_price = state.entry_price + sl_pips_price
                tp_price = state.entry_price - tp_pips_price

        if entry_signal == "BUY":
            if current_price <= sl_price + 1e-9:
                return True, "stop_loss"
            if current_price >= tp_price - 1e-9:
                return True, "take_profit"
        else:
            if current_price >= sl_price - 1e-9:
                return True, "stop_loss"
            if current_price <= tp_price + 1e-9:
                return True, "take_profit"

        # Trailing stop
        if settings.use_trailing_stop and snapshot.atr and snapshot.atr > 0:
            extreme = state.trailing_extreme or state.entry_price
            if entry_signal == "BUY":
                if current_price > extreme:
                    extreme = current_price
                ts = compute_trailing_stop(extreme, snapshot.atr, settings.trail_atr_multiplier)
                if current_price <= ts:
                    return True, "trailing_stop"
            else:
                if current_price < extreme:
                    extreme = current_price
                ts = compute_trailing_stop(extreme, snapshot.atr, settings.trail_atr_multiplier, is_short=True)
                if current_price >= ts:
                    return True, "trailing_stop"

    # Min hold bars check for soft exits
    _bar_secs = TIMEFRAME_SECONDS.get(settings.timeframe, 3600)
    bars_held = 0
    if state.entry_timestamp is not None:
        bars_held = int((now - state.entry_timestamp) / _bar_secs)

    if bars_held >= settings.min_hold_bars:
        # Signal flip exit
        if entry_signal == "BUY" and snapshot.signal == "SELL":
            return True, "signal_flip"
        if entry_signal == "SELL" and snapshot.signal == "BUY":
            return True, "signal_flip"

        # Momentum exit
        if entry_signal == "BUY" and snapshot.momentum is not None and snapshot.momentum < 0:
            if snapshot.order_book_bias == "SELL":
                return True, "negative_momentum"
        if entry_signal == "SELL" and snapshot.momentum is not None and snapshot.momentum > 0:
            return True, "positive_momentum"

    # ML signal exit
    if settings.use_xgboost and snapshot.ml_bias:
        if entry_signal == "BUY" and snapshot.ml_bias == "SELL":
            return True, "ml_signal"
        if entry_signal == "SELL" and snapshot.ml_bias == "BUY":
            return True, "ml_signal"

    return False, "hold"


# ─── Duration parsing ────────────────────────────────────────────────────────

def parse_duration(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip().lower()
    if not stripped:
        return None
    units = {"s": 1, "m": 60, "h": 3600}
    unit = stripped[-1]
    if unit not in units:
        raise ValueError("max_hold must end with s, m, or h.")
    amount = stripped[:-1]
    if not amount.isdigit():
        raise ValueError("max_hold must use an integer amount.")
    seconds = int(amount) * units[unit]
    if seconds <= 0:
        raise ValueError("max_hold must be greater than zero.")
    return seconds


# ─── Profit Calculation ──────────────────────────────────────────────────────

def compute_realized_profit(
    state: BotState, exit_price: float, settings: Settings,
) -> tuple[float, float]:
    """Compute realized PnL in pips and USD."""
    if state.entry_price is None or state.entry_amount is None:
        return 0.0, 0.0

    pip_sz = pip_size_for_symbol(settings.symbol)
    lots = state.entry_amount
    pip_val = pip_sz * 100_000 * lots

    if state.last_entry_signal == "BUY":
        pnl_pips = (exit_price - state.entry_price) / pip_sz
    else:
        pnl_pips = (state.entry_price - exit_price) / pip_sz

    # Deduct costs
    spread_cost = settings.fee_model.spread_pips
    commission_cost = settings.fee_model.commission_per_lot * lots / pip_val if pip_val > 0 else 0
    slippage_cost = settings.fee_model.slippage_pips * 2  # entry + exit

    net_pips = pnl_pips - spread_cost - slippage_cost - commission_cost
    net_usd = net_pips * pip_val

    return net_pips, net_usd


def format_realized_profit(
    state: BotState, exit_price: float, settings: Settings,
) -> str:
    pips, usd = compute_realized_profit(state, exit_price, settings)
    return f"profit={usd:.2f}USD ({pips:+.1f}pips)"


# ─── Core Cycle ──────────────────────────────────────────────────────────────

def format_decision_summary(snapshot: MarketSnapshot, settings: Settings) -> str:
    ml_tag = ""
    if settings.use_xgboost:
        ml_val = snapshot.ml_bias if snapshot.ml_bias else "UNAVAILABLE"
        ml_tag = f" ml={ml_val}"
    pp_tag = ""
    if snapshot.price_position is not None:
        pp_tag = f" pp={snapshot.price_position:.2f}"
    sess = f" sess={snapshot.session}" if snapshot.session else ""
    htf = f" htf={snapshot.htf_trend}" if snapshot.htf_trend else ""
    return (
        f"signal={snapshot.signal} ob={snapshot.order_book_bias}"
        f"{ml_tag}{pp_tag}{sess}{htf} "
        f"rsi={snapshot.rsi:.1f} adx={snapshot.adx:.1f}"
    )


def run_cycle(
    settings: Settings, state: BotState,
    data_source: Any = None, connection: Any = None,
) -> CycleOutcome:
    now = time.time()
    max_hold_seconds = parse_duration(settings.max_hold)

    # Reset daily loss counter
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if state.daily_loss_date != today:
        state.daily_loss = 0.0
        state.daily_loss_date = today
        state.trade_count_today = 0

    # Loss cooldown check
    if (settings.loss_cooldown > 0
        and state.last_loss_time is not None
        and now - state.last_loss_time < settings.loss_cooldown):
        return CycleOutcome(
            f"COOLDOWN | waiting {settings.loss_cooldown - (now - state.last_loss_time):.0f}s after loss",
        )

    try:
        snapshot = inspect_market(settings, data_source)
    except Exception as exc:
        return CycleOutcome(f"ERROR | {type(exc).__name__}: {exc}")

    # Equity tracking
    prior_equity = state.last_total_equity
    if prior_equity is None:
        prior_equity = 10_000.0  # default for dry run
        state.last_total_equity = prior_equity

    if state.peak_equity is None or prior_equity > state.peak_equity:
        state.peak_equity = prior_equity

    # Max drawdown protection
    if settings.max_drawdown > 0 and state.peak_equity and state.peak_equity > 0:
        dd = (state.peak_equity - prior_equity) / state.peak_equity
        if dd >= settings.max_drawdown:
            summary = format_decision_summary(snapshot, settings)
            return CycleOutcome(
                f"STOP | {summary} reason=max_drawdown_exceeded dd={dd:.2%}",
                terminate=True, snapshot=snapshot,
            )

    # Max daily loss protection
    if settings.max_daily_loss > 0 and state.peak_equity and state.peak_equity > 0:
        daily_dd = state.daily_loss / state.peak_equity
        if daily_dd >= settings.max_daily_loss:
            summary = format_decision_summary(snapshot, settings)
            return CycleOutcome(
                f"STOP | {summary} reason=max_daily_loss daily_loss={daily_dd:.2%}",
                terminate=True, snapshot=snapshot,
            )

    # ── Manage open position ──────────────────────────────────────────────
    if state.has_position:
        # Update trailing extreme
        if state.entry_price:
            if state.trailing_extreme is None:
                state.trailing_extreme = state.entry_price
            if state.last_entry_signal == "BUY":
                if snapshot.latest_close > state.trailing_extreme:
                    state.trailing_extreme = snapshot.latest_close
            else:
                if snapshot.latest_close < state.trailing_extreme:
                    state.trailing_extreme = snapshot.latest_close

        should_exit, reason = should_exit_position(
            snapshot, state, max_hold_seconds, now, settings,
        )
        if should_exit:
            close_signal = "SELL" if (state.last_entry_signal or "BUY") == "BUY" else "BUY"
            exit_execution = execute_trade(
                settings, close_signal, state.entry_amount or settings.lot_size,
                fallback_price=snapshot.latest_close,
                connection=connection,
            )
            profit_msg = format_realized_profit(state, snapshot.latest_close, settings)
            pnl_pips, pnl_usd = compute_realized_profit(state, snapshot.latest_close, settings)

            # Update daily loss tracking
            if pnl_usd < 0:
                state.daily_loss += abs(pnl_usd)
                state.last_loss_time = now

            # Update equity
            state.last_total_equity = (state.last_total_equity or 10_000) + pnl_usd
            if state.last_total_equity > (state.peak_equity or 0):
                state.peak_equity = state.last_total_equity

            summary = format_decision_summary(snapshot, settings)
            if exit_execution.success:
                state.has_position = False
                state.last_entry_signal = None
                state.entry_timestamp = None
                state.entry_price = None
                state.entry_amount = None
                state.entry_cost = None
                state.position_ticket = None
                state.trailing_extreme = None
                state.last_candle_time = snapshot.latest_bar_time

            return CycleOutcome(
                f"EXIT | {summary} decision={close_signal} reason={reason} | "
                f"{exit_execution.message} | {profit_msg}",
                snapshot=snapshot,
            )

        summary = format_decision_summary(snapshot, settings)
        return CycleOutcome(f"HOLDING | {summary} decision=HOLD", snapshot=snapshot)

    # ── Try to enter ──────────────────────────────────────────────────────
    if snapshot.signal in {"BUY", "SELL"}:
        summary = format_decision_summary(snapshot, settings)
        enter, reason = should_enter_position(snapshot, settings)

        if not enter:
            return CycleOutcome(f"FLAT | {summary} decision=WAIT reason={reason}", snapshot=snapshot)

        # Compute position size
        pip_sz = pip_size_for_symbol(settings.symbol)
        atr_val = snapshot.atr or 0.0
        if settings.use_atr_sizing and atr_val > 0:
            lots = compute_volatility_position_size(
                state.last_total_equity or 10_000,
                snapshot.latest_close, atr_val,
                settings.risk_per_trade, pip_sz,
                settings.min_lot, settings.max_lot,
            )
        else:
            lots = settings.lot_size

        # Round lots to lot_step
        lots = max(settings.min_lot, round(lots / settings.lot_step) * settings.lot_step)
        lots = min(lots, settings.max_lot)

        # Compute SL/TP prices
        if settings.use_atr_stops and atr_val > 0:
            sl_price, tp_price = compute_atr_stops(
                snapshot.latest_close, atr_val,
                settings.atr_sl_multiplier, settings.atr_tp_multiplier,
                is_short=(snapshot.signal == "SELL"),
            )
        else:
            sl_pips_price = settings.stop_loss_pips * pip_sz
            tp_pips_price = settings.take_profit_pips * pip_sz
            if snapshot.signal == "BUY":
                sl_price = snapshot.latest_close - sl_pips_price
                tp_price = snapshot.latest_close + tp_pips_price
            else:
                sl_price = snapshot.latest_close + sl_pips_price
                tp_price = snapshot.latest_close - tp_pips_price

        entry_execution = execute_trade(
            settings, snapshot.signal, lots,
            fallback_price=snapshot.latest_close,
            sl_price=sl_price, tp_price=tp_price,
            connection=connection,
        )

        if entry_execution.success:
            state.has_position = True
            state.last_entry_signal = snapshot.signal
            state.entry_timestamp = now
            state.entry_price = entry_execution.average_price or snapshot.latest_close
            state.entry_amount = entry_execution.filled_amount or lots
            state.entry_cost = entry_execution.cost
            state.last_candle_time = snapshot.latest_bar_time
            state.position_ticket = entry_execution.order_id
            state.trailing_extreme = state.entry_price
            state.trade_count_today += 1

        return CycleOutcome(
            f"ENTRY | {summary} decision={snapshot.signal} | {entry_execution.message}",
            snapshot=snapshot,
        )

    summary = format_decision_summary(snapshot, settings)
    return CycleOutcome(f"FLAT | {summary} decision=WAIT", snapshot=snapshot)


# ─── Dashboard ───────────────────────────────────────────────────────────────

def render_dashboard(
    settings: Settings, state: BotState,
    snapshot: MarketSnapshot, outcome_message: str,
    last_command_output: str = "",
) -> None:
    W = 66

    if sys.stdout.isatty():
        sys.stdout.write(ANSI_CLEAR_SCREEN)
        sys.stdout.flush()

    position_text = "OPEN" if state.has_position else "FLAT"
    position_color = ANSI_GREEN if state.has_position else ANSI_YELLOW
    entry_price = f"{state.entry_price:.5f}" if state.entry_price is not None else "n/a"
    entry_amount = f"{state.entry_amount:.2f}" if state.entry_amount is not None else "n/a"
    price_position = f"{snapshot.price_position:.2f}" if snapshot.price_position is not None else "n/a"
    momentum = f"{snapshot.momentum:.5f}" if snapshot.momentum is not None else "n/a"
    volatility = f"{snapshot.volatility:.5f}" if snapshot.volatility is not None else "n/a"
    equity = f"{state.last_total_equity:.2f}" if state.last_total_equity is not None else "n/a"

    signal_color = ANSI_GREEN if snapshot.signal == "BUY" else ANSI_RED
    rsi_text = f"{snapshot.rsi:.1f}" if snapshot.rsi else "n/a"
    adx_text = f"{snapshot.adx:.1f}" if snapshot.adx else "n/a"
    atr_text = f"{snapshot.atr:.5f}" if snapshot.atr else "n/a"
    macd_text = f"{snapshot.macd_histogram:.5f}" if snapshot.macd_histogram is not None else "n/a"
    confluence_text = str(snapshot.confluence_score) if snapshot.confluence_score is not None else "n/a"
    vol_text = "YES" if snapshot.volume_confirmed else "NO"
    vol_color = ANSI_GREEN if snapshot.volume_confirmed else ANSI_RED
    sess_text = snapshot.session or "n/a"
    htf_text = snapshot.htf_trend or "n/a"
    timestamp = time.strftime("%H:%M:%S")

    # Header
    title = f" PROBOT FX  ·  {settings.symbol}  ·  {timestamp}"
    title_padded = title[:W].ljust(W)
    print(_color_text("╔" + "═" * W + "╗", ANSI_BOLD, ANSI_CYAN))
    print(
        _color_text("║", ANSI_CYAN)
        + _color_text(title_padded, ANSI_BOLD, ANSI_MAGENTA)
        + _color_text("║", ANSI_CYAN)
    )
    print(_color_text("╠" + "═" * W + "╣", ANSI_CYAN))

    # Data rows
    print(
        f"  {_dashboard_label('Position')}: {_dashboard_value(position_text, position_color)}  "
        f"{_dashboard_label('Entry')}: {_dashboard_value(entry_price, ANSI_WHITE)}  "
        f"{_dashboard_label('Lots')}: {_dashboard_value(entry_amount, ANSI_WHITE)}"
    )
    print(
        f"  {_dashboard_label('Signal')}: {_dashboard_value(snapshot.signal, signal_color)}    "
        f"{_dashboard_label('HTF')}: {_dashboard_value(htf_text, ANSI_CYAN)}  "
        f"{_dashboard_label('Session')}: {_dashboard_value(sess_text, ANSI_YELLOW)}"
    )
    print(
        f"  {_dashboard_label('Price')}: {_dashboard_value(f'{snapshot.latest_close:.5f}', ANSI_WHITE)}  "
        f"{_dashboard_label('MA')}: {_dashboard_value(f'{snapshot.long_ma:.5f}', ANSI_WHITE)}  "
        f"{_dashboard_label('Range')}: {_dashboard_value(price_position, ANSI_WHITE)}"
    )
    print(
        f"  {_dashboard_label('Equity')}: {_dashboard_value(equity, ANSI_GREEN)}  "
        f"{_dashboard_label('SL/TP')}: {_dashboard_value(f'{settings.stop_loss_pips}/{settings.take_profit_pips}p', ANSI_WHITE)}  "
        f"{_dashboard_label('Mode')}: {_dashboard_value('live' if settings.execute_orders else 'dry-run', ANSI_WHITE)}"
    )
    print(
        f"  {_dashboard_label('RSI')}: {_dashboard_value(rsi_text, ANSI_YELLOW)}  "
        f"{_dashboard_label('ADX')}: {_dashboard_value(adx_text, ANSI_YELLOW)}  "
        f"{_dashboard_label('ATR')}: {_dashboard_value(atr_text, ANSI_YELLOW)}"
    )
    print(
        f"  {_dashboard_label('MACD')}: {_dashboard_value(macd_text, ANSI_YELLOW)}  "
        f"{_dashboard_label('Confluence')}: {_dashboard_value(confluence_text, ANSI_CYAN)}  "
        f"{_dashboard_label('VolOK')}: {_dashboard_value(vol_text, vol_color)}"
    )
    print(
        f"  {_dashboard_label('Momentum')}: {_dashboard_value(momentum, ANSI_YELLOW)}  "
        f"{_dashboard_label('Volatility')}: {_dashboard_value(volatility, ANSI_YELLOW)}  "
        f"{_dashboard_label('Spread')}: {_dashboard_value(f'{snapshot.spread:.1f}p' if snapshot.spread else 'n/a', ANSI_WHITE)}"
    )

    # Decision line
    print(_color_text("╠" + "═" * W + "╣", ANSI_CYAN))
    decision_line = outcome_message[:W - 2]
    print(
        _color_text("║ ", ANSI_CYAN)
        + _color_text(decision_line.ljust(W - 2), ANSI_WHITE)
        + _color_text(" ║", ANSI_CYAN)
    )

    if last_command_output:
        print(_color_text("╠" + "═" * W + "╣", ANSI_CYAN))
        for raw_line in last_command_output.splitlines()[:10]:
            display = raw_line[:W - 2].ljust(W - 2)
            print(
                _color_text("║ ", ANSI_CYAN)
                + _color_text(display, ANSI_YELLOW)
                + _color_text(" ║", ANSI_CYAN)
            )

    print(_color_text("╚" + "═" * W + "╝", ANSI_BOLD, ANSI_CYAN))

    if sys.stdout.isatty():
        prompt_bar = "─ PROBOT FX " + "─" * (W - 11)
        print(_color_text("╭" + prompt_bar + "╮", ANSI_BOLD, ANSI_CYAN))
        sys.stdout.write(_color_text("│  ❯ ", ANSI_BOLD, ANSI_GREEN))
        sys.stdout.flush()


# ─── Trade History ───────────────────────────────────────────────────────────

def _read_trade_history(record_file: str, n: int = 12) -> list[dict]:
    path = Path(record_file)
    if not path.exists():
        return []
    try:
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        return list(reversed(rows[-n:]))
    except Exception:
        return []


# ─── Interactive Commands ────────────────────────────────────────────────────

def handle_user_command(
    settings: Settings, state: BotState, command: str,
    connection: Any = None,
) -> CycleOutcome:
    if command in {"help", "?"}:
        return CycleOutcome(
            "COMMANDS | help | status | history | cashout | stop",
        )
    if command == "status":
        pos = "OPEN" if state.has_position else "FLAT"
        return CycleOutcome(
            f"STATUS | pos={pos} signal={state.last_entry_signal} "
            f"entry={state.entry_price} lots={state.entry_amount} "
            f"equity={state.last_total_equity}",
        )
    if command in {"history", "hist"}:
        if not settings.record_file:
            return CycleOutcome("HISTORY | no record file configured")
        rows = _read_trade_history(settings.record_file)
        if not rows:
            return CycleOutcome("HISTORY | no records found")
        lines = []
        for r in rows[:10]:
            lines.append(
                f"  {r.get('timestamp', '?')[:16]}  {r.get('decision', '?'):<8} "
                f"{r.get('signal', '?'):<5}  {r.get('latest_close', '?')}"
            )
        return CycleOutcome("\n".join(lines))
    if command == "cashout":
        if not state.has_position:
            return CycleOutcome("MANUAL | no open position | decision=STOP", terminate=True)
        close_signal = "SELL" if (state.last_entry_signal or "BUY") == "BUY" else "BUY"
        exec_result = execute_trade(
            settings, close_signal, state.entry_amount or settings.lot_size,
            connection=connection,
        )
        if exec_result.success:
            state.has_position = False
            state.last_entry_signal = None
            state.entry_timestamp = None
            state.entry_price = None
            state.entry_amount = None
            state.entry_cost = None
            state.position_ticket = None
            state.trailing_extreme = None
        return CycleOutcome(
            f"MANUAL | {exec_result.message} | decision=CASHOUT",
            terminate=exec_result.success,
        )
    if command == "stop":
        return CycleOutcome("MANUAL | stop requested", terminate=True)
    return CycleOutcome(f"UNKNOWN | command={command} | valid=help,status,history,cashout,stop")


# ─── Main Bot Loop ───────────────────────────────────────────────────────────

def _print_splash() -> None:
    if not sys.stdout.isatty():
        return
    sys.stdout.write(ANSI_CLEAR_SCREEN)
    sys.stdout.flush()
    print()
    for line in _PROBOT_ART:
        print(_color_text("  " + line, ANSI_BOLD, ANSI_MAGENTA))
    print()
    print(_color_text("  PROBOT FX  ·  MetaTrader 5 Forex Bot  ·  type help to begin", ANSI_BOLD, ANSI_CYAN))
    print()


def run_bot(settings: Settings) -> int:
    """Main bot entry point."""
    connection = None

    try:
        state = load_state(settings.state_file)

        # Connect to MT5 if live trading
        if settings.execute_orders:
            from trader_app.mt5_connection import MT5Connection
            connection = MT5Connection(settings)
            connection.connect()
            acct = connection.account_info()
            state.last_total_equity = acct["equity"]
            state.peak_equity = acct["equity"]
            print(_color_text(
                f"Connected to MT5: {acct['server']} | "
                f"Balance: {acct['balance']:.2f} {acct['currency']} | "
                f"Leverage: 1:{acct['leverage']}",
                ANSI_BOLD, ANSI_GREEN,
            ))
        else:
            if state.last_total_equity is None:
                state.last_total_equity = 10_000.0
                state.peak_equity = 10_000.0

        _print_splash()
        mode = "live" if settings.execute_orders else "dry-run"
        print(_color_text(
            f"Starting PROBOT FX | symbol={settings.symbol} timeframe={settings.timeframe} "
            f"mode={mode} lots={settings.lot_size}",
            ANSI_BOLD, ANSI_MAGENTA,
        ))

        _start_input_thread()
        last_command_output = ""

        while True:
            # Handle user commands
            command = read_user_command()
            if command:
                cmd_outcome = handle_user_command(settings, state, command, connection)
                save_state(settings.state_file, state)
                last_command_output = cmd_outcome.message
                if cmd_outcome.terminate:
                    print(last_command_output)
                    break

            # Run cycle
            outcome = run_cycle(settings, state, connection=connection)
            save_state(settings.state_file, state)

            if outcome.snapshot is not None:
                decision = None
                if "decision=" in outcome.message:
                    decision = outcome.message.split("decision=")[1].split()[0].strip()
                record_trade_snapshot(
                    settings, state, outcome.snapshot,
                    decision=decision, outcome=outcome.message,
                )
                render_dashboard(
                    settings, state, outcome.snapshot,
                    outcome.message, last_command_output,
                )
            else:
                print(outcome.message)

            if outcome.terminate:
                break
            if settings.poll_seconds <= 0:
                break
            time.sleep(settings.poll_seconds)

    except KeyboardInterrupt:
        print("\nBot stopped by user.")
    finally:
        if connection:
            connection.disconnect()

    return 0
