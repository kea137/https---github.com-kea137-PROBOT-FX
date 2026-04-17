"""MetaTrader 5 connection management and data fetching."""
from __future__ import annotations

import time
from typing import Any, Optional

import pandas as pd
import numpy as np

# MT5 may not be available (e.g. macOS, backtesting-only mode)
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

from trader_app.config import Settings, TIMEFRAME_MAP, TIMEFRAME_SECONDS


# ─── MT5 Timeframe resolver ──────────────────────────────────────────────────

def get_mt5_timeframe(timeframe_str: str) -> Any:
    """Convert string timeframe to MT5 constant."""
    if not MT5_AVAILABLE:
        return TIMEFRAME_MAP.get(timeframe_str, 60)

    mt5_map = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
        "1w": mt5.TIMEFRAME_W1,
        "1M": mt5.TIMEFRAME_MN1,
    }
    return mt5_map.get(timeframe_str, mt5.TIMEFRAME_H1)


# ─── Connection ──────────────────────────────────────────────────────────────

class MT5Connection:
    """Manages MetaTrader 5 terminal connection."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._connected = False

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            raise RuntimeError(
                "MetaTrader5 package not available. "
                "Install it on Windows: pip install MetaTrader5"
            )

        init_kwargs: dict[str, Any] = {}
        if self.settings.mt5_path:
            init_kwargs["path"] = self.settings.mt5_path
        if self.settings.login:
            init_kwargs["login"] = self.settings.login
        if self.settings.password:
            init_kwargs["password"] = self.settings.password
        if self.settings.server:
            init_kwargs["server"] = self.settings.server

        if not mt5.initialize(**init_kwargs):
            error = mt5.last_error()
            raise ConnectionError(f"MT5 initialization failed: {error}")

        self._connected = True
        return True

    def disconnect(self) -> None:
        if MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def account_info(self) -> dict:
        if not self._connected:
            raise RuntimeError("Not connected to MT5")
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("Failed to get account info")
        return {
            "login": info.login,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "leverage": info.leverage,
            "profit": info.profit,
            "currency": info.currency,
            "server": info.server,
            "name": info.name,
        }

    def symbol_info(self, symbol: str) -> dict:
        if not self._connected:
            raise RuntimeError("Not connected to MT5")
        info = mt5.symbol_info(symbol)
        if info is None:
            # Try to enable the symbol
            mt5.symbol_select(symbol, True)
            info = mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"Symbol {symbol} not found in MT5")
        return {
            "symbol": info.name,
            "bid": info.bid,
            "ask": info.ask,
            "spread": info.spread,
            "digits": info.digits,
            "point": info.point,
            "trade_tick_size": info.trade_tick_size,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "swap_long": info.swap_long,
            "swap_short": info.swap_short,
        }


# ─── Data Fetching ───────────────────────────────────────────────────────────

def fetch_ohlcv_mt5(
    symbol: str,
    timeframe: str,
    count: int = 500,
) -> pd.DataFrame:
    """Fetch OHLCV candles from MT5 terminal."""
    if not MT5_AVAILABLE:
        raise RuntimeError("MT5 not available")

    tf = get_mt5_timeframe(timeframe)
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)

    if rates is None or len(rates) == 0:
        raise ValueError(f"No data returned for {symbol} {timeframe}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"tick_volume": "volume"})
    df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    return df


def fetch_tick_data_mt5(symbol: str, count: int = 100) -> dict:
    """Fetch recent ticks to simulate order book depth."""
    if not MT5_AVAILABLE:
        return {"bids": 0.0, "asks": 0.0, "bid_price": None, "ask_price": None}

    ticks = mt5.copy_ticks_from_pos(symbol, 0, count, mt5.COPY_TICKS_ALL)
    if ticks is None or len(ticks) == 0:
        return {"bids": 0.0, "asks": 0.0, "bid_price": None, "ask_price": None}

    df = pd.DataFrame(ticks)
    # Approximate bid/ask pressure from tick flags
    bid_ticks = len(df[df["flags"] & 2 > 0]) if "flags" in df.columns else len(df) // 2
    ask_ticks = len(df[df["flags"] & 4 > 0]) if "flags" in df.columns else len(df) // 2

    return {
        "bids": float(bid_ticks),
        "asks": float(ask_ticks),
        "bid_price": float(df["bid"].iloc[-1]) if "bid" in df.columns else None,
        "ask_price": float(df["ask"].iloc[-1]) if "ask" in df.columns else None,
    }


def fetch_ohlcv_yfinance(
    symbol: str,
    timeframe: str,
    days: int = 365,
) -> pd.DataFrame:
    """Fetch OHLCV data from yfinance (for backtesting without MT5)."""
    import yfinance as yf

    # Convert forex symbol to yfinance format
    yf_symbol = _to_yfinance_symbol(symbol)

    # Map timeframe to yfinance interval
    yf_interval_map = {
        "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
        "1h": "1h", "4h": "1h", "1d": "1d", "1w": "1wk",
    }
    interval = yf_interval_map.get(timeframe, "1h")

    # yfinance limits: 1m=7d, 5m/15m/30m=60d, 1h=730d, 1d=unlimited
    period_map = {
        "1m": "7d", "5m": "60d", "15m": "60d", "30m": "60d",
        "1h": f"{min(days, 729)}d", "4h": f"{min(days, 729)}d",
        "1d": f"{min(days, 3650)}d", "1w": f"{min(days, 3650)}d",
    }
    period = period_map.get(timeframe, f"{min(days, 729)}d")

    ticker = yf.Ticker(yf_symbol)
    df = ticker.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data from yfinance for {yf_symbol}")

    df = df.reset_index()
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "time"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "time"})

    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })

    df["time"] = pd.to_datetime(df["time"], utc=True)

    # For 4h: resample from 1h
    if timeframe == "4h" and interval == "1h":
        df = df.set_index("time")
        resampled = df.resample("4h").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna()
        df = resampled.reset_index()

    df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    df = df.dropna().reset_index(drop=True)

    # Ensure volume is not zero everywhere (forex via yfinance often has 0 volume)
    if df["volume"].sum() == 0:
        # Generate synthetic volume using price range as proxy
        df["volume"] = ((df["high"] - df["low"]) / df["close"] * 1_000_000).clip(lower=1)

    return df


def _to_yfinance_symbol(symbol: str) -> str:
    """Convert forex pair name to yfinance format."""
    clean = symbol.upper().replace("/", "").replace("_", "").replace(" ", "")
    # yfinance forex format: EURUSD=X
    if len(clean) == 6 and clean.isalpha():
        return f"{clean}=X"
    return clean


def fetch_equity_mt5() -> float | None:
    """Get current account equity from MT5."""
    if not MT5_AVAILABLE:
        return None
    info = mt5.account_info()
    if info is None:
        return None
    return float(info.equity)


def fetch_balance_mt5() -> float | None:
    """Get current account balance from MT5."""
    if not MT5_AVAILABLE:
        return None
    info = mt5.account_info()
    if info is None:
        return None
    return float(info.balance)


# ─── Order Execution ─────────────────────────────────────────────────────────

def place_order_mt5(
    symbol: str,
    order_type: str,  # "BUY" or "SELL"
    lots: float,
    sl_price: float | None = None,
    tp_price: float | None = None,
    magic: int = 234000,
    comment: str = "PROBOT",
) -> dict:
    """Place a market order via MT5."""
    if not MT5_AVAILABLE:
        raise RuntimeError("MT5 not available")

    sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        mt5.symbol_select(symbol, True)
        sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        return {"success": False, "message": f"Symbol {symbol} not found"}

    point = sym_info.point
    price = sym_info.ask if order_type == "BUY" else sym_info.bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": mt5.ORDER_TYPE_BUY if order_type == "BUY" else mt5.ORDER_TYPE_SELL,
        "price": price,
        "deviation": 20,
        "magic": magic,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    if sl_price is not None:
        request["sl"] = round(sl_price, sym_info.digits)
    if tp_price is not None:
        request["tp"] = round(tp_price, sym_info.digits)

    result = mt5.order_send(request)
    if result is None:
        return {"success": False, "message": f"Order send returned None: {mt5.last_error()}"}
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"success": False, "message": f"Order failed: {result.comment} (code={result.retcode})"}

    return {
        "success": True,
        "message": f"Order executed: {order_type} {lots} {symbol}",
        "order_id": result.order,
        "price": result.price,
        "volume": result.volume,
    }


def close_position_mt5(
    position_ticket: int,
    symbol: str,
    lots: float,
    position_type: int,
    magic: int = 234000,
) -> dict:
    """Close an open MT5 position."""
    if not MT5_AVAILABLE:
        raise RuntimeError("MT5 not available")

    sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        return {"success": False, "message": f"Symbol {symbol} not found"}

    # To close: reverse the position type
    if position_type == 0:  # POSITION_TYPE_BUY -> close with SELL
        close_type = mt5.ORDER_TYPE_SELL
        price = sym_info.bid
    else:  # POSITION_TYPE_SELL -> close with BUY
        close_type = mt5.ORDER_TYPE_BUY
        price = sym_info.ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": close_type,
        "position": position_ticket,
        "price": price,
        "deviation": 20,
        "magic": magic,
        "comment": "PROBOT_CLOSE",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result is None:
        return {"success": False, "message": f"Close failed: {mt5.last_error()}"}
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"success": False, "message": f"Close failed: {result.comment} (code={result.retcode})"}

    return {
        "success": True,
        "message": f"Position {position_ticket} closed",
        "price": result.price,
        "volume": result.volume,
    }


def get_open_positions_mt5(symbol: str | None = None, magic: int | None = None) -> list[dict]:
    """Get all open positions, optionally filtered by symbol and magic number."""
    if not MT5_AVAILABLE:
        return []

    if symbol:
        positions = mt5.positions_get(symbol=symbol)
    else:
        positions = mt5.positions_get()

    if positions is None:
        return []

    result = []
    for pos in positions:
        if magic is not None and pos.magic != magic:
            continue
        result.append({
            "ticket": pos.ticket,
            "symbol": pos.symbol,
            "type": pos.type,  # 0=BUY, 1=SELL
            "volume": pos.volume,
            "price_open": pos.price_open,
            "price_current": pos.price_current,
            "sl": pos.sl,
            "tp": pos.tp,
            "profit": pos.profit,
            "swap": pos.swap,
            "time": pos.time,
            "magic": pos.magic,
            "comment": pos.comment,
        })

    return result
