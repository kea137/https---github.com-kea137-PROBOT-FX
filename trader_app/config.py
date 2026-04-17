from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FeeModel:
    """Forex fee/spread model."""
    spread_pips: float = 1.5        # typical EUR/USD spread
    commission_per_lot: float = 7.0  # USD per round-turn lot
    slippage_pips: float = 0.3      # estimated market impact
    swap_long: float = -0.5         # daily swap for long (pips)
    swap_short: float = -0.3        # daily swap for short (pips)

    def spread_cost(self, pip_value: float, lots: float) -> float:
        return self.spread_pips * pip_value * lots

    def commission_cost(self, lots: float) -> float:
        return self.commission_per_lot * lots

    def slippage_cost(self, pip_value: float, lots: float) -> float:
        return self.slippage_pips * pip_value * lots

    def total_entry_cost(self, pip_value: float, lots: float) -> float:
        return (
            self.spread_cost(pip_value, lots)
            + self.commission_cost(lots) / 2
            + self.slippage_cost(pip_value, lots)
        )

    def total_exit_cost(self, pip_value: float, lots: float) -> float:
        return (
            self.commission_cost(lots) / 2
            + self.slippage_cost(pip_value, lots)
        )


@dataclass
class Settings:
    # Connection
    mt5_path: Optional[str] = None
    login: Optional[int] = None
    password: Optional[str] = None
    server: Optional[str] = None

    # Market
    symbol: str = "EURUSD"
    timeframe: str = "1h"
    pip_size: float = 0.0001        # 0.0001 for most pairs, 0.01 for JPY
    pip_value: float = 10.0         # USD per pip per standard lot
    lot_size: float = 0.1           # trading lot size
    min_lot: float = 0.01
    max_lot: float = 10.0
    lot_step: float = 0.01

    # Strategy - Moving Averages
    short_window: int = 20
    long_window: int = 50

    # Execution
    execute_orders: bool = False
    poll_seconds: int = 60
    magic_number: int = 234000      # EA identifier

    # State & Logging
    state_file: str = "state/bot_state.json"
    record_file: Optional[str] = "logs/trades.csv"

    # Stop Loss / Take Profit (in pips)
    stop_loss_pips: float = 30.0
    take_profit_pips: float = 60.0

    # ATR-based stops
    use_atr_stops: bool = True
    atr_sl_multiplier: float = 3.0
    atr_tp_multiplier: float = 5.0
    atr_period: int = 14

    # Trailing stop
    use_trailing_stop: bool = True
    trail_atr_multiplier: float = 2.5

    # Position sizing
    use_atr_sizing: bool = True
    risk_per_trade: float = 0.01    # 1% of equity per trade
    max_position_pct: float = 0.05  # max 5% equity in one trade

    # Filters
    min_adx: float = 20.0
    rsi_filter: bool = True
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    # Confluence
    confluence_threshold: int = 4
    volume_confirmation: bool = True

    # Risk management
    max_drawdown: float = 0.10      # 10% max drawdown
    max_daily_loss: float = 0.03    # 3% max daily loss
    max_open_trades: int = 3
    loss_cooldown: int = 300        # seconds after loss
    min_hold_bars: int = 5

    # Session filter
    use_session_filter: bool = True
    active_sessions: list = field(default_factory=lambda: ["london", "newyork"])

    # Shorts
    allow_short: bool = True        # Forex: both directions natural

    # ML
    use_xgboost: bool = False

    # Timeframe
    max_hold: Optional[str] = None

    # Fee model
    fee_model: FeeModel = field(default_factory=FeeModel)

    # Multi-timeframe
    use_mtf_confirmation: bool = False
    htf_timeframe: str = "4h"       # higher timeframe for trend

    # Correlation filter
    use_correlation_filter: bool = False
    correlation_pairs: list = field(default_factory=lambda: ["GBPUSD", "USDJPY"])


DEFAULT_SETTINGS = Settings()


# Timeframe mapping: string -> MT5 constant value (numeric fallback for backtesting)
TIMEFRAME_MAP = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440, "1w": 10080, "1M": 43200,
}

TIMEFRAME_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800,
}


def pip_size_for_symbol(symbol: str) -> float:
    """Return pip size based on symbol name."""
    jpy_pairs = ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY"]
    symbol_upper = symbol.upper().replace("/", "").replace("_", "")
    for jpy in jpy_pairs:
        if jpy in symbol_upper:
            return 0.01
    return 0.0001


def pip_value_for_symbol(symbol: str, lot_size: float = 1.0) -> float:
    """Approximate pip value in USD for a standard lot."""
    pip_sz = pip_size_for_symbol(symbol)
    symbol_upper = symbol.upper().replace("/", "").replace("_", "")
    # For pairs where USD is quote currency: pip value = pip_size * lot_units
    # Standard lot = 100,000 units
    lot_units = 100_000 * lot_size
    if symbol_upper.endswith("USD"):
        return pip_sz * lot_units
    # Approximate for cross pairs
    return pip_sz * lot_units
