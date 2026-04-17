"""CLI argument handling for PROBOT FX."""
from __future__ import annotations

import argparse
import os
import sys

from trader_app.config import DEFAULT_SETTINGS, Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PROBOT FX — MetaTrader 5 Forex Trading Bot"
    )

    # Connection
    parser.add_argument("--mt5-path", default=None, help="Path to MetaTrader 5 terminal")
    parser.add_argument("--login", type=int, default=None, help="MT5 account login")
    parser.add_argument("--server", default=None, help="MT5 server name")

    # Market
    parser.add_argument("--symbol", default=DEFAULT_SETTINGS.symbol)
    parser.add_argument("--timeframe", default=DEFAULT_SETTINGS.timeframe)

    # Strategy
    parser.add_argument("--short-window", type=int, default=DEFAULT_SETTINGS.short_window)
    parser.add_argument("--long-window", type=int, default=DEFAULT_SETTINGS.long_window)

    # Execution
    parser.add_argument("--lot-size", type=float, default=DEFAULT_SETTINGS.lot_size)
    parser.add_argument("--poll-seconds", type=int, default=DEFAULT_SETTINGS.poll_seconds)
    parser.add_argument("--magic-number", type=int, default=DEFAULT_SETTINGS.magic_number)
    parser.add_argument("--execute", action="store_true", help="Place live orders via MT5")

    # State & Logging
    parser.add_argument("--state-file", default=DEFAULT_SETTINGS.state_file)
    parser.add_argument("--record-file", default=DEFAULT_SETTINGS.record_file)

    # Stop Loss / Take Profit
    parser.add_argument("--stop-loss-pips", type=float, default=DEFAULT_SETTINGS.stop_loss_pips)
    parser.add_argument("--take-profit-pips", type=float, default=DEFAULT_SETTINGS.take_profit_pips)

    # ATR stops
    parser.add_argument("--use-atr-stops", action="store_true", default=True)
    parser.add_argument("--no-atr-stops", action="store_true")
    parser.add_argument("--atr-sl-multiplier", type=float, default=DEFAULT_SETTINGS.atr_sl_multiplier)
    parser.add_argument("--atr-tp-multiplier", type=float, default=DEFAULT_SETTINGS.atr_tp_multiplier)

    # Trailing stop
    parser.add_argument("--use-trailing-stop", action="store_true", default=True)
    parser.add_argument("--no-trailing-stop", action="store_true")
    parser.add_argument("--trail-atr-multiplier", type=float, default=DEFAULT_SETTINGS.trail_atr_multiplier)

    # Position sizing
    parser.add_argument("--use-atr-sizing", action="store_true", default=True)
    parser.add_argument("--no-atr-sizing", action="store_true")
    parser.add_argument("--risk-per-trade", type=float, default=DEFAULT_SETTINGS.risk_per_trade)

    # Filters
    parser.add_argument("--min-adx", type=float, default=DEFAULT_SETTINGS.min_adx)
    parser.add_argument("--rsi-filter", action="store_true", default=True)
    parser.add_argument("--no-rsi-filter", action="store_true")

    # Confluence
    parser.add_argument("--confluence-threshold", type=int, default=DEFAULT_SETTINGS.confluence_threshold)
    parser.add_argument("--volume-confirmation", action="store_true", default=True)
    parser.add_argument("--no-volume-confirmation", action="store_true")

    # Risk management
    parser.add_argument("--max-drawdown", type=float, default=DEFAULT_SETTINGS.max_drawdown)
    parser.add_argument("--max-daily-loss", type=float, default=DEFAULT_SETTINGS.max_daily_loss)
    parser.add_argument("--loss-cooldown", type=int, default=DEFAULT_SETTINGS.loss_cooldown)
    parser.add_argument("--max-hold", default=DEFAULT_SETTINGS.max_hold)

    # Shorts
    parser.add_argument("--allow-short", action="store_true", default=True)
    parser.add_argument("--no-short", action="store_true")

    # ML
    parser.add_argument("--use-xgboost", action="store_true")

    # Session filter
    parser.add_argument("--use-session-filter", action="store_true", default=True)
    parser.add_argument("--no-session-filter", action="store_true")

    # Multi-timeframe
    parser.add_argument("--use-mtf", action="store_true", default=True)
    parser.add_argument("--no-mtf", action="store_true")
    parser.add_argument("--htf-timeframe", default=DEFAULT_SETTINGS.htf_timeframe)

    return parser


def parse_settings() -> Settings:
    args = build_parser().parse_args()

    password = os.getenv("MT5_PASSWORD")

    return Settings(
        mt5_path=args.mt5_path,
        login=args.login,
        password=password,
        server=args.server,
        symbol=args.symbol,
        timeframe=args.timeframe,
        short_window=args.short_window,
        long_window=args.long_window,
        lot_size=args.lot_size,
        execute_orders=args.execute,
        poll_seconds=args.poll_seconds,
        magic_number=args.magic_number,
        state_file=args.state_file,
        record_file=args.record_file,
        stop_loss_pips=args.stop_loss_pips,
        take_profit_pips=args.take_profit_pips,
        use_atr_stops=not args.no_atr_stops,
        atr_sl_multiplier=args.atr_sl_multiplier,
        atr_tp_multiplier=args.atr_tp_multiplier,
        use_trailing_stop=not args.no_trailing_stop,
        trail_atr_multiplier=args.trail_atr_multiplier,
        use_atr_sizing=not args.no_atr_sizing,
        risk_per_trade=args.risk_per_trade,
        min_adx=args.min_adx,
        rsi_filter=not args.no_rsi_filter,
        confluence_threshold=args.confluence_threshold,
        volume_confirmation=not args.no_volume_confirmation,
        max_drawdown=args.max_drawdown,
        max_daily_loss=args.max_daily_loss,
        loss_cooldown=args.loss_cooldown,
        max_hold=args.max_hold,
        allow_short=not args.no_short,
        use_xgboost=args.use_xgboost,
        use_session_filter=not args.no_session_filter,
        use_mtf_confirmation=not args.no_mtf,
        htf_timeframe=args.htf_timeframe,
    )


def main() -> int:
    from trader_app.bot import run_bot

    # When called with no arguments in an interactive terminal, launch the
    # step-by-step setup wizard instead of argparse.
    if len(sys.argv) == 1 and sys.stdin.isatty() and sys.stdout.isatty():
        from trader_app.wizard import run_wizard
        settings = run_wizard()
        if settings is None:
            return 0
        return run_bot(settings)

    settings = parse_settings()
    return run_bot(settings)
