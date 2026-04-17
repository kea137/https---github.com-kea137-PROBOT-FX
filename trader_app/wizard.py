"""Interactive step-by-step setup wizard for PROBOT FX.

Launched automatically when ``python3 trader.py`` is called with no
arguments in an interactive terminal.  Returns a fully-populated
:class:`~trader_app.config.Settings` object that is passed directly to
:func:`~trader_app.bot.run_bot`.
"""
from __future__ import annotations

import getpass
import os
import select
import sys
import tty
import termios
from typing import Any, Callable

from trader_app.config import Settings

# ── ANSI palette ──────────────────────────────────────────────────────────────
_R   = "\033[0m"
_B   = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GRN = "\033[32m"
_YLW = "\033[33m"
_MAG = "\033[35m"
_CYN = "\033[36m"
_WHT = "\033[37m"
_CLR = "\033[2J\033[H"

# Cursor control
_HIDE_CURSOR = "\033[?25l"
_SHOW_CURSOR = "\033[?25h"
_UP1         = "\033[1A"
_CLEAR_LINE  = "\033[2K\r"

_W = 62  # inner box width


def _c(text: str, *codes: str) -> str:
    if not sys.stdout.isatty():
        return text
    return "".join(codes) + text + _R


def _clear() -> None:
    if sys.stdout.isatty():
        sys.stdout.write(_CLR)
        sys.stdout.flush()


# ── Box-drawing helpers ───────────────────────────────────────────────────────

def _box_top(title: str = "") -> None:
    if title:
        t = f"═ {title} "
        fill = "═" * (_W - len(t) + 1)
        print(_c("╔" + t + fill + "╗", _B, _CYN))
    else:
        print(_c("╔" + "═" * _W + "╗", _B, _CYN))


def _box_row(text: str = "", color: str = _WHT) -> None:
    raw = text[:_W - 1].ljust(_W - 1)
    print(_c("║ ", _CYN) + _c(raw, color) + _c("║", _CYN))


def _box_sep() -> None:
    print(_c("╠" + "═" * _W + "╣", _CYN))


def _box_bot() -> None:
    print(_c("╚" + "═" * _W + "╝", _B, _CYN))


# ── Splash ────────────────────────────────────────────────────────────────────

_ART = [
    "██████╗ ██████╗  ██████╗ ██████╗  ██████╗ ████████╗",
    "██╔══██╗██╔══██╗██╔═══██╗██╔══██╗██╔═══██╗╚══██╔══╝",
    "██████╔╝██████╔╝██║   ██║██████╔╝██║   ██║   ██║   ",
    "██╔═══╝ ██╔══██╗██║   ██║██╔══██╗██║   ██║   ██║   ",
    "██║     ██║  ██║╚██████╔╝██████╔╝╚██████╔╝   ██║   ",
    "╚═╝     ╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝    ╚═╝   ",
]


def _splash() -> None:
    _clear()
    print()
    for line in _ART:
        print(_c("  " + line, _B, _MAG))
    print()
    print(_c("  Forex Trading Bot  ·  MetaTrader 5", _B, _CYN))
    print(_c("  Interactive Setup Wizard  ·  Ctrl+C to abort at any time", _DIM, _CYN))
    print()


# ── Progress bar ──────────────────────────────────────────────────────────────

_TOTAL = 7


def _progress(step: int, label: str) -> None:
    bar_w = _W - 12
    filled = round((step / _TOTAL) * bar_w)
    bar = _c("━" * filled, _B, _GRN) + _c("╌" * (bar_w - filled), _DIM, _CYN)
    tag = _c(f" [{step}/{_TOTAL}]", _B, _YLW) + _c(f" {label}", _B, _WHT)
    print("  " + bar + tag)
    print()


# ── Raw keystroke reader ─────────────────────────────────────────────────────

def _read_key() -> str:
    """Read a single keypress from stdin in raw mode."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1).decode("utf-8", errors="replace")
        if ch == "\x03":
            return "ctrl_c"
        if ch == "\r" or ch == "\n":
            return "enter"
        if ch == "\x1b":
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                nxt = os.read(fd, 1).decode("utf-8", errors="replace")
                if nxt in ("[", "O"):
                    ready2, _, _ = select.select([fd], [], [], 0.05)
                    if ready2:
                        code = os.read(fd, 1).decode("utf-8", errors="replace")
                        if code == "A":
                            return "up"
                        if code == "B":
                            return "down"
                        if code == "C":
                            return "right"
                        if code == "D":
                            return "left"
                        if code.isdigit():
                            select.select([fd], [], [], 0.05)
                            try:
                                os.read(fd, 1)
                            except OSError:
                                pass
            return "escape"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ── Arrow-key menu ────────────────────────────────────────────────────────────

Option = tuple[str, str]  # (value, display label)


def _menu(options: list[Option], default: str = "") -> str:
    """Render an arrow-key navigable menu and return the chosen value."""
    n = len(options)
    cursor = 0
    for i, (val, _) in enumerate(options):
        if val == default:
            cursor = i
            break

    def _render(redraw: bool = False) -> None:
        if redraw:
            sys.stdout.write(_CLEAR_LINE + (_UP1 + _CLEAR_LINE) * n)
            sys.stdout.flush()

        lines: list[str] = []
        for i, (val, label) in enumerate(options):
            selected = i == cursor
            is_def   = val == default
            if selected:
                def_tag = _c("  ← default", _DIM, _YLW) if is_def else ""
                line = _c("  ❯ ", _B, _GRN) + _c(label, _B, _GRN) + def_tag
            else:
                def_tag = _c("  ← default", _DIM, _YLW) if is_def else ""
                line = "    " + _c(label, _WHT) + def_tag
            lines.append(line)

        hint = _c("  ↑↓ navigate  ·  Enter to select", _DIM, _CYN)
        lines.append(hint)

        sys.stdout.write("\n".join(lines))
        sys.stdout.flush()

    sys.stdout.write(_HIDE_CURSOR)
    sys.stdout.flush()
    try:
        _render(redraw=False)
        while True:
            key = _read_key()
            if key == "ctrl_c":
                raise KeyboardInterrupt
            elif key in ("up", "k"):
                cursor = (cursor - 1) % n
                _render(redraw=True)
            elif key in ("down", "j"):
                cursor = (cursor + 1) % n
                _render(redraw=True)
            elif key == "enter":
                sys.stdout.write("\n")
                chosen_val, chosen_label = options[cursor]
                print(
                    _c("  ✔ ", _B, _GRN)
                    + _c(chosen_label, _B, _WHT),
                    flush=True,
                )
                print()
                return chosen_val
    finally:
        sys.stdout.write(_SHOW_CURSOR)
        sys.stdout.flush()


# ── Input helper ──────────────────────────────────────────────────────────────

def _ask(
    prompt: str,
    options: list[Option] | None = None,
    default: str = "",
    secret: bool = False,
    validate: Callable[[str], Any] | None = None,
) -> str:
    """Render a prompt (arrow-key menu for options, text input otherwise)."""
    if options:
        print(_c(f"  {prompt}", _B, _WHT))
        print()
        return _menu(options, default=default)

    while True:
        hint = f" [{default}]" if default else ""
        sys.stdout.write(
            _c("  ❯ ", _B, _GRN)
            + _c(prompt + hint + ":  ", _WHT)
        )
        sys.stdout.flush()
        try:
            raw = getpass.getpass("") if secret else input()
        except (EOFError, KeyboardInterrupt):
            raise

        raw = raw.strip()

        if raw == "" and default:
            return default

        if validate is not None:
            try:
                validate(raw)
            except Exception as exc:
                print(_c(f"  {exc}", _RED))
                continue

        return raw


def _yn(prompt: str, default: bool) -> bool:
    return _ask(
        prompt,
        options=[("y", "Yes"), ("n", "No")],
        default="y" if default else "n",
    ) == "y"


# ── Step screens ──────────────────────────────────────────────────────────────

def _step1_broker() -> tuple[str, bool]:
    """Step 1 — Broker & Environment."""
    _clear()
    _progress(1, "Broker & Environment")
    _box_top("STEP 1 · Broker")
    _box_row("  Select your broker and trading environment.")
    _box_bot()
    print()

    broker = _ask(
        "Broker",
        options=[
            ("mt5",      "MetaTrader 5   (recommended — full integration)"),
            ("backtest", "Backtest only  (no broker needed, yfinance data)"),
        ],
        default="mt5",
    )

    print()

    if broker == "mt5":
        env_options = [
            ("demo",    "Demo account     (no real funds, recommended for testing)"),
            ("live",    "Live account     (real funds, real risk)"),
        ]
        env_default = "demo"
    else:
        env_options = [
            ("dry", "Dry-run  (simulate with historical data)"),
        ]
        env_default = "dry"

    env = _ask("Environment", options=env_options, default=env_default)
    execute = env == "live"
    return broker, execute


def _step2_market() -> tuple[str, str, int, int]:
    """Step 2 — Market & Timeframe."""
    _clear()
    _progress(2, "Market & Timeframe")
    _box_top("STEP 2 · Market")
    _box_row("  Which forex pair and candle timeframe should the bot trade?")
    _box_bot()
    print()

    symbol = _ask(
        "Symbol",
        options=[
            ("EURUSD", "EUR/USD   (most liquid forex pair)"),
            ("GBPUSD", "GBP/USD   (cable)"),
            ("USDJPY", "USD/JPY   (yen pair)"),
            ("AUDUSD", "AUD/USD   (aussie)"),
            ("USDCAD", "USD/CAD   (loonie)"),
            ("other",  "Custom symbol"),
        ],
        default="EURUSD",
    )
    if symbol == "other":
        symbol = _ask("Custom symbol (e.g. NZDUSD, EURGBP)", default="EURUSD")

    print()
    timeframe = _ask(
        "Timeframe",
        options=[
            ("1m",  "1 minute    (very noisy, high churn)"),
            ("5m",  "5 minutes"),
            ("15m", "15 minutes"),
            ("30m", "30 minutes"),
            ("1h",  "1 hour      (recommended)"),
            ("4h",  "4 hours     (fewer false signals)"),
            ("1d",  "1 day       (slow, big-picture trend only)"),
        ],
        default="1h",
    )

    _windows = {
        "1m": (5, 20), "5m": (10, 30), "15m": (14, 40),
        "30m": (14, 40), "1h": (20, 50), "4h": (20, 50),
        "1d": (10, 30),
    }
    short_w, long_w = _windows.get(timeframe, (20, 50))
    return symbol, timeframe, short_w, long_w


# ── Strategy presets ──────────────────────────────────────────────────────────

_PRESETS: dict[str, dict] = {
    "conservative": dict(
        confluence_threshold=4, min_adx=30.0,
        rsi_filter=True, volume_confirmation=True,
        use_atr_stops=True, atr_sl_multiplier=3.0, atr_tp_multiplier=5.0,
        use_trailing_stop=True, trail_atr_multiplier=2.5,
        use_atr_sizing=True, risk_per_trade=0.005,
        allow_short=True, loss_cooldown=300,
        max_drawdown=0.05, max_daily_loss=0.02,
        use_session_filter=True, min_hold_bars=5,
    ),
    "balanced": dict(
        confluence_threshold=3, min_adx=25.0,
        rsi_filter=True, volume_confirmation=True,
        use_atr_stops=True, atr_sl_multiplier=2.5, atr_tp_multiplier=4.0,
        use_trailing_stop=True, trail_atr_multiplier=2.0,
        use_atr_sizing=True, risk_per_trade=0.01,
        allow_short=True, loss_cooldown=180,
        max_drawdown=0.08, max_daily_loss=0.03,
        use_session_filter=True, min_hold_bars=3,
    ),
    "aggressive": dict(
        confluence_threshold=2, min_adx=20.0,
        rsi_filter=False, volume_confirmation=False,
        use_atr_stops=True, atr_sl_multiplier=2.0, atr_tp_multiplier=3.0,
        use_trailing_stop=False, trail_atr_multiplier=2.0,
        use_atr_sizing=True, risk_per_trade=0.02,
        allow_short=True, loss_cooldown=0,
        max_drawdown=0.15, max_daily_loss=0.0,
        use_session_filter=False, min_hold_bars=1,
    ),
}


def _step3_profile() -> dict:
    """Step 3 — Strategy Profile."""
    _clear()
    _progress(3, "Strategy Profile")
    _box_top("STEP 3 · Strategy Profile")
    _box_row("  Conservative → safer, slower, fewer trades.")
    _box_row("  Balanced     → moderate risk and frequency.")
    _box_row("  Aggressive   → minimal filters, shorts enabled.")
    _box_row("  Custom       → configure every option yourself.")
    _box_bot()
    print()

    choice = _ask(
        "Profile",
        options=[
            ("conservative", "Conservative"),
            ("balanced",     "Balanced"),
            ("aggressive",   "Aggressive"),
            ("custom",       "Custom"),
        ],
        default="conservative",
    )

    if choice != "custom":
        return dict(_PRESETS[choice])

    # ── Custom sub-wizard ─────────────────────────────────────────────────────
    print()
    print(_c("  Custom mode — press Enter to accept each default.\n", _YLW))

    def _int_validate(s: str) -> None:
        if int(s) < 0:
            raise ValueError("must be ≥ 0")

    def _float_validate(lo: float, hi: float) -> Callable[[str], None]:
        def v(s: str) -> None:
            f = float(s)
            if not (lo <= f <= hi):
                raise ValueError(f"must be {lo}–{hi}")
        return v

    ct = int(_ask("Confluence threshold (0=off, 3-4 recommended)", default="4",
                   validate=_int_validate))
    adx = float(_ask("Minimum ADX (0=off, 25 recommended)", default="25",
                      validate=_float_validate(0, 100)))
    rsi = _yn("RSI filter (block overbought BUY / oversold SELL entries)?", True)
    vol = _yn("Volume confirmation (apply -1 confluence penalty on low volume)?", True)

    atr_stops = _yn("ATR-based stops (replaces fixed SL/TP)?", True)

    sl_mult, tp_mult = 3.0, 5.0
    if atr_stops:
        sl_mult = float(_ask("ATR SL multiplier", default="3.0",
                              validate=_float_validate(0.1, 20)))
        tp_mult = float(_ask("ATR TP multiplier", default="5.0",
                              validate=_float_validate(0.1, 20)))

    trailing, trail_mult = False, 2.5
    if atr_stops:
        trailing = _yn("Trailing stop?", True)
        if trailing:
            trail_mult = float(_ask("Trailing stop ATR multiplier", default="2.5",
                                     validate=_float_validate(0.1, 20)))

    atr_sizing = _yn("ATR-based position sizing?", True)
    risk_pct = 0.01
    if atr_sizing:
        risk_pct = float(_ask("Risk fraction per trade (0.01 = 1%)", default="0.01",
                               validate=_float_validate(0.001, 0.5)))

    shorts = _yn("Allow short trades?", True)
    session = _yn("Session filter (trade only London/NY sessions)?", True)
    cd = int(_ask("Loss cooldown seconds (0=off)", default="300",
                   validate=_int_validate))
    max_dd = float(_ask("Max drawdown fraction to stop (0=off, 0.05=5%)", default="0.05",
                         validate=_float_validate(0, 1)))
    max_dl = float(_ask("Max daily loss fraction (0=off, 0.03=3%)", default="0.03",
                         validate=_float_validate(0, 1)))
    hold = int(_ask("Min hold bars before exit (0=off)", default="5",
                     validate=_int_validate))

    return dict(
        confluence_threshold=ct, min_adx=adx, rsi_filter=rsi,
        volume_confirmation=vol, use_atr_stops=atr_stops,
        atr_sl_multiplier=sl_mult, atr_tp_multiplier=tp_mult,
        use_trailing_stop=trailing, trail_atr_multiplier=trail_mult,
        use_atr_sizing=atr_sizing, risk_per_trade=risk_pct,
        allow_short=shorts, loss_cooldown=cd,
        max_drawdown=max_dd, max_daily_loss=max_dl,
        use_session_filter=session, min_hold_bars=hold,
    )


def _step4_execution(broker: str) -> tuple[bool, float, int]:
    """Step 4 — Execution mode, lot size, poll interval."""
    _clear()
    _progress(4, "Execution")
    _box_top("STEP 4 · Execution")
    _box_row("  How should the bot place trades?")
    _box_bot()
    print()

    if broker == "backtest":
        print(_c("  Backtest mode — no live orders will be placed.", _GRN))
        print()
        execute = False
    else:
        mode = _ask(
            "Execution mode",
            options=[
                ("dry",  "Dry-run  — simulate only, no real orders (safe)"),
                ("live", "Live     — place real market orders via MT5"),
            ],
            default="dry",
        )
        execute = mode == "live"

    print()

    def _pos_float(s: str) -> None:
        if float(s) <= 0:
            raise ValueError("must be > 0")

    def _non_neg_int(s: str) -> None:
        if int(s) < 0:
            raise ValueError("must be ≥ 0")

    lot = float(_ask(
        "Lot size (e.g. 0.01 micro, 0.1 mini, 1.0 standard)",
        default="0.1",
        validate=_pos_float,
    ))

    print()
    poll = int(_ask(
        "Poll interval in seconds (60 recommended; 0 = run once)",
        default="60",
        validate=_non_neg_int,
    ))

    return execute, lot, poll


def _step5_files() -> tuple[str, str | None]:
    """Step 5 — State file + optional record file."""
    _clear()
    _progress(5, "Files")
    _box_top("STEP 5 · State & Record Files")
    _box_row("  State file persists your open position across restarts.")
    _box_row("  Record file logs every cycle to CSV for review.")
    _box_bot()
    print()

    state = _ask("State file path", default="state/bot_state.json")
    state_file = state or "state/bot_state.json"

    print()
    rec = _ask(
        "Record file (CSV path, or Enter to skip)",
        default="logs/trades.csv",
    )
    record_file: str | None = rec if rec else None

    return state_file, record_file


def _step6_extras(broker: str, execute: bool) -> tuple[bool, int | None, str | None, str | None]:
    """Step 6 — XGBoost + MT5 credentials."""
    _clear()
    _progress(6, "ML Filter & MT5 Credentials")
    _box_top("STEP 6 · Extras")
    _box_row("  XGBoost adds an ML bias layer on top of the MA signal.")
    _box_row("  MT5 credentials are needed only for live trading.")
    _box_bot()
    print()

    use_xgb = _yn("Enable XGBoost ML filter?", False)
    print()

    login: int | None = None
    server: str | None = None
    password: str | None = None

    if broker == "mt5" and execute:
        _box_top("MT5 CONNECTION")
        _box_row("  Enter your MetaTrader 5 account details.", _WHT)
        _box_row("  Password can also be set via MT5_PASSWORD env var.", _DIM)
        _box_bot()
        print()

        def _int_or_empty(s: str) -> None:
            if s:
                int(s)

        login_str = _ask("MT5 Account Login", default="")
        if login_str:
            login = int(login_str)

        server = _ask("MT5 Server (e.g. MetaQuotes-Demo)", default="") or None

        env_pw = os.getenv("MT5_PASSWORD")
        if env_pw:
            print(_c("  Password found in environment (MT5_PASSWORD) — will be used.", _GRN))
            password = env_pw
        else:
            password = _ask("MT5 Password (hidden)", default="", secret=True) or None
    elif broker == "mt5":
        print(_c("  Dry-run mode — MT5 credentials optional.", _DIM, _CYN))
        print(_c("  Bot will use yfinance data for simulation.", _DIM, _CYN))
        print()

    return use_xgb, login, server, password


def _step7_summary(cfg: dict) -> bool:
    """Step 7 — Summary + launch confirmation."""
    _clear()
    _progress(7, "Summary & Launch")
    _box_top("CONFIGURATION SUMMARY")
    _box_sep()

    rows: list[tuple[str, str]] = [
        ("Broker",         cfg.get("broker", "mt5")),
        ("Environment",    "LIVE ⚠" if cfg.get("execute_orders") else "dry-run / demo"),
        ("Symbol",         cfg.get("symbol", "")),
        ("Timeframe",      cfg.get("timeframe", "")),
        ("MA windows",     f"short={cfg.get('short_window')}  long={cfg.get('long_window')}"),
        ("Lot size",       str(cfg.get("lot_size", ""))),
        ("Poll seconds",   str(cfg.get("poll_seconds", ""))),
        ("Strategy",       _describe_profile(cfg)),
        ("Confluence",     str(cfg.get("confluence_threshold", 0))),
        ("ADX filter",     str(cfg.get("min_adx", 0))),
        ("RSI filter",     "yes" if cfg.get("rsi_filter") else "no"),
        ("Volume penalty", "yes" if cfg.get("volume_confirmation") else "no"),
        ("ATR stops",      "yes" if cfg.get("use_atr_stops") else "no"),
        ("Trailing stop",  "yes" if cfg.get("use_trailing_stop") else "no"),
        ("ATR sizing",     "yes" if cfg.get("use_atr_sizing") else "no"),
        ("Session filter", "yes" if cfg.get("use_session_filter") else "no"),
        ("Shorts",         "yes" if cfg.get("allow_short") else "no"),
        ("XGBoost ML",     "yes" if cfg.get("use_xgboost") else "no"),
        ("Max drawdown",   f"{cfg.get('max_drawdown', 0)*100:.1f}%"),
        ("Max daily loss",  f"{cfg.get('max_daily_loss', 0)*100:.1f}%"),
        ("Min hold bars",  str(cfg.get("min_hold_bars", 0))),
        ("State file",     cfg.get("state_file", "")),
        ("Record file",    cfg.get("record_file") or "(none)"),
    ]

    for label, value in rows:
        line = f"  {label:<18} {value}"
        _box_row(line)

    _box_sep()
    if cfg.get("execute_orders"):
        _box_row("  ⚠  LIVE MODE — real orders will be placed via MT5", _RED)
    else:
        _box_row("  DRY-RUN — no real orders will be placed", _GRN)
    _box_bot()
    print()

    return _ask(
        "Launch PROBOT FX",
        options=[
            ("y", "Yes — start the bot now"),
            ("n", "No  — abort"),
        ],
        default="y",
    ) == "y"


def _describe_profile(cfg: dict) -> str:
    ct  = cfg.get("confluence_threshold", 0)
    adx = cfg.get("min_adx", 0)
    if ct >= 4 and adx >= 30:
        return "conservative"
    if ct >= 3 and adx >= 25:
        return "balanced"
    return "aggressive"


# ── Public entry point ────────────────────────────────────────────────────────

def run_wizard() -> Settings | None:
    """Run the interactive setup wizard and return a :class:`Settings` object.

    Returns ``None`` if the user aborts or if stdin/stdout are not a TTY.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None

    try:
        _splash()
        input(_c("  Press Enter to begin  ·  Ctrl+C to abort", _B, _YLW))
        print()

        broker, execute               = _step1_broker()
        symbol, tf, sw, lw            = _step2_market()
        profile                       = _step3_profile()
        execute_final, lot, poll      = _step4_execution(broker)
        # Step 1 sets intent; step 4 can override for MT5
        if broker == "mt5":
            execute = execute_final
        state_file, record_file       = _step5_files()
        use_xgb, login, server, pw    = _step6_extras(broker, execute)

        cfg: dict = dict(
            broker=broker,
            login=login,
            password=pw,
            server=server,
            symbol=symbol,
            timeframe=tf,
            short_window=sw,
            long_window=lw,
            lot_size=lot,
            execute_orders=execute,
            poll_seconds=poll,
            state_file=state_file,
            record_file=record_file,
            use_xgboost=use_xgb,
            **profile,
        )

        if not _step7_summary(cfg):
            print(_c("\n  Aborted.\n", _YLW))
            return None

        print()
        print(_c("  Launching PROBOT FX…\n", _B, _GRN))

        # Build Settings, only pass fields it accepts
        settings_kwargs = {k: v for k, v in cfg.items()
                          if k not in ("broker",) and v is not None}
        return Settings(**settings_kwargs)

    except KeyboardInterrupt:
        print(_c("\n\n  Wizard aborted.\n", _YLW))
        return None
