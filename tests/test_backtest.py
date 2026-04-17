"""Tests for backtest module."""
import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig, run_backtest, analyze, _build_snapshot, _should_enter, _precompute_indicators
from trader_app.config import FeeModel


def _make_trending_data(n: int = 500, trend: float = 0.0002) -> pd.DataFrame:
    """Generate trending OHLCV data suitable for backtesting."""
    np.random.seed(42)
    base = 1.1000
    rows = []
    for i in range(n):
        # Alternating trends to create crossover signals
        cycle = (i // 100) % 2
        direction = trend if cycle == 0 else -trend
        base += direction + np.random.normal(0, 0.002)
        high = base + abs(np.random.normal(0, 0.001))
        low = base - abs(np.random.normal(0, 0.001))
        op = base + np.random.normal(0, 0.0005)
        vol = float(np.random.randint(100, 10000))
        rows.append({
            "time": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i),
            "open": op,
            "high": high,
            "low": low,
            "close": base,
            "volume": vol,
        })
    return pd.DataFrame(rows)


class TestBacktestConfig:
    def test_defaults(self):
        cfg = BacktestConfig()
        assert cfg.symbol == "EURUSD"
        assert cfg.initial_equity == 10_000.0
        assert cfg.fee_model.spread_pips == 1.5

    def test_custom_fees(self):
        fees = FeeModel(spread_pips=0.5, commission_per_lot=3.0)
        cfg = BacktestConfig(fee_model=fees)
        assert cfg.fee_model.spread_pips == 0.5
        assert cfg.fee_model.commission_per_lot == 3.0


class TestRunBacktest:
    def test_produces_trades(self):
        df = _make_trending_data(500)
        cfg = BacktestConfig(
            short_window=10,
            long_window=30,
            confluence_threshold=0,  # no gate for basic test
            min_adx=0,               # no ADX filter
            rsi_filter=False,
            volume_confirmation=False,
            use_session_filter=False,
            use_atr_stops=True,
            use_trailing_stop=True,
            min_hold_bars=2,
        )
        trades, eq_df = run_backtest(cfg, df)
        assert len(trades) > 0, "Backtest should produce at least one trade"
        assert len(eq_df) > 0

    def test_equity_curve_not_empty(self):
        df = _make_trending_data(500)
        cfg = BacktestConfig(
            short_window=10,
            long_window=30,
            confluence_threshold=0,
            min_adx=0,
            rsi_filter=False,
            volume_confirmation=False,
            use_session_filter=False,
        )
        _, eq_df = run_backtest(cfg, df)
        assert "equity" in eq_df.columns
        assert "time" in eq_df.columns

    def test_trade_fields_populated(self):
        df = _make_trending_data(500)
        cfg = BacktestConfig(
            short_window=10,
            long_window=30,
            confluence_threshold=0,
            min_adx=0,
            rsi_filter=False,
            volume_confirmation=False,
            use_session_filter=False,
        )
        trades, _ = run_backtest(cfg, df)
        if trades:
            t = trades[0]
            assert t.side in ("BUY", "SELL")
            assert t.entry_price > 0
            assert t.exit_price > 0
            assert t.amount > 0
            assert t.hold_bars > 0
            assert t.exit_reason != ""


class TestAnalyze:
    def test_metrics_keys(self):
        df = _make_trending_data(500)
        cfg = BacktestConfig(
            short_window=10,
            long_window=30,
            confluence_threshold=0,
            min_adx=0,
            rsi_filter=False,
            volume_confirmation=False,
            use_session_filter=False,
        )
        trades, eq_df = run_backtest(cfg, df)
        if not trades:
            pytest.skip("No trades in this run")
        metrics = analyze(trades, eq_df, cfg)
        required = [
            "total_trades", "win_rate_pct", "total_net_pnl",
            "profit_factor", "max_drawdown_pct", "sharpe_ratio",
            "roi_pct", "final_equity", "exit_reasons",
        ]
        for key in required:
            assert key in metrics, f"Missing metric: {key}"

    def test_no_trades_error(self):
        cfg = BacktestConfig()
        eq_df = pd.DataFrame(columns=["time", "equity", "close"])
        metrics = analyze([], eq_df, cfg)
        assert "error" in metrics

    def test_win_rate_range(self):
        df = _make_trending_data(500)
        cfg = BacktestConfig(
            short_window=10,
            long_window=30,
            confluence_threshold=0,
            min_adx=0,
            rsi_filter=False,
            volume_confirmation=False,
            use_session_filter=False,
        )
        trades, eq_df = run_backtest(cfg, df)
        if not trades:
            pytest.skip("No trades")
        metrics = analyze(trades, eq_df, cfg)
        assert 0 <= metrics["win_rate_pct"] <= 100


class TestBuildSnapshot:
    def test_returns_none_early_bars(self):
        df = _make_trending_data(100)
        cfg = BacktestConfig(short_window=20, long_window=50)
        precomp = _precompute_indicators(df, cfg)
        snap = _build_snapshot(precomp, 10, cfg)
        assert snap is None

    def test_returns_snapshot(self):
        df = _make_trending_data(200)
        cfg = BacktestConfig(short_window=10, long_window=30)
        precomp = _precompute_indicators(df, cfg)
        snap = _build_snapshot(precomp, 150, cfg)
        assert snap is not None
        assert snap.signal in ("BUY", "SELL", "HOLD")
        assert snap.latest_close > 0


class TestShouldEnter:
    def test_no_entry_on_hold(self):
        from backtest import SimSnapshot
        snap = SimSnapshot(
            signal="HOLD",
            latest_close=1.1, long_ma=1.1,
            price_position=0.5, momentum=0.001,
            long_ma_slope=0.0001, macd_histogram=0.001,
            confluence_score=5, volume_confirmed=True,
            rsi=50, adx=30,
        )
        cfg = BacktestConfig()
        enter, _ = _should_enter(snap, cfg)
        assert enter is False

    def test_entry_on_strong_buy(self):
        from backtest import SimSnapshot
        snap = SimSnapshot(
            signal="BUY",
            latest_close=1.1, long_ma=1.09,
            price_position=0.5, momentum=0.001,
            long_ma_slope=0.0001, macd_histogram=0.001,
            confluence_score=5, volume_confirmed=True,
            rsi=55, adx=30, session="london",
        )
        cfg = BacktestConfig(confluence_threshold=3, use_session_filter=True)
        enter, _ = _should_enter(snap, cfg)
        assert enter is True
