"""Tests for strategy module."""
import numpy as np
import pandas as pd
import pytest

from trader_app.strategy import (
    compute_rsi,
    compute_atr,
    compute_macd,
    compute_bollinger_bands,
    compute_adx,
    compute_ema,
    compute_stochastic,
    compute_cci,
    compute_williams_r,
    compute_confluence_score,
    add_moving_averages,
    latest_signal,
    compute_atr_stops,
    compute_trailing_stop,
    compute_volatility_position_size,
    compute_price_position,
    has_volume_confirmation,
    get_active_session,
    is_session_active,
)


def _make_ohlcv(n: int = 200, trend: float = 0.0001, noise: float = 0.005) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    base = 1.1000
    closes = []
    for i in range(n):
        base += trend + np.random.normal(0, noise)
        closes.append(base)
    closes = np.array(closes)
    highs = closes + np.abs(np.random.normal(0, noise / 2, n))
    lows = closes - np.abs(np.random.normal(0, noise / 2, n))
    opens = closes + np.random.normal(0, noise / 3, n)
    volumes = np.random.randint(100, 10000, n).astype(float)
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="h"),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })


class TestRSI:
    def test_rsi_range(self):
        df = _make_ohlcv()
        rsi = compute_rsi(df["close"])
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_length(self):
        df = _make_ohlcv()
        rsi = compute_rsi(df["close"], period=14)
        assert len(rsi) == len(df)

    def test_rsi_trending_up(self):
        df = _make_ohlcv(trend=0.001)
        rsi = compute_rsi(df["close"])
        assert rsi.iloc[-1] > 50


class TestATR:
    def test_atr_positive(self):
        df = _make_ohlcv()
        atr = compute_atr(df)
        valid = atr.dropna()
        # First few bars may be zero before ATR has enough data
        assert (valid.iloc[14:] > 0).all()

    def test_atr_length(self):
        df = _make_ohlcv()
        atr = compute_atr(df)
        assert len(atr) == len(df)


class TestMACD:
    def test_macd_shape(self):
        df = _make_ohlcv()
        macd_line, signal_line, histogram = compute_macd(df["close"])
        assert len(macd_line) == len(df)
        assert len(signal_line) == len(df)
        assert len(histogram) == len(df)


class TestBollingerBands:
    def test_bb_ordering(self):
        df = _make_ohlcv()
        upper, middle, lower = compute_bollinger_bands(df["close"])
        valid = pd.DataFrame({"u": upper, "m": middle, "l": lower}).dropna()
        assert (valid["u"] >= valid["m"]).all()
        assert (valid["m"] >= valid["l"]).all()


class TestADX:
    def test_adx_positive(self):
        df = _make_ohlcv()
        adx = compute_adx(df)
        valid = adx.dropna()
        assert (valid >= 0).all()


class TestEMA:
    def test_ema_length(self):
        df = _make_ohlcv()
        ema = compute_ema(df["close"], 20)
        assert len(ema) == len(df)


class TestStochastic:
    def test_stochastic_range(self):
        df = _make_ohlcv()
        k, d = compute_stochastic(df)
        valid_k = k.dropna()
        assert (valid_k >= 0).all() and (valid_k <= 100).all()


class TestCCI:
    def test_cci_finite(self):
        df = _make_ohlcv()
        cci = compute_cci(df)
        valid = cci.dropna()
        assert np.isfinite(valid).all()


class TestWilliamsR:
    def test_williams_range(self):
        df = _make_ohlcv()
        wr = compute_williams_r(df)
        valid = wr.dropna()
        assert (valid >= -100).all() and (valid <= 0).all()


class TestMovingAverages:
    def test_ma_columns_added(self):
        df = _make_ohlcv()
        result = add_moving_averages(df, 20, 50)
        assert "ma_short" in result.columns
        assert "ma_long" in result.columns

    def test_latest_signal_returns_valid(self):
        df = _make_ohlcv(200, trend=0.001)
        analyzed = add_moving_averages(df, 20, 50)
        sig = latest_signal(analyzed)
        assert sig in ("BUY", "SELL", "HOLD")


class TestATRStops:
    def test_long_stops(self):
        sl, tp = compute_atr_stops(1.1000, 0.0050, 2.0, 3.0, is_short=False)
        assert sl < 1.1000
        assert tp > 1.1000

    def test_short_stops(self):
        sl, tp = compute_atr_stops(1.1000, 0.0050, 2.0, 3.0, is_short=True)
        assert sl > 1.1000
        assert tp < 1.1000


class TestTrailingStop:
    def test_long_trailing(self):
        ts = compute_trailing_stop(1.1100, 0.0050, 2.0, is_short=False)
        assert ts < 1.1100

    def test_short_trailing(self):
        ts = compute_trailing_stop(1.0900, 0.0050, 2.0, is_short=True)
        assert ts > 1.0900


class TestPositionSizing:
    def test_sizing_positive(self):
        lot = compute_volatility_position_size(
            equity=10000, price=1.1000, atr=0.005,
            risk_pct=0.01, pip_size=0.0001,
            min_lot=0.01, max_lot=10.0,
        )
        assert lot >= 0.01

    def test_sizing_min_lot(self):
        lot = compute_volatility_position_size(
            equity=100, price=1.1000, atr=0.05,
            risk_pct=0.001, pip_size=0.0001,
            min_lot=0.01, max_lot=10.0,
        )
        assert lot == 0.01


class TestConfluence:
    def test_confluence_returns_int(self):
        df = _make_ohlcv()
        score = compute_confluence_score(df, "BUY")
        assert isinstance(score, int)
        assert 0 <= score <= 10


class TestPricePosition:
    def test_price_position_range(self):
        df = _make_ohlcv()
        _, _, pos = compute_price_position(df)
        assert 0 <= pos <= 1 or pos is None


class TestVolumeConfirmation:
    def test_volume_returns_bool(self):
        df = _make_ohlcv()
        assert isinstance(has_volume_confirmation(df), bool)


class TestSessions:
    def test_london_session(self):
        sessions = get_active_session(9)
        assert "london" in sessions

    def test_newyork_session(self):
        sessions = get_active_session(15)
        assert "newyork" in sessions

    def test_tokyo_session(self):
        sessions = get_active_session(2)
        assert "tokyo" in sessions

    def test_sydney_session(self):
        sessions = get_active_session(22)
        assert "sydney" in sessions

    def test_is_session_active(self):
        assert is_session_active(9, ["london"]) is True
        assert is_session_active(2, ["london"]) is False
