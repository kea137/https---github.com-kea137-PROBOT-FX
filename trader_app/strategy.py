"""Technical indicators and signal generation for forex trading."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception:
    xgb = None

ml_bias_preference = {"BUY": 0.0, "SELL": 0.0}

FEATURE_COLUMNS = [
    "ma_short", "ma_long", "ma_ratio",
    "momentum", "volatility", "price_change",
    "recent_low", "recent_high", "position_in_range",
    "volume_change", "volume_ratio",
    "rsi", "atr", "bb_position", "ema_cross",
    "adx", "vwap_distance", "macd_histogram",
    "stoch_k", "stoch_d", "cci", "williams_r",
    "ichimoku_signal", "pivot_distance",
]


# ─── Core Technical Indicators ───────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (0-100)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def compute_atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high = frame["high"] if "high" in frame.columns else frame["close"]
    low = frame["low"] if "low" in frame.columns else frame["close"]
    close = frame["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=period, min_periods=period).mean()
    return atr.fillna(0.0)


def compute_bollinger_bands(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (upper, middle, lower) Bollinger Bands."""
    middle = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def compute_vwap(frame: pd.DataFrame) -> pd.Series:
    """Cumulative VWAP using typical price."""
    typical = (
        frame.get("high", frame["close"])
        + frame.get("low", frame["close"])
        + frame["close"]
    ) / 3
    vol = frame["volume"] if "volume" in frame.columns else pd.Series(1.0, index=frame.index)
    cum_tp_vol = (typical * vol).cumsum()
    cum_vol = vol.cumsum().replace(0, np.nan)
    return (cum_tp_vol / cum_vol).fillna(typical)


def compute_adx(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX trend-strength indicator (0-100)."""
    high = frame["high"] if "high" in frame.columns else frame["close"]
    low = frame["low"] if "low" in frame.columns else frame["close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=frame.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=frame.index,
    )
    atr = compute_atr(frame, period)
    safe_atr = atr.replace(0, np.nan)

    plus_di = 100 * plus_dm.ewm(span=period, min_periods=period).mean() / safe_atr
    minus_di = 100 * minus_dm.ewm(span=period, min_periods=period).mean() / safe_atr
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(span=period, min_periods=period).mean()
    return adx.fillna(0.0)


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, min_periods=span).mean()


def compute_macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    ema_fast = series.ewm(span=fast, min_periods=fast).mean()
    ema_slow = series.ewm(span=slow, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, min_periods=signal_period).mean()
    histogram = macd_line - signal_line
    return macd_line.fillna(0.0), signal_line.fillna(0.0), histogram.fillna(0.0)


def compute_stochastic(
    frame: pd.DataFrame, k_period: int = 14, d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic Oscillator (%K, %D)."""
    high = frame["high"] if "high" in frame.columns else frame["close"]
    low = frame["low"] if "low" in frame.columns else frame["close"]
    close = frame["close"]

    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    denom = (highest_high - lowest_low).replace(0, np.nan)
    stoch_k = 100 * (close - lowest_low) / denom
    stoch_k = stoch_k.fillna(50.0)
    stoch_d = stoch_k.rolling(d_period).mean().fillna(50.0)
    return stoch_k, stoch_d


def compute_cci(frame: pd.DataFrame, period: int = 20) -> pd.Series:
    """Commodity Channel Index."""
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3
    sma = typical.rolling(period).mean()
    mad = typical.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (typical - sma) / (0.015 * mad.replace(0, np.nan))
    return cci.fillna(0.0)


def compute_williams_r(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R (-100 to 0)."""
    high = frame["high"] if "high" in frame.columns else frame["close"]
    low = frame["low"] if "low" in frame.columns else frame["close"]
    close = frame["close"]
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    denom = (highest - lowest).replace(0, np.nan)
    wr = -100 * (highest - close) / denom
    return wr.fillna(-50.0)


def compute_ichimoku(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Ichimoku Cloud components."""
    high = frame["high"] if "high" in frame.columns else frame["close"]
    low = frame["low"] if "low" in frame.columns else frame["close"]
    close = frame["close"]

    # Tenkan-sen (Conversion Line) - 9 period
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    # Kijun-sen (Base Line) - 26 period
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    # Senkou Span A (Leading Span A)
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    # Senkou Span B (Leading Span B)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    # Chikou Span (Lagging Span)
    chikou = close.shift(-26)

    return {
        "tenkan": tenkan.fillna(close),
        "kijun": kijun.fillna(close),
        "senkou_a": senkou_a.fillna(close),
        "senkou_b": senkou_b.fillna(close),
        "chikou": chikou.fillna(close),
    }


def compute_pivot_points(frame: pd.DataFrame) -> dict[str, float]:
    """Classic pivot points from previous bar."""
    if len(frame) < 2:
        c = float(frame["close"].iloc[-1])
        return {"pivot": c, "r1": c, "r2": c, "s1": c, "s2": c}

    prev = frame.iloc[-2]
    h, l, c = float(prev["high"]), float(prev["low"]), float(prev["close"])
    pivot = (h + l + c) / 3
    r1 = 2 * pivot - l
    s1 = 2 * pivot - h
    r2 = pivot + (h - l)
    s2 = pivot - (h - l)
    return {"pivot": pivot, "r1": r1, "r2": r2, "s1": s1, "s2": s2}


# ─── Session Detection ───────────────────────────────────────────────────────

def get_active_session(hour_utc: int) -> list[str]:
    """Determine which forex sessions are active at a given UTC hour."""
    sessions = []
    # Sydney: 22:00 - 07:00 UTC
    if hour_utc >= 22 or hour_utc < 7:
        sessions.append("sydney")
    # Tokyo: 00:00 - 09:00 UTC
    if 0 <= hour_utc < 9:
        sessions.append("tokyo")
    # London: 07:00 - 16:00 UTC
    if 7 <= hour_utc < 16:
        sessions.append("london")
    # New York: 12:00 - 21:00 UTC
    if 12 <= hour_utc < 21:
        sessions.append("newyork")
    return sessions if sessions else ["off_hours"]


def is_session_active(hour_utc: int, allowed_sessions: list[str]) -> bool:
    """Check if any allowed session is currently active."""
    current = get_active_session(hour_utc)
    return any(s in allowed_sessions for s in current)


# ─── ATR-Based Risk Helpers ──────────────────────────────────────────────────

def compute_atr_stops(
    entry_price: float, atr: float,
    sl_multiplier: float = 2.0, tp_multiplier: float = 3.0,
    is_short: bool = False,
) -> tuple[float, float]:
    """Returns (stop_loss_price, take_profit_price) using ATR multiples."""
    if is_short:
        return entry_price + sl_multiplier * atr, entry_price - tp_multiplier * atr
    return entry_price - sl_multiplier * atr, entry_price + tp_multiplier * atr


def compute_trailing_stop(
    highest_extreme: float, atr: float,
    trail_multiplier: float = 2.0, is_short: bool = False,
) -> float:
    """Compute the trailing stop price."""
    if is_short:
        return highest_extreme + trail_multiplier * atr
    return highest_extreme - trail_multiplier * atr


def compute_volatility_position_size(
    equity: float, price: float, atr: float,
    risk_pct: float = 0.01, pip_size: float = 0.0001,
    min_lot: float = 0.01, max_lot: float = 10.0,
) -> float:
    """Risk-based position sizing: risk risk_pct of equity per ATR move."""
    if atr <= 0 or price <= 0 or equity <= 0:
        return min_lot
    risk_amount = equity * risk_pct
    # ATR in pips
    atr_pips = atr / pip_size
    # pip value per lot (approximate)
    pip_val = pip_size * 100_000  # per standard lot
    # Lots = risk_amount / (atr_pips * pip_value_per_lot)
    if atr_pips * pip_val <= 0:
        return min_lot
    lots = risk_amount / (atr_pips * pip_val)
    return float(np.clip(lots, min_lot, max_lot))


# ─── Core MA Functions ───────────────────────────────────────────────────────

def add_moving_averages(
    frame: pd.DataFrame, short_window: int, long_window: int,
) -> pd.DataFrame:
    if short_window <= 0 or long_window <= 0:
        raise ValueError("Moving-average windows must be positive integers.")
    if short_window >= long_window:
        raise ValueError("short_window must be smaller than long_window.")
    analyzed = frame.copy()
    analyzed["ma_short"] = analyzed["close"].rolling(short_window).mean()
    analyzed["ma_long"] = analyzed["close"].rolling(long_window).mean()
    return analyzed


def latest_signal(frame: pd.DataFrame) -> str:
    latest = frame.iloc[-1]
    if pd.isna(latest["ma_short"]) or pd.isna(latest["ma_long"]):
        raise ValueError("Not enough data to compute the configured moving averages.")
    return "BUY" if latest["ma_short"] > latest["ma_long"] else "SELL"


# ─── Confluence Scoring ──────────────────────────────────────────────────────

def compute_confluence_score(frame: pd.DataFrame, signal: str) -> int:
    """Count how many independent indicators agree with signal.

    Checked indicators:
    1. RSI alignment
    2. MACD histogram direction
    3. ADX trending + directional alignment
    4. Bollinger Band position
    5. Volume above average
    6. Stochastic alignment
    7. CCI alignment
    8. Ichimoku cloud position
    """
    score = 0
    close = frame["close"]
    latest_close = float(close.iloc[-1])

    # 1 — RSI
    rsi_val = float(compute_rsi(close, period=14).iloc[-1])
    if signal == "BUY" and rsi_val < 65:
        score += 1
    elif signal == "SELL" and rsi_val > 35:
        score += 1

    # 2 — MACD histogram
    _, _, histogram = compute_macd(close)
    hist_val = float(histogram.iloc[-1])
    if signal == "BUY" and hist_val > 0:
        score += 1
    elif signal == "SELL" and hist_val < 0:
        score += 1

    # 3 — ADX trend strength + direction
    adx_val = float(compute_adx(frame, period=14).iloc[-1])
    if adx_val > 25:
        high = frame["high"] if "high" in frame.columns else close
        low = frame["low"] if "low" in frame.columns else close
        up_move = float(high.diff().iloc[-1])
        down_move = float(-low.diff().iloc[-1])
        if signal == "BUY" and up_move > down_move:
            score += 1
        elif signal == "SELL" and down_move > up_move:
            score += 1

    # 4 — Bollinger Band position
    bb_upper, _, bb_lower = compute_bollinger_bands(close, period=20)
    bb_range = float(bb_upper.iloc[-1]) - float(bb_lower.iloc[-1])
    if bb_range > 0:
        bb_pos = (latest_close - float(bb_lower.iloc[-1])) / bb_range
        if signal == "BUY" and bb_pos < 0.7:
            score += 1
        elif signal == "SELL" and bb_pos > 0.3:
            score += 1

    # 5 — Volume confirmation
    if "volume" in frame.columns:
        vol = frame["volume"]
        avg_vol = float(vol.rolling(20, min_periods=1).mean().iloc[-1])
        if avg_vol > 0 and float(vol.iloc[-1]) >= avg_vol:
            score += 1

    # 6 — Stochastic
    stoch_k, stoch_d = compute_stochastic(frame)
    k_val = float(stoch_k.iloc[-1])
    if signal == "BUY" and k_val < 80:
        score += 1
    elif signal == "SELL" and k_val > 20:
        score += 1

    # 7 — CCI
    cci_val = float(compute_cci(frame).iloc[-1])
    if signal == "BUY" and cci_val > -100:
        score += 1
    elif signal == "SELL" and cci_val < 100:
        score += 1

    # 8 — Ichimoku cloud position
    ichi = compute_ichimoku(frame)
    senkou_a = float(ichi["senkou_a"].iloc[-1]) if not pd.isna(ichi["senkou_a"].iloc[-1]) else latest_close
    senkou_b = float(ichi["senkou_b"].iloc[-1]) if not pd.isna(ichi["senkou_b"].iloc[-1]) else latest_close
    cloud_top = max(senkou_a, senkou_b)
    cloud_bottom = min(senkou_a, senkou_b)
    if signal == "BUY" and latest_close > cloud_top:
        score += 1
    elif signal == "SELL" and latest_close < cloud_bottom:
        score += 1

    return score


def has_volume_confirmation(frame: pd.DataFrame, threshold: float = 1.0) -> bool:
    """Return True if current volume is at least threshold × 20-period average."""
    if "volume" not in frame.columns or len(frame) < 1:
        return True
    vol = frame["volume"]
    avg_vol = float(vol.rolling(20, min_periods=1).mean().iloc[-1])
    if avg_vol <= 0:
        return True
    return float(vol.iloc[-1]) >= avg_vol * threshold


# ─── Feature Engineering for ML ──────────────────────────────────────────────

def build_ml_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.copy()
    for col in ("volume", "high", "low"):
        if col not in features.columns:
            features[col] = features["close"]

    features["ma_ratio"] = (
        (features["ma_short"] - features["ma_long"])
        / features["ma_long"].replace(0, 1.0)
    )
    rolling_low = features["close"].rolling(20, min_periods=1).min()
    rolling_high = features["close"].rolling(20, min_periods=1).max()
    features["recent_low"] = rolling_low
    features["recent_high"] = rolling_high
    features["position_in_range"] = (
        (features["close"] - rolling_low)
        / (rolling_high - rolling_low).replace(0, 1.0)
    )
    features["momentum"] = features["close"].diff().fillna(0.0)
    features["volatility"] = features["close"].rolling(10).std().fillna(0.0)
    features["price_change"] = features["close"].pct_change().fillna(0.0)
    features["volume_change"] = features["volume"].diff().fillna(0.0)
    rolling_volume = features["volume"].rolling(20, min_periods=1).mean().replace(0, 1.0)
    features["volume_ratio"] = features["volume"] / rolling_volume

    features["rsi"] = compute_rsi(features["close"], period=14)
    features["atr"] = compute_atr(features, period=14)

    bb_upper, _, bb_lower = compute_bollinger_bands(features["close"], period=20)
    bb_range = (bb_upper - bb_lower).replace(0, 1.0)
    features["bb_position"] = (features["close"] - bb_lower) / bb_range

    ema_fast = compute_ema(features["close"], span=9)
    ema_slow = compute_ema(features["close"], span=21)
    features["ema_cross"] = (ema_fast - ema_slow) / features["close"].replace(0, 1.0)

    features["adx"] = compute_adx(features, period=14)

    vwap = compute_vwap(features)
    features["vwap_distance"] = (features["close"] - vwap) / vwap.replace(0, 1.0)

    _, _, macd_hist = compute_macd(features["close"])
    features["macd_histogram"] = macd_hist

    stoch_k, stoch_d = compute_stochastic(features)
    features["stoch_k"] = stoch_k
    features["stoch_d"] = stoch_d

    features["cci"] = compute_cci(features)
    features["williams_r"] = compute_williams_r(features)

    # Ichimoku signal: 1 if above cloud, -1 if below, 0 if inside
    ichi = compute_ichimoku(features)
    cloud_top = pd.concat([ichi["senkou_a"], ichi["senkou_b"]], axis=1).max(axis=1)
    cloud_bot = pd.concat([ichi["senkou_a"], ichi["senkou_b"]], axis=1).min(axis=1)
    features["ichimoku_signal"] = np.where(
        features["close"] > cloud_top, 1.0,
        np.where(features["close"] < cloud_bot, -1.0, 0.0)
    )

    # Pivot distance
    pivots = compute_pivot_points(features)
    features["pivot_distance"] = (features["close"] - pivots["pivot"]) / features["close"].replace(0, 1.0)

    return features


# ─── ML Bias ─────────────────────────────────────────────────────────────────

def _preference_adjustment() -> float:
    return (ml_bias_preference["BUY"] - ml_bias_preference["SELL"]) * 0.01


def compute_fallback_ml_bias(
    frame: pd.DataFrame, short_window: int, long_window: int,
    order_book_imbalance: float = 0.0, spread: float = 0.0,
) -> str:
    if len(frame) < long_window + 10:
        raise ValueError("Not enough data for fallback ML model.")

    features = build_ml_features(frame).dropna(subset=["ma_short", "ma_long"])
    if len(features) < 6:
        raise ValueError("Not enough cleaned data for fallback ML features.")

    feature_columns = [c for c in FEATURE_COLUMNS if c in features.columns]
    X = features[feature_columns].astype(float).iloc[:-1]
    y = (features["close"].shift(-1) > features["close"]).astype(int).iloc[:-1]

    if len(X) < 5 or len(y) < 5:
        raise ValueError("Not enough training rows for fallback ML bias.")

    n = len(X)
    sample_weights = np.linspace(0.5, 1.0, n)

    X_arr = np.nan_to_num(X.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = np.nan_to_num(y.to_numpy().astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    X_w = X_arr * sample_weights[:, None]
    y_w = y_arr * sample_weights
    try:
        weights = np.linalg.pinv(X_w) @ y_w
    except np.linalg.LinAlgError:
        score = float(y_arr.mean())
        score += _preference_adjustment()
        score += order_book_imbalance * 0.2
        score -= spread * 0.5
        return "BUY" if score >= 0.5 else "SELL"

    latest_features = features.iloc[[-1]][feature_columns].astype(float).to_numpy()[0]
    score = float(np.dot(latest_features, weights))
    score += _preference_adjustment()
    score += order_book_imbalance * 0.2
    score -= spread * 0.5
    return "BUY" if score >= 0.5 else "SELL"


def compute_ml_bias(
    frame: pd.DataFrame, short_window: int, long_window: int,
    order_book_imbalance: float = 0.0, spread: float = 0.0,
) -> str:
    if len(frame) < long_window + 10:
        raise ValueError("Not enough data to train ML model.")

    features = build_ml_features(frame).dropna(subset=["ma_short", "ma_long"])
    if len(features) < 6:
        raise ValueError("Not enough cleaned data for ML features.")

    if xgb is not None:
        try:
            feature_columns = [c for c in FEATURE_COLUMNS if c in features.columns]
            X = features[feature_columns].astype(float).iloc[:-1]
            y = (features["close"].shift(-1) > features["close"]).astype(int).iloc[:-1]

            if len(X) < 5 or len(y) < 5:
                raise ValueError("Not enough training rows for XGBoost.")

            n = len(X)
            sample_weights = np.linspace(0.3, 1.0, n)

            model = xgb.XGBClassifier(
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
            )
            model.fit(X, y, sample_weight=sample_weights)

            latest_features = features.iloc[[-1]][feature_columns].astype(float)
            probabilities = model.predict_proba(latest_features)[0]
            score = float(probabilities[1])
            score += _preference_adjustment()
            score += order_book_imbalance * 0.2
            score -= spread * 0.5
            return "BUY" if score >= 0.5 else "SELL"
        except Exception:
            return compute_fallback_ml_bias(
                frame, short_window, long_window, order_book_imbalance, spread
            )

    return compute_fallback_ml_bias(
        frame, short_window, long_window, order_book_imbalance, spread
    )


def reward_ml_model(predicted_signal: str, profit: float) -> None:
    if predicted_signal not in {"BUY", "SELL"}:
        return
    adjustment = float(profit) * 0.01
    if profit > 0:
        ml_bias_preference[predicted_signal] = min(
            10.0, ml_bias_preference[predicted_signal] + adjustment
        )
    else:
        ml_bias_preference[predicted_signal] = max(
            -10.0, ml_bias_preference[predicted_signal] - abs(adjustment)
        )


# ─── Price Position ──────────────────────────────────────────────────────────

def compute_price_position(
    frame: pd.DataFrame, lookback: int = 20,
) -> tuple[float, float, float]:
    if len(frame) < 1:
        raise ValueError("Frame must contain at least one row.")
    window = frame["close"].iloc[-lookback:]
    recent_low = float(window.min())
    recent_high = float(window.max())
    latest = float(window.iloc[-1])
    if recent_high > recent_low:
        position = (latest - recent_low) / (recent_high - recent_low)
    else:
        position = 0.5
    return recent_low, recent_high, position


# ─── Convenience Helpers ─────────────────────────────────────────────────────

def compute_latest_macd(frame: pd.DataFrame) -> tuple[float, float, float]:
    macd_line, signal_line, histogram = compute_macd(frame["close"])
    return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(histogram.iloc[-1])


def compute_latest_atr(frame: pd.DataFrame, period: int = 14) -> float:
    atr_series = compute_atr(frame, period=period)
    return float(atr_series.iloc[-1]) if len(atr_series) > 0 else 0.0


def compute_trend_strength(frame: pd.DataFrame) -> float:
    adx_series = compute_adx(frame, period=14)
    return float(adx_series.iloc[-1]) if len(adx_series) > 0 else 0.0


def compute_rsi_signal(frame: pd.DataFrame) -> tuple[float, str]:
    rsi_series = compute_rsi(frame["close"], period=14)
    rsi_value = float(rsi_series.iloc[-1])
    if rsi_value < 30:
        return rsi_value, "BUY"
    if rsi_value > 70:
        return rsi_value, "SELL"
    return rsi_value, "NEUTRAL"


def compute_multi_timeframe_trend(
    htf_frame: pd.DataFrame, short_window: int, long_window: int,
) -> str:
    """Determine trend from higher timeframe data."""
    if len(htf_frame) < long_window + 5:
        return "NEUTRAL"
    analyzed = add_moving_averages(htf_frame, short_window, long_window)
    try:
        return latest_signal(analyzed)
    except ValueError:
        return "NEUTRAL"
