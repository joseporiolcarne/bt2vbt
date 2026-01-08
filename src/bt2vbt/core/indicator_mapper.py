"""
Map Backtrader indicators to vectorbt equivalents.

This module provides the translation layer between Backtrader's indicator
library and vectorbt's TA-Lib based indicators.
"""

from typing import Any, Callable

import numpy as np
import pandas as pd

from bt2vbt.core.models import IndicatorConfig, SupportedIndicator


class IndicatorMapper:
    """
    Maps and computes Backtrader indicators using vectorbt/pandas.

    This class handles the translation of indicator parameters and
    computation logic between the two libraries.
    """

    def __init__(self):
        self._indicator_funcs: dict[SupportedIndicator, Callable] = {
            SupportedIndicator.SMA: self._compute_sma,
            SupportedIndicator.EMA: self._compute_ema,
            SupportedIndicator.WMA: self._compute_wma,
            SupportedIndicator.RSI: self._compute_rsi,
            SupportedIndicator.MACD: self._compute_macd,
            SupportedIndicator.STOCHASTIC: self._compute_stochastic,
            SupportedIndicator.ROC: self._compute_roc,
            SupportedIndicator.MOM: self._compute_momentum,
            SupportedIndicator.ATR: self._compute_atr,
            SupportedIndicator.BBANDS: self._compute_bbands,
            SupportedIndicator.STDDEV: self._compute_stddev,
            SupportedIndicator.OBV: self._compute_obv,
            SupportedIndicator.ADX: self._compute_adx,
        }

    def compute_indicator(
        self,
        config: IndicatorConfig,
        data: pd.DataFrame,
        strategy_params: dict[str, Any] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Compute an indicator based on its configuration.

        Args:
            config: Indicator configuration from parsed strategy.
            data: OHLCV DataFrame with columns: open, high, low, close, volume.
            strategy_params: Strategy parameters for resolving param references.

        Returns:
            Computed indicator as Series or DataFrame (for multi-output indicators).
        """
        if config.indicator_type not in self._indicator_funcs:
            raise ValueError(f"Unsupported indicator: {config.indicator_type}")

        # Resolve parameter references
        resolved_params = self._resolve_params(config.params, strategy_params or {})

        # Get the source data series
        source = self._get_source_series(data, config.source)

        # Compute the indicator
        func = self._indicator_funcs[config.indicator_type]
        return func(source, data, resolved_params)

    def compute_all_indicators(
        self,
        indicator_configs: list[IndicatorConfig],
        data: pd.DataFrame,
        strategy_params: dict[str, Any] | None = None,
    ) -> dict[str, pd.Series | pd.DataFrame]:
        """
        Compute all indicators for a strategy.

        Args:
            indicator_configs: List of indicator configurations.
            data: OHLCV DataFrame.
            strategy_params: Strategy parameters.

        Returns:
            Dictionary mapping indicator names to computed values.
        """
        results = {}
        for config in indicator_configs:
            try:
                results[config.name] = self.compute_indicator(
                    config, data, strategy_params
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to compute indicator '{config.name}': {e}"
                ) from e
        return results

    def _resolve_params(
        self, params: dict[str, Any], strategy_params: dict[str, Any]
    ) -> dict[str, Any]:
        """Resolve parameter references like 'params.period' to actual values."""
        resolved = {}
        for key, value in params.items():
            if isinstance(value, str) and value.startswith("params."):
                param_name = value[7:]  # Remove 'params.' prefix
                if param_name in strategy_params:
                    resolved[key] = strategy_params[param_name]
                else:
                    raise ValueError(f"Unknown parameter reference: {value}")
            else:
                resolved[key] = value
        return resolved

    def _get_source_series(self, data: pd.DataFrame, source: str) -> pd.Series:
        """Get the appropriate price series from the data."""
        source_lower = source.lower()
        if source_lower in data.columns:
            return data[source_lower]
        elif source_lower == "close" and "Close" in data.columns:
            return data["Close"]
        elif source_lower == "open" and "Open" in data.columns:
            return data["Open"]
        elif source_lower == "high" and "High" in data.columns:
            return data["High"]
        elif source_lower == "low" and "Low" in data.columns:
            return data["Low"]
        elif source_lower == "volume" and "Volume" in data.columns:
            return data["Volume"]
        else:
            raise ValueError(f"Source column '{source}' not found in data")

    # Individual indicator implementations

    def _compute_sma(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Simple Moving Average."""
        period = params.get("period", 20)
        return source.rolling(window=period).mean()

    def _compute_ema(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Exponential Moving Average."""
        period = params.get("period", 20)
        return source.ewm(span=period, adjust=False).mean()

    def _compute_wma(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Weighted Moving Average."""
        period = params.get("period", 20)
        weights = np.arange(1, period + 1)

        def wma(x):
            return np.dot(x, weights) / weights.sum()

        return source.rolling(window=period).apply(wma, raw=True)

    def _compute_rsi(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Relative Strength Index."""
        period = params.get("period", 14)

        delta = source.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _compute_macd(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.DataFrame:
        """MACD - Returns DataFrame with macd, signal, and histogram."""
        period_me1 = params.get("period_me1", 12)
        period_me2 = params.get("period_me2", 26)
        period_signal = params.get("period_signal", 9)

        ema_fast = source.ewm(span=period_me1, adjust=False).mean()
        ema_slow = source.ewm(span=period_me2, adjust=False).mean()

        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=period_signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return pd.DataFrame(
            {"macd": macd_line, "signal": signal_line, "histogram": histogram}
        )

    def _compute_stochastic(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.DataFrame:
        """Stochastic Oscillator - Returns %K and %D."""
        period = params.get("period", 14)
        period_dfast = params.get("period_dfast", 3)

        high = self._get_source_series(data, "high")
        low = self._get_source_series(data, "low")

        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()

        k = 100 * (source - lowest_low) / (highest_high - lowest_low)
        d = k.rolling(window=period_dfast).mean()

        return pd.DataFrame({"k": k, "d": d})

    def _compute_roc(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Rate of Change."""
        period = params.get("period", 12)
        return source.pct_change(periods=period) * 100

    def _compute_momentum(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Momentum indicator."""
        period = params.get("period", 12)
        return source.diff(periods=period)

    def _compute_atr(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Average True Range."""
        period = params.get("period", 14)

        high = self._get_source_series(data, "high")
        low = self._get_source_series(data, "low")
        close = self._get_source_series(data, "close")

        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

        return atr

    def _compute_bbands(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.DataFrame:
        """Bollinger Bands - Returns mid, top, and bot bands."""
        period = params.get("period", 20)
        devfactor = params.get("devfactor", 2.0)

        mid = source.rolling(window=period).mean()
        std = source.rolling(window=period).std()

        top = mid + (std * devfactor)
        bot = mid - (std * devfactor)

        return pd.DataFrame({"mid": mid, "top": top, "bot": bot})

    def _compute_stddev(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """Standard Deviation."""
        period = params.get("period", 20)
        return source.rolling(window=period).std()

    def _compute_obv(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """On-Balance Volume."""
        close = self._get_source_series(data, "close")
        volume = self._get_source_series(data, "volume")

        sign = np.sign(close.diff())
        sign.iloc[0] = 0

        obv = (sign * volume).cumsum()
        return obv

    def _compute_adx(
        self, source: pd.Series, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.DataFrame:
        """Average Directional Index - Returns ADX, +DI, -DI."""
        period = params.get("period", 14)

        high = self._get_source_series(data, "high")
        low = self._get_source_series(data, "low")
        close = self._get_source_series(data, "close")

        # True Range
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm = pd.Series(plus_dm, index=high.index)
        minus_dm = pd.Series(minus_dm, index=high.index)

        # Smoothed averages
        atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        plus_di = (
            100
            * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
            / atr
        )
        minus_di = (
            100
            * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
            / atr
        )

        # ADX
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

        return pd.DataFrame({"adx": adx, "plus_di": plus_di, "minus_di": minus_di})


def compute_crossover(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """
    Compute crossover signal (series1 crosses above series2).

    Returns a boolean Series that is True on bars where crossover occurs.
    """
    above = series1 > series2
    prev_above = above.shift(1).fillna(False)
    return above & ~prev_above


def compute_crossdown(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """
    Compute crossdown signal (series1 crosses below series2).

    Returns a boolean Series that is True on bars where crossdown occurs.
    """
    below = series1 < series2
    prev_below = below.shift(1).fillna(False)
    return below & ~prev_below
