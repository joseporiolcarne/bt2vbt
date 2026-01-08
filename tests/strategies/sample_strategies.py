"""
Sample Backtrader strategies for testing the bt2vbt converter.

These strategies represent the v1 supported subset:
- Indicator-based logic
- Bar-close execution
- Simple market orders
"""

import backtrader as bt


class SMACrossStrategy(bt.Strategy):
    """
    Simple Moving Average Crossover Strategy.

    Buys when fast SMA crosses above slow SMA.
    Sells when fast SMA crosses below slow SMA.
    """

    params = (
        ("fast_period", 10),
        ("slow_period", 30),
    )

    def __init__(self):
        self.fast_sma = bt.indicators.SMA(self.data.close, period=self.params.fast_period)
        self.slow_sma = bt.indicators.SMA(self.data.close, period=self.params.slow_period)
        self.crossover = bt.indicators.CrossOver(self.fast_sma, self.slow_sma)

    def next(self):
        if self.crossover[0] > 0:
            if not self.position:
                self.buy()
        elif self.crossover[0] < 0:
            if self.position:
                self.sell()


class RSIStrategy(bt.Strategy):
    """
    RSI-based mean reversion strategy.

    Buys when RSI falls below oversold level.
    Sells when RSI rises above overbought level.
    """

    params = (
        ("rsi_period", 14),
        ("oversold", 30),
        ("overbought", 70),
    )

    def __init__(self):
        self.rsi = bt.indicators.RSI(self.data.close, period=self.params.rsi_period)

    def next(self):
        if self.rsi[0] < self.params.oversold:
            if not self.position:
                self.buy()
        elif self.rsi[0] > self.params.overbought:
            if self.position:
                self.sell()


class MACDStrategy(bt.Strategy):
    """
    MACD-based momentum strategy.

    Buys when MACD line crosses above signal line.
    Sells when MACD line crosses below signal line.
    """

    params = (
        ("fast_period", 12),
        ("slow_period", 26),
        ("signal_period", 9),
    )

    def __init__(self):
        self.macd = bt.indicators.MACD(
            self.data.close,
            period_me1=self.params.fast_period,
            period_me2=self.params.slow_period,
            period_signal=self.params.signal_period,
        )

    def next(self):
        if self.macd.macd[0] > self.macd.signal[0]:
            if self.macd.macd[-1] <= self.macd.signal[-1]:
                if not self.position:
                    self.buy()
        elif self.macd.macd[0] < self.macd.signal[0]:
            if self.macd.macd[-1] >= self.macd.signal[-1]:
                if self.position:
                    self.sell()


class BollingerBandStrategy(bt.Strategy):
    """
    Bollinger Band mean reversion strategy.

    Buys when price touches lower band.
    Sells when price touches upper band.
    """

    params = (
        ("period", 20),
        ("devfactor", 2.0),
    )

    def __init__(self):
        self.bbands = bt.indicators.BollingerBands(
            self.data.close,
            period=self.params.period,
            devfactor=self.params.devfactor,
        )

    def next(self):
        if self.data.close[0] <= self.bbands.bot[0]:
            if not self.position:
                self.buy()
        elif self.data.close[0] >= self.bbands.top[0]:
            if self.position:
                self.sell()


class EMAMomentumStrategy(bt.Strategy):
    """
    EMA-based momentum strategy with RSI filter.

    Buys when price is above EMA and RSI is not overbought.
    Sells when price falls below EMA or RSI becomes overbought.
    """

    params = (
        ("ema_period", 20),
        ("rsi_period", 14),
        ("rsi_overbought", 70),
    )

    def __init__(self):
        self.ema = bt.indicators.EMA(self.data.close, period=self.params.ema_period)
        self.rsi = bt.indicators.RSI(self.data.close, period=self.params.rsi_period)

    def next(self):
        if self.data.close[0] > self.ema[0] and self.rsi[0] < self.params.rsi_overbought:
            if not self.position:
                self.buy()
        elif self.data.close[0] < self.ema[0] or self.rsi[0] > self.params.rsi_overbought:
            if self.position:
                self.sell()


class TripleSMAStrategy(bt.Strategy):
    """
    Triple SMA trend-following strategy.

    Uses three SMAs (fast, medium, slow) to confirm trends.
    Buys when fast > medium > slow (uptrend).
    Sells when fast < medium < slow (downtrend).
    """

    params = (
        ("fast_period", 5),
        ("medium_period", 10),
        ("slow_period", 20),
    )

    def __init__(self):
        self.fast_sma = bt.indicators.SMA(self.data.close, period=self.params.fast_period)
        self.medium_sma = bt.indicators.SMA(self.data.close, period=self.params.medium_period)
        self.slow_sma = bt.indicators.SMA(self.data.close, period=self.params.slow_period)

    def next(self):
        if self.fast_sma[0] > self.medium_sma[0] > self.slow_sma[0]:
            if not self.position:
                self.buy()
        elif self.fast_sma[0] < self.medium_sma[0] < self.slow_sma[0]:
            if self.position:
                self.sell()


class ATRBreakoutStrategy(bt.Strategy):
    """
    ATR-based breakout strategy.

    Buys on breakout above previous high + ATR.
    Sells on breakdown below previous low - ATR.
    """

    params = (
        ("atr_period", 14),
        ("lookback", 20),
        ("atr_multiplier", 1.5),
    )

    def __init__(self):
        self.atr = bt.indicators.ATR(self.data, period=self.params.atr_period)
        self.highest = bt.indicators.Highest(
            self.data.high, period=self.params.lookback
        )
        self.lowest = bt.indicators.Lowest(
            self.data.low, period=self.params.lookback
        )

    def next(self):
        upper_band = self.highest[-1] + self.atr[0] * self.params.atr_multiplier
        lower_band = self.lowest[-1] - self.atr[0] * self.params.atr_multiplier

        if self.data.close[0] > upper_band:
            if not self.position:
                self.buy()
        elif self.data.close[0] < lower_band:
            if self.position:
                self.sell()
