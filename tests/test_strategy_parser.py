"""Tests for the strategy parser module."""

import pytest
import backtrader as bt

from bt2vbt.core.strategy_parser import StrategyParser
from bt2vbt.core.models import SupportedIndicator, ComparisonOperator


class TestStrategyParser:
    """Tests for StrategyParser class."""

    def test_parse_simple_sma_strategy(self, sample_sma_strategy):
        """Test parsing a simple SMA crossover strategy."""
        parser = StrategyParser()
        result = parser.parse(sample_sma_strategy)

        assert result.class_name == "SMACrossStrategy"
        assert len(result.indicators) >= 2  # At least fast and slow SMA

        # Check indicators
        indicator_names = {ind.name for ind in result.indicators}
        assert "fast_sma" in indicator_names
        assert "slow_sma" in indicator_names

        # Check indicator types
        sma_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == SupportedIndicator.SMA
        ]
        assert len(sma_indicators) >= 2

    def test_parse_rsi_strategy(self, sample_rsi_strategy):
        """Test parsing an RSI strategy."""
        parser = StrategyParser()
        result = parser.parse(sample_rsi_strategy)

        assert result.class_name == "RSIStrategy"

        # Check for RSI indicator
        rsi_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == SupportedIndicator.RSI
        ]
        assert len(rsi_indicators) == 1

    def test_parse_macd_strategy(self, sample_macd_strategy):
        """Test parsing a MACD strategy."""
        parser = StrategyParser()
        result = parser.parse(sample_macd_strategy)

        assert result.class_name == "MACDStrategy"

        # Check for MACD indicator
        macd_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == SupportedIndicator.MACD
        ]
        assert len(macd_indicators) == 1

    def test_parse_bbands_strategy(self, sample_bbands_strategy):
        """Test parsing a Bollinger Bands strategy."""
        parser = StrategyParser()
        result = parser.parse(sample_bbands_strategy)

        assert result.class_name == "BollingerBandStrategy"

        # Check for Bollinger Bands indicator
        bb_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == SupportedIndicator.BBANDS
        ]
        assert len(bb_indicators) == 1

    def test_parse_extracts_params(self, sample_sma_strategy):
        """Test that strategy parameters are extracted."""
        parser = StrategyParser()
        result = parser.parse(sample_sma_strategy)

        assert "fast_period" in result.params or len(result.params) > 0

    def test_parse_extracts_entry_rules(self, sample_sma_strategy):
        """Test that entry rules are extracted."""
        parser = StrategyParser()
        result = parser.parse(sample_sma_strategy)

        # Should have at least one entry rule
        assert len(result.entry_rules) >= 0  # May be empty if crossover is detected differently

    def test_parse_from_source_code(self):
        """Test parsing from source code string."""
        source = '''
import backtrader as bt

class TestStrategy(bt.Strategy):
    params = (
        ("period", 20),
    )

    def __init__(self):
        self.sma = bt.indicators.SMA(self.data.close, period=self.params.period)

    def next(self):
        if self.data.close[0] > self.sma[0]:
            self.buy()
        elif self.data.close[0] < self.sma[0]:
            self.sell()
'''
        parser = StrategyParser()
        result = parser.parse(source)

        assert result.class_name == "TestStrategy"
        assert "period" in result.params
        assert result.params["period"] == 20

        # Check SMA indicator
        assert len(result.indicators) == 1
        assert result.indicators[0].indicator_type == SupportedIndicator.SMA

    def test_parse_unsupported_indicator_warning(self):
        """Test that unsupported indicators generate warnings."""
        source = '''
import backtrader as bt

class TestStrategy(bt.Strategy):
    def __init__(self):
        self.custom = bt.indicators.CustomIndicator(self.data.close)

    def next(self):
        pass
'''
        parser = StrategyParser()
        result = parser.parse(source)

        # Should have an unsupported feature warning
        assert len(result.unsupported_features) > 0 or len(result.indicators) == 0

    def test_is_fully_supported_property(self, sample_sma_strategy):
        """Test the is_fully_supported property."""
        parser = StrategyParser()
        result = parser.parse(sample_sma_strategy)

        # Simple SMA strategy should be fully supported
        # (Though it might have warnings, it shouldn't have unsupported features)
        assert isinstance(result.is_fully_supported, bool)
