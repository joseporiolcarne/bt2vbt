"""Tests for the main converter module."""

import pytest
import pandas as pd

from bt2vbt.core.converter import StrategyConverter, convert_strategy
from bt2vbt.core.models import ConversionResult, VBTSignals


class TestStrategyConverter:
    """Tests for StrategyConverter class."""

    @pytest.fixture
    def converter(self):
        """Create a StrategyConverter instance."""
        return StrategyConverter()

    def test_convert_sma_strategy(self, converter, sample_sma_strategy, sample_data):
        """Test converting an SMA crossover strategy."""
        result = converter.convert(sample_sma_strategy, sample_data)

        assert isinstance(result, ConversionResult)
        assert result.success
        assert result.parsed_strategy is not None
        assert result.signals is not None
        assert isinstance(result.signals, VBTSignals)
        assert isinstance(result.signals.entries, pd.Series)
        assert isinstance(result.signals.exits, pd.Series)

    def test_convert_rsi_strategy(self, converter, sample_rsi_strategy, sample_data):
        """Test converting an RSI strategy."""
        result = converter.convert(sample_rsi_strategy, sample_data)

        assert result.success
        assert result.signals is not None

    def test_convert_macd_strategy(self, converter, sample_macd_strategy, sample_data):
        """Test converting a MACD strategy."""
        result = converter.convert(sample_macd_strategy, sample_data)

        assert result.success
        assert result.signals is not None

    def test_convert_with_params_override(
        self, converter, sample_sma_strategy, sample_data
    ):
        """Test converting with parameter overrides."""
        params = {"fast_period": 5, "slow_period": 20}
        result = converter.convert(sample_sma_strategy, sample_data, params=params)

        assert result.success

    def test_convert_generates_code(
        self, converter, sample_sma_strategy, sample_data
    ):
        """Test that code generation works."""
        result = converter.convert(
            sample_sma_strategy, sample_data, generate_code=True
        )

        assert result.success
        assert result.generated_code is not None
        assert "def generate_signals" in result.generated_code
        assert "def run_backtest" in result.generated_code

    def test_convert_indicator_data(
        self, converter, sample_sma_strategy, sample_data
    ):
        """Test that indicator data is included in result."""
        result = converter.convert(sample_sma_strategy, sample_data)

        assert len(result.indicator_data) > 0

    def test_parse_only(self, converter, sample_sma_strategy):
        """Test parse_only method."""
        parsed = converter.parse_only(sample_sma_strategy)

        assert parsed is not None
        assert parsed.class_name == "SMACrossStrategy"

    def test_compute_signals_from_parsed(
        self, converter, sample_sma_strategy, sample_data
    ):
        """Test computing signals from already-parsed strategy."""
        parsed = converter.parse_only(sample_sma_strategy)
        signals = converter.compute_signals(parsed, sample_data)

        assert isinstance(signals, VBTSignals)
        assert isinstance(signals.entries, pd.Series)
        assert isinstance(signals.exits, pd.Series)

    def test_convert_handles_column_case(
        self, converter, sample_sma_strategy, sample_data
    ):
        """Test that converter handles different column cases."""
        # Create data with uppercase columns
        data = sample_data.copy()
        data.columns = [c.upper() for c in data.columns]

        result = converter.convert(sample_sma_strategy, data)

        assert result.success

    def test_validate_strategy(self, sample_sma_strategy):
        """Test strategy validation."""
        issues = StrategyConverter.validate_strategy(sample_sma_strategy)

        # Simple strategy should have no major issues
        assert isinstance(issues, list)


class TestConvertStrategyFunction:
    """Tests for the convenience convert_strategy function."""

    def test_convert_strategy_function(self, sample_sma_strategy, sample_data):
        """Test the convert_strategy convenience function."""
        result = convert_strategy(sample_sma_strategy, sample_data)

        assert isinstance(result, ConversionResult)
        assert result.success

    def test_convert_strategy_with_code_gen(self, sample_sma_strategy, sample_data):
        """Test convert_strategy with code generation."""
        result = convert_strategy(
            sample_sma_strategy, sample_data, generate_code=True
        )

        assert result.success
        assert result.generated_code is not None
