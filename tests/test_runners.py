"""Tests for the runner modules."""

import pytest
import pandas as pd

from bt2vbt.runners.backtrader_runner import BacktraderRunner, BacktraderResult
from bt2vbt.runners.vectorbt_runner import VectorBTRunner, VectorBTResult
from bt2vbt.core.converter import StrategyConverter
from bt2vbt.core.models import VBTSignals


class TestBacktraderRunner:
    """Tests for BacktraderRunner class."""

    @pytest.fixture
    def runner(self):
        """Create a BacktraderRunner instance."""
        return BacktraderRunner(initial_cash=10000.0, commission=0.001)

    def test_run_sma_strategy(self, runner, sample_sma_strategy, sample_data):
        """Test running an SMA strategy."""
        result = runner.run(sample_sma_strategy, sample_data)

        assert isinstance(result, BacktraderResult)
        assert result.final_value > 0
        assert result.initial_value == 10000.0
        assert result.metrics is not None
        assert isinstance(result.signals, pd.DataFrame)
        assert "entry" in result.signals.columns
        assert "exit" in result.signals.columns

    def test_run_with_params(self, runner, sample_sma_strategy, sample_data):
        """Test running with parameter overrides."""
        params = {"fast_period": 5, "slow_period": 15}
        result = runner.run(sample_sma_strategy, sample_data, params=params)

        assert isinstance(result, BacktraderResult)

    def test_run_captures_trades(self, runner, sample_sma_strategy, trending_data):
        """Test that trades are captured."""
        result = runner.run(sample_sma_strategy, trending_data)

        # On trending data, should have some trades
        assert isinstance(result.trades, list)

    def test_run_metrics_valid(self, runner, sample_sma_strategy, sample_data):
        """Test that metrics are valid."""
        result = runner.run(sample_sma_strategy, sample_data)

        # Check metrics are reasonable
        assert -1.0 <= result.metrics.total_return <= 10.0  # Reasonable range
        assert 0.0 <= result.metrics.max_drawdown <= 1.0
        assert 0.0 <= result.metrics.win_rate <= 1.0
        assert result.metrics.total_trades >= 0


class TestVectorBTRunner:
    """Tests for VectorBTRunner class."""

    @pytest.fixture
    def runner(self):
        """Create a VectorBTRunner instance."""
        return VectorBTRunner(initial_cash=10000.0, fees=0.001)

    @pytest.fixture
    def sample_signals(self, sample_data):
        """Create sample signals for testing."""
        entries = pd.Series(False, index=sample_data.index)
        exits = pd.Series(False, index=sample_data.index)

        # Create some signals
        entries.iloc[50] = True
        exits.iloc[100] = True
        entries.iloc[150] = True
        exits.iloc[200] = True

        return VBTSignals(entries=entries, exits=exits)

    def test_run_with_signals(self, runner, sample_signals, sample_data):
        """Test running with pre-computed signals."""
        result = runner.run(sample_signals, sample_data)

        assert isinstance(result, VectorBTResult)
        assert result.final_value > 0
        assert result.initial_value == 10000.0
        assert result.portfolio is not None

    def test_run_metrics_valid(self, runner, sample_signals, sample_data):
        """Test that metrics are valid."""
        result = runner.run(sample_signals, sample_data)

        assert result.metrics.total_trades >= 0
        assert 0.0 <= result.metrics.max_drawdown <= 1.0

    def test_run_signals_dataframe(self, runner, sample_signals, sample_data):
        """Test that signals are returned as DataFrame."""
        result = runner.run(sample_signals, sample_data)

        assert isinstance(result.signals, pd.DataFrame)
        assert "entry" in result.signals.columns
        assert "exit" in result.signals.columns

    def test_run_from_converted_strategy(
        self, runner, sample_sma_strategy, sample_data
    ):
        """Test running from a converted strategy's signals."""
        converter = StrategyConverter()
        conversion = converter.convert(sample_sma_strategy, sample_data)

        result = runner.run(conversion.signals, sample_data)

        assert isinstance(result, VectorBTResult)
        assert result.portfolio is not None
