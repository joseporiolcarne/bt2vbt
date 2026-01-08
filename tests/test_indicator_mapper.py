"""Tests for the indicator mapper module."""

import pytest
import pandas as pd
import numpy as np

from bt2vbt.core.indicator_mapper import IndicatorMapper, compute_crossover, compute_crossdown
from bt2vbt.core.models import IndicatorConfig, SupportedIndicator


class TestIndicatorMapper:
    """Tests for IndicatorMapper class."""

    @pytest.fixture
    def mapper(self):
        """Create an IndicatorMapper instance."""
        return IndicatorMapper()

    def test_compute_sma(self, mapper, sample_data):
        """Test SMA computation."""
        config = IndicatorConfig(
            name="sma",
            indicator_type=SupportedIndicator.SMA,
            params={"period": 20},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_data)
        # First 19 values should be NaN (period - 1)
        assert result.iloc[:19].isna().all()
        # Values after should not be NaN
        assert not result.iloc[19:].isna().any()

    def test_compute_ema(self, mapper, sample_data):
        """Test EMA computation."""
        config = IndicatorConfig(
            name="ema",
            indicator_type=SupportedIndicator.EMA,
            params={"period": 12},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_data)

    def test_compute_rsi(self, mapper, sample_data):
        """Test RSI computation."""
        config = IndicatorConfig(
            name="rsi",
            indicator_type=SupportedIndicator.RSI,
            params={"period": 14},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.Series)
        # RSI should be between 0 and 100
        valid_values = result.dropna()
        assert (valid_values >= 0).all()
        assert (valid_values <= 100).all()

    def test_compute_macd(self, mapper, sample_data):
        """Test MACD computation returns DataFrame with correct columns."""
        config = IndicatorConfig(
            name="macd",
            indicator_type=SupportedIndicator.MACD,
            params={"period_me1": 12, "period_me2": 26, "period_signal": 9},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.DataFrame)
        assert "macd" in result.columns
        assert "signal" in result.columns
        assert "histogram" in result.columns

    def test_compute_bbands(self, mapper, sample_data):
        """Test Bollinger Bands computation."""
        config = IndicatorConfig(
            name="bbands",
            indicator_type=SupportedIndicator.BBANDS,
            params={"period": 20, "devfactor": 2.0},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.DataFrame)
        assert "mid" in result.columns
        assert "top" in result.columns
        assert "bot" in result.columns

        # Verify band relationships
        valid_idx = ~result["mid"].isna()
        assert (result.loc[valid_idx, "top"] >= result.loc[valid_idx, "mid"]).all()
        assert (result.loc[valid_idx, "mid"] >= result.loc[valid_idx, "bot"]).all()

    def test_compute_atr(self, mapper, sample_data):
        """Test ATR computation."""
        config = IndicatorConfig(
            name="atr",
            indicator_type=SupportedIndicator.ATR,
            params={"period": 14},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.Series)
        # ATR should always be positive
        valid_values = result.dropna()
        assert (valid_values >= 0).all()

    def test_compute_stochastic(self, mapper, sample_data):
        """Test Stochastic computation."""
        config = IndicatorConfig(
            name="stoch",
            indicator_type=SupportedIndicator.STOCHASTIC,
            params={"period": 14, "period_dfast": 3},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.DataFrame)
        assert "k" in result.columns
        assert "d" in result.columns

    def test_compute_adx(self, mapper, sample_data):
        """Test ADX computation."""
        config = IndicatorConfig(
            name="adx",
            indicator_type=SupportedIndicator.ADX,
            params={"period": 14},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.DataFrame)
        assert "adx" in result.columns
        assert "plus_di" in result.columns
        assert "minus_di" in result.columns

    def test_compute_all_indicators(self, mapper, sample_data):
        """Test computing multiple indicators at once."""
        configs = [
            IndicatorConfig(
                name="sma_fast",
                indicator_type=SupportedIndicator.SMA,
                params={"period": 10},
            ),
            IndicatorConfig(
                name="sma_slow",
                indicator_type=SupportedIndicator.SMA,
                params={"period": 30},
            ),
            IndicatorConfig(
                name="rsi",
                indicator_type=SupportedIndicator.RSI,
                params={"period": 14},
            ),
        ]

        results = mapper.compute_all_indicators(configs, sample_data)

        assert len(results) == 3
        assert "sma_fast" in results
        assert "sma_slow" in results
        assert "rsi" in results

    def test_resolve_param_references(self, mapper, sample_data):
        """Test resolving parameter references."""
        config = IndicatorConfig(
            name="sma",
            indicator_type=SupportedIndicator.SMA,
            params={"period": "params.my_period"},
        )
        strategy_params = {"my_period": 15}

        result = mapper.compute_indicator(config, sample_data, strategy_params)

        assert isinstance(result, pd.Series)
        # Verify correct period was used (14 NaN values for period 15)
        assert result.iloc[:14].isna().all()

    def test_compute_obv(self, mapper, sample_data):
        """Test OBV computation."""
        config = IndicatorConfig(
            name="obv",
            indicator_type=SupportedIndicator.OBV,
            params={},
            source="close",
        )

        result = mapper.compute_indicator(config, sample_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_data)


class TestCrossoverFunctions:
    """Tests for crossover helper functions."""

    def test_compute_crossover(self):
        """Test crossover detection."""
        series1 = pd.Series([1, 2, 3, 4, 3, 2, 3, 4])
        series2 = pd.Series([2, 2, 2, 2, 2, 2, 2, 2])

        result = compute_crossover(series1, series2)

        # Crossover should occur at index 2 (1->2 becomes 3>2)
        assert result.iloc[2] == True
        # And at index 6 (2->3 becomes 3>2)
        assert result.iloc[6] == True

    def test_compute_crossdown(self):
        """Test crossdown detection."""
        series1 = pd.Series([4, 3, 2, 1, 2, 3, 2, 1])
        series2 = pd.Series([2, 2, 2, 2, 2, 2, 2, 2])

        result = compute_crossdown(series1, series2)

        # Crossdown should occur at index 2 (3->2 becomes 2<=2)
        assert result.iloc[2] == True

    def test_crossover_no_crossing(self):
        """Test crossover with no crossings."""
        series1 = pd.Series([1, 1, 1, 1])
        series2 = pd.Series([2, 2, 2, 2])

        result = compute_crossover(series1, series2)

        assert not result.any()
