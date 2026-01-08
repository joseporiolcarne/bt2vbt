"""Pytest configuration and fixtures for bt2vbt tests."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from bt2vbt.utils.data_utils import generate_sample_data


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Generate sample OHLCV data for testing."""
    return generate_sample_data(n_bars=252, seed=42)


@pytest.fixture
def short_data() -> pd.DataFrame:
    """Generate shorter sample data for quick tests."""
    return generate_sample_data(n_bars=100, seed=42)


@pytest.fixture
def trending_data() -> pd.DataFrame:
    """Generate uptrending sample data."""
    return generate_sample_data(n_bars=252, seed=42, trend=0.001)


@pytest.fixture
def volatile_data() -> pd.DataFrame:
    """Generate volatile sample data."""
    return generate_sample_data(n_bars=252, seed=42, volatility=0.04)


@pytest.fixture
def sample_sma_strategy():
    """Return SMA crossover strategy class."""
    from tests.strategies.sample_strategies import SMACrossStrategy
    return SMACrossStrategy


@pytest.fixture
def sample_rsi_strategy():
    """Return RSI strategy class."""
    from tests.strategies.sample_strategies import RSIStrategy
    return RSIStrategy


@pytest.fixture
def sample_macd_strategy():
    """Return MACD strategy class."""
    from tests.strategies.sample_strategies import MACDStrategy
    return MACDStrategy


@pytest.fixture
def sample_bbands_strategy():
    """Return Bollinger Band strategy class."""
    from tests.strategies.sample_strategies import BollingerBandStrategy
    return BollingerBandStrategy
