"""
Data utilities for loading and generating test data.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def load_csv_data(
    path: str,
    date_column: str | None = None,
    date_format: str | None = None,
) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.

    Args:
        path: Path to the CSV file.
        date_column: Name of the date/datetime column. If None, tries common names.
        date_format: Date format string. If None, uses pandas automatic parsing.

    Returns:
        DataFrame with datetime index and OHLCV columns.
    """
    df = pd.read_csv(path)

    # Find and set date column as index
    if date_column is None:
        # Try common date column names
        date_candidates = ["date", "Date", "datetime", "Datetime", "time", "Time", "timestamp"]
        for col in date_candidates:
            if col in df.columns:
                date_column = col
                break

    if date_column and date_column in df.columns:
        if date_format:
            df[date_column] = pd.to_datetime(df[date_column], format=date_format)
        else:
            df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)

    # Normalize column names
    rename_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ("open", "high", "low", "close", "volume", "adj close"):
            rename_map[col] = col_lower

    df = df.rename(columns=rename_map)

    return df


def generate_sample_data(
    n_bars: int = 252,
    start_date: datetime | None = None,
    initial_price: float = 100.0,
    volatility: float = 0.02,
    trend: float = 0.0001,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV data for testing.

    Args:
        n_bars: Number of bars to generate.
        start_date: Starting date. Defaults to 2020-01-01.
        initial_price: Starting price.
        volatility: Daily volatility (standard deviation).
        trend: Daily trend/drift.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with datetime index and OHLCV columns.
    """
    if seed is not None:
        np.random.seed(seed)

    if start_date is None:
        start_date = datetime(2020, 1, 1)

    # Generate dates (skip weekends)
    dates = []
    current_date = start_date
    while len(dates) < n_bars:
        if current_date.weekday() < 5:  # Monday = 0, Friday = 4
            dates.append(current_date)
        current_date += timedelta(days=1)

    # Generate price series using geometric Brownian motion
    returns = np.random.normal(trend, volatility, n_bars)
    close_prices = initial_price * np.exp(np.cumsum(returns))

    # Generate OHLC from close
    # High and Low are random deviations from close
    high_dev = np.abs(np.random.normal(0, volatility / 2, n_bars))
    low_dev = np.abs(np.random.normal(0, volatility / 2, n_bars))

    high = close_prices * (1 + high_dev)
    low = close_prices * (1 - low_dev)

    # Open is previous close with small deviation
    open_prices = np.roll(close_prices, 1) * (1 + np.random.normal(0, volatility / 4, n_bars))
    open_prices[0] = initial_price

    # Ensure OHLC consistency
    high = np.maximum(high, np.maximum(open_prices, close_prices))
    low = np.minimum(low, np.minimum(open_prices, close_prices))

    # Generate volume
    base_volume = 1_000_000
    volume = np.random.lognormal(np.log(base_volume), 0.5, n_bars).astype(int)

    df = pd.DataFrame(
        {
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close_prices,
            "volume": volume,
        },
        index=pd.DatetimeIndex(dates),
    )

    return df


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a DataFrame to have standard OHLCV columns.

    Args:
        df: DataFrame with various column naming conventions.

    Returns:
        DataFrame with lowercase ohlcv columns.
    """
    df = df.copy()

    # Build rename map
    rename_map = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower in ("open", "o"):
            rename_map[col] = "open"
        elif col_lower in ("high", "h"):
            rename_map[col] = "high"
        elif col_lower in ("low", "l"):
            rename_map[col] = "low"
        elif col_lower in ("close", "c", "adj close", "adjusted close"):
            rename_map[col] = "close"
        elif col_lower in ("volume", "v", "vol"):
            rename_map[col] = "volume"

    df = df.rename(columns=rename_map)

    # Ensure volume exists
    if "volume" not in df.columns:
        df["volume"] = 0

    return df[["open", "high", "low", "close", "volume"]]
