"""
bt2vbt - Convert Backtrader strategies to vectorbt signals and compare results.

This package provides tools to:
1. Parse Backtrader strategy classes and extract trading logic
2. Map Backtrader indicators to vectorbt equivalents
3. Generate vectorbt-compatible signals and Python code
4. Run both engines on the same dataset
5. Compare results (signal alignment + metrics differences)

Version 1 supports:
- Indicator-based strategies (SMA, EMA, RSI, MACD, etc.)
- Bar-close execution logic
- Simple order types (market orders at close)
- Single-asset strategies
"""

from bt2vbt.core.converter import StrategyConverter
from bt2vbt.core.strategy_parser import StrategyParser
from bt2vbt.comparison.comparator import StrategyComparator
from bt2vbt.codegen.vbt_generator import VBTCodeGenerator
from bt2vbt.runners.backtrader_runner import BacktraderRunner
from bt2vbt.runners.vectorbt_runner import VectorBTRunner

__version__ = "0.1.0"
__all__ = [
    "StrategyConverter",
    "StrategyParser",
    "StrategyComparator",
    "VBTCodeGenerator",
    "BacktraderRunner",
    "VectorBTRunner",
]
