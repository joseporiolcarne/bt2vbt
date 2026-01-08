"""
Main strategy converter - orchestrates the conversion process.

This module provides the high-level API for converting Backtrader
strategies to vectorbt-compatible format.
"""

from typing import Any

import pandas as pd

import backtrader as bt

from bt2vbt.core.indicator_mapper import IndicatorMapper
from bt2vbt.core.models import ConversionResult, ParsedStrategy, VBTSignals
from bt2vbt.core.signal_extractor import SignalExtractor
from bt2vbt.core.strategy_parser import StrategyParser


class StrategyConverter:
    """
    Convert Backtrader strategies to vectorbt-compatible signals.

    This is the main entry point for the conversion process. It orchestrates
    parsing, indicator mapping, and signal extraction.

    Example:
        >>> converter = StrategyConverter()
        >>> result = converter.convert(MyBTStrategy, data)
        >>> print(result.signals.entries.sum())  # Number of entry signals
    """

    def __init__(self):
        self.parser = StrategyParser()
        self.indicator_mapper = IndicatorMapper()
        self.signal_extractor = SignalExtractor()

    def convert(
        self,
        strategy: type | str,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
        generate_code: bool = False,
    ) -> ConversionResult:
        """
        Convert a Backtrader strategy to vectorbt signals.

        Args:
            strategy: Backtrader strategy class or source code string.
            data: OHLCV DataFrame with datetime index and columns:
                  [open, high, low, close, volume] (case-insensitive).
            params: Override strategy parameters. If None, uses defaults
                    from the strategy class.
            generate_code: If True, generate vectorbt Python code.

        Returns:
            ConversionResult with signals and optional generated code.
        """
        result = ConversionResult(
            parsed_strategy=ParsedStrategy(class_name=""),
            success=True,
        )

        try:
            # Step 1: Parse the strategy
            parsed = self.parser.parse(strategy)
            result.parsed_strategy = parsed

            # Merge params
            effective_params = {**parsed.params, **(params or {})}

            # Check for unsupported features
            if not parsed.is_fully_supported:
                result.warnings.extend(parsed.unsupported_features)
                result.warnings.append(
                    "Strategy contains unsupported features - conversion may be incomplete"
                )

            # Step 2: Normalize data columns
            data = self._normalize_data(data)

            # Step 3: Compute indicators
            indicator_data = self.indicator_mapper.compute_all_indicators(
                parsed.indicators, data, effective_params
            )
            result.indicator_data = indicator_data

            # Step 4: Extract signals
            signals = self.signal_extractor.extract_signals(
                parsed, indicator_data, data, effective_params
            )
            result.signals = signals

            # Step 5: Generate code if requested
            if generate_code:
                from bt2vbt.codegen.vbt_generator import VBTCodeGenerator

                generator = VBTCodeGenerator()
                result.generated_code = generator.generate(parsed, effective_params)

            # Add any warnings from parsing
            result.warnings.extend(parsed.warnings)

        except Exception as e:
            result.success = False
            result.errors.append(str(e))

        return result

    def parse_only(self, strategy: type | str) -> ParsedStrategy:
        """
        Parse a strategy without computing signals.

        Useful for inspection and validation.

        Args:
            strategy: Backtrader strategy class or source code string.

        Returns:
            ParsedStrategy with extracted information.
        """
        return self.parser.parse(strategy)

    def compute_signals(
        self,
        parsed: ParsedStrategy,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> VBTSignals:
        """
        Compute signals from an already-parsed strategy.

        Args:
            parsed: Previously parsed strategy.
            data: OHLCV DataFrame.
            params: Override strategy parameters.

        Returns:
            VBTSignals with entry and exit arrays.
        """
        data = self._normalize_data(data)
        effective_params = {**parsed.params, **(params or {})}

        indicator_data = self.indicator_mapper.compute_all_indicators(
            parsed.indicators, data, effective_params
        )

        return self.signal_extractor.extract_signals(
            parsed, indicator_data, data, effective_params
        )

    def _normalize_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize DataFrame column names to lowercase.
        """
        # Create a copy to avoid modifying the original
        data = data.copy()

        # Normalize column names
        rename_map = {}
        for col in data.columns:
            if col.lower() in ("open", "high", "low", "close", "volume"):
                rename_map[col] = col.lower()

        if rename_map:
            data = data.rename(columns=rename_map)

        return data

    @staticmethod
    def validate_strategy(strategy: type) -> list[str]:
        """
        Validate that a strategy is compatible with conversion.

        Args:
            strategy: Backtrader strategy class.

        Returns:
            List of validation issues (empty if valid).
        """
        issues = []

        if not isinstance(strategy, type):
            issues.append("Strategy must be a class")
            return issues

        if not issubclass(strategy, bt.Strategy):
            issues.append("Strategy must inherit from bt.Strategy")
            return issues

        # Check for unsupported methods
        unsupported_methods = ["notify_order", "notify_trade", "notify_cashvalue"]
        for method in unsupported_methods:
            if hasattr(strategy, method):
                method_obj = getattr(strategy, method)
                # Check if it's overridden (not just inherited)
                if hasattr(method_obj, "__func__"):
                    if method_obj.__func__ is not getattr(bt.Strategy, method, None):
                        issues.append(
                            f"Method '{method}' is overridden - "
                            "order/trade notifications not supported in v1"
                        )

        return issues


def convert_strategy(
    strategy: type | str,
    data: pd.DataFrame,
    params: dict[str, Any] | None = None,
    generate_code: bool = False,
) -> ConversionResult:
    """
    Convenience function for one-off strategy conversion.

    Args:
        strategy: Backtrader strategy class or source code string.
        data: OHLCV DataFrame.
        params: Override strategy parameters.
        generate_code: If True, generate vectorbt Python code.

    Returns:
        ConversionResult with signals and optional generated code.

    Example:
        >>> from bt2vbt import convert_strategy
        >>> result = convert_strategy(MySMAStrategy, df)
        >>> entries = result.signals.entries
    """
    converter = StrategyConverter()
    return converter.convert(strategy, data, params, generate_code)
