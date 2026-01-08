"""
Signal extractor for converting parsed trading rules to vectorbt signals.

This module takes parsed strategy rules and computed indicators to generate
boolean signal arrays compatible with vectorbt's from_signals method.
"""

from typing import Any

import pandas as pd

from bt2vbt.core.indicator_mapper import compute_crossdown, compute_crossover
from bt2vbt.core.models import (
    ComparisonOperator,
    ParsedStrategy,
    SignalCondition,
    TradingRule,
    VBTSignals,
)


class SignalExtractor:
    """
    Extract trading signals from parsed strategy rules.

    Converts the declarative trading rules from a ParsedStrategy into
    actual boolean signal arrays that can be used with vectorbt.
    """

    def __init__(self):
        self._indicators: dict[str, pd.Series | pd.DataFrame] = {}
        self._data: pd.DataFrame | None = None
        self._params: dict[str, Any] = {}

    def extract_signals(
        self,
        strategy: ParsedStrategy,
        indicators: dict[str, pd.Series | pd.DataFrame],
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> VBTSignals:
        """
        Extract entry and exit signals from a parsed strategy.

        Args:
            strategy: Parsed strategy with trading rules.
            indicators: Pre-computed indicator values.
            data: OHLCV DataFrame.
            params: Strategy parameters.

        Returns:
            VBTSignals with entry and exit boolean arrays.
        """
        self._indicators = indicators
        self._data = data
        self._params = params or strategy.params

        # Generate entry signals from entry rules
        entries = self._evaluate_rules(strategy.entry_rules)

        # Generate exit signals from exit rules
        exits = self._evaluate_rules(strategy.exit_rules)

        return VBTSignals(entries=entries, exits=exits)

    def _evaluate_rules(self, rules: list[TradingRule]) -> pd.Series:
        """
        Evaluate a list of trading rules to produce a combined signal.

        Multiple rules are OR-ed together (any rule triggering produces a signal).
        Within each rule, conditions are AND-ed together.
        """
        if not rules:
            # No rules = no signals
            return pd.Series(False, index=self._data.index)

        combined = pd.Series(False, index=self._data.index)

        for rule in rules:
            rule_signal = self._evaluate_rule(rule)
            combined = combined | rule_signal

        return combined

    def _evaluate_rule(self, rule: TradingRule) -> pd.Series:
        """
        Evaluate a single trading rule.

        All conditions within a rule are AND-ed together.
        """
        if not rule.conditions:
            return pd.Series(False, index=self._data.index)

        signal = pd.Series(True, index=self._data.index)

        for condition in rule.conditions:
            condition_signal = self._evaluate_condition(condition)
            signal = signal & condition_signal

        return signal

    def _evaluate_condition(self, condition: SignalCondition) -> pd.Series:
        """
        Evaluate a single condition to produce a boolean signal.
        """
        left = self._resolve_operand(condition.left_operand, condition.left_offset)
        right = self._resolve_operand(condition.right_operand, condition.right_offset)

        return self._apply_operator(left, right, condition.operator)

    def _resolve_operand(
        self, operand: str | float, offset: int = 0
    ) -> pd.Series | float:
        """
        Resolve an operand to a Series or scalar value.

        Handles:
        - Numeric constants
        - Indicator references (e.g., 'sma')
        - Indicator sub-fields (e.g., 'macd.signal')
        - Data fields (e.g., 'data.close')
        - Parameter references (e.g., 'params.threshold')
        """
        if isinstance(operand, (int, float)):
            return operand

        if not isinstance(operand, str):
            raise ValueError(f"Invalid operand type: {type(operand)}")

        # Handle parameter references
        if operand.startswith("params."):
            param_name = operand[7:]
            if param_name in self._params:
                return self._params[param_name]
            raise ValueError(f"Unknown parameter: {param_name}")

        # Handle data field references
        if operand.startswith("data.") or operand in (
            "close",
            "open",
            "high",
            "low",
            "volume",
        ):
            field = operand.replace("data.", "")
            series = self._get_data_field(field)
            return self._apply_offset(series, offset)

        # Handle indicator references with sub-fields (e.g., 'macd.signal')
        if "." in operand:
            parts = operand.split(".", 1)
            indicator_name = parts[0]
            sub_field = parts[1]

            if indicator_name in self._indicators:
                indicator = self._indicators[indicator_name]
                if isinstance(indicator, pd.DataFrame) and sub_field in indicator.columns:
                    series = indicator[sub_field]
                    return self._apply_offset(series, offset)
                else:
                    raise ValueError(
                        f"Sub-field '{sub_field}' not found in indicator '{indicator_name}'"
                    )

        # Handle direct indicator references
        if operand in self._indicators:
            indicator = self._indicators[operand]
            if isinstance(indicator, pd.DataFrame):
                # For multi-output indicators, use first column by default
                series = indicator.iloc[:, 0]
            else:
                series = indicator
            return self._apply_offset(series, offset)

        raise ValueError(f"Unable to resolve operand: {operand}")

    def _get_data_field(self, field: str) -> pd.Series:
        """Get a price field from the data DataFrame."""
        field_lower = field.lower()
        if field_lower in self._data.columns:
            return self._data[field_lower]
        # Handle capitalized column names
        field_cap = field.capitalize()
        if field_cap in self._data.columns:
            return self._data[field_cap]
        raise ValueError(f"Data field '{field}' not found")

    def _apply_offset(self, series: pd.Series, offset: int) -> pd.Series:
        """Apply a lookback offset to a series."""
        if offset == 0:
            return series
        elif offset < 0:
            # Negative offset = look back (shift forward)
            return series.shift(-offset)
        else:
            # Positive offset shouldn't happen in typical strategies
            return series.shift(-offset)

    def _apply_operator(
        self,
        left: pd.Series | float,
        right: pd.Series | float,
        operator: ComparisonOperator,
    ) -> pd.Series:
        """Apply a comparison operator to produce a boolean signal."""
        # Ensure at least one operand is a Series
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            # Both are scalars - create constant series
            result = self._compare_scalars(left, right, operator)
            return pd.Series(result, index=self._data.index)

        # Convert scalars to series for comparison
        if isinstance(left, (int, float)):
            left = pd.Series(left, index=self._data.index)
        if isinstance(right, (int, float)):
            right = pd.Series(right, index=self._data.index)

        # Apply the operator
        if operator == ComparisonOperator.GT:
            return left > right
        elif operator == ComparisonOperator.GE:
            return left >= right
        elif operator == ComparisonOperator.LT:
            return left < right
        elif operator == ComparisonOperator.LE:
            return left <= right
        elif operator == ComparisonOperator.EQ:
            return left == right
        elif operator == ComparisonOperator.NE:
            return left != right
        elif operator == ComparisonOperator.CROSS_ABOVE:
            return compute_crossover(left, right)
        elif operator == ComparisonOperator.CROSS_BELOW:
            return compute_crossdown(left, right)
        else:
            raise ValueError(f"Unknown operator: {operator}")

    def _compare_scalars(
        self, left: float, right: float, operator: ComparisonOperator
    ) -> bool:
        """Compare two scalar values."""
        if operator == ComparisonOperator.GT:
            return left > right
        elif operator == ComparisonOperator.GE:
            return left >= right
        elif operator == ComparisonOperator.LT:
            return left < right
        elif operator == ComparisonOperator.LE:
            return left <= right
        elif operator == ComparisonOperator.EQ:
            return left == right
        elif operator == ComparisonOperator.NE:
            return left != right
        else:
            # Crossover operations don't make sense for scalars
            return False
