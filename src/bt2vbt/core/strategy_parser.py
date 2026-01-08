"""
AST-based parser for Backtrader strategies.

Extracts indicators, parameters, and trading logic from Backtrader strategy classes.
"""

import ast
import inspect
import textwrap
from typing import Any

import backtrader as bt

from bt2vbt.core.models import (
    ComparisonOperator,
    IndicatorConfig,
    OrderType,
    ParsedStrategy,
    PositionAction,
    SignalCondition,
    SupportedIndicator,
    TradingRule,
)


# Mapping from Backtrader indicator names to our SupportedIndicator enum
BT_INDICATOR_MAP: dict[str, SupportedIndicator] = {
    # Moving Averages
    "SMA": SupportedIndicator.SMA,
    "SimpleMovingAverage": SupportedIndicator.SMA,
    "EMA": SupportedIndicator.EMA,
    "ExponentialMovingAverage": SupportedIndicator.EMA,
    "WMA": SupportedIndicator.WMA,
    "WeightedMovingAverage": SupportedIndicator.WMA,
    # Momentum
    "RSI": SupportedIndicator.RSI,
    "RelativeStrengthIndex": SupportedIndicator.RSI,
    "MACD": SupportedIndicator.MACD,
    "MACDHisto": SupportedIndicator.MACD,
    "Stochastic": SupportedIndicator.STOCHASTIC,
    "StochasticFull": SupportedIndicator.STOCHASTIC,
    "ROC": SupportedIndicator.ROC,
    "RateOfChange": SupportedIndicator.ROC,
    "Momentum": SupportedIndicator.MOM,
    # Volatility
    "ATR": SupportedIndicator.ATR,
    "AverageTrueRange": SupportedIndicator.ATR,
    "BollingerBands": SupportedIndicator.BBANDS,
    "BBands": SupportedIndicator.BBANDS,
    "StdDev": SupportedIndicator.STDDEV,
    "StandardDeviation": SupportedIndicator.STDDEV,
    # Volume
    "OBV": SupportedIndicator.OBV,
    "OnBalanceVolume": SupportedIndicator.OBV,
    # Trend
    "ADX": SupportedIndicator.ADX,
    "AverageDirectionalIndex": SupportedIndicator.ADX,
    # Crossover utilities
    "CrossOver": SupportedIndicator.CROSSOVER,
    "CrossDown": SupportedIndicator.CROSSDOWN,
}


class StrategyParser:
    """
    Parse Backtrader strategy classes to extract conversion-relevant information.

    Supports both class objects and source code strings.
    """

    def __init__(self):
        self._current_strategy: ParsedStrategy | None = None
        self._indicator_vars: dict[str, str] = {}  # var_name -> indicator_type
        self._data_aliases: dict[str, str] = {}  # Track data aliases

    def parse(self, strategy: type | str) -> ParsedStrategy:
        """
        Parse a Backtrader strategy.

        Args:
            strategy: Either a Backtrader strategy class or source code string.

        Returns:
            ParsedStrategy with extracted information.
        """
        if isinstance(strategy, str):
            return self._parse_source(strategy)
        elif isinstance(strategy, type) and issubclass(strategy, bt.Strategy):
            return self._parse_class(strategy)
        else:
            raise TypeError(f"Expected bt.Strategy subclass or source code, got {type(strategy)}")

    def _parse_class(self, strategy_class: type) -> ParsedStrategy:
        """Parse a Backtrader strategy class object."""
        source = inspect.getsource(strategy_class)
        # Dedent in case the class is nested
        source = textwrap.dedent(source)

        result = self._parse_source(source)
        result.class_name = strategy_class.__name__

        # Extract params from the class directly (more reliable)
        if hasattr(strategy_class, "params"):
            params_tuple = getattr(strategy_class, "params", ())
            if isinstance(params_tuple, tuple):
                for i in range(0, len(params_tuple), 2):
                    if i + 1 < len(params_tuple):
                        result.params[params_tuple[i]] = params_tuple[i + 1]

        return result

    def _parse_source(self, source: str) -> ParsedStrategy:
        """Parse strategy from source code string."""
        tree = ast.parse(source)
        self._current_strategy = ParsedStrategy(class_name="UnknownStrategy", source_code=source)
        self._indicator_vars = {}
        self._data_aliases = {}

        # Find class definition
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                self._current_strategy.class_name = node.name
                self._parse_class_body(node)
                break

        return self._current_strategy

    def _parse_class_body(self, class_node: ast.ClassDef):
        """Parse the body of a strategy class."""
        for node in class_node.body:
            if isinstance(node, ast.Assign):
                self._parse_class_assignment(node)
            elif isinstance(node, ast.FunctionDef):
                if node.name == "__init__":
                    self._parse_init_method(node)
                elif node.name == "next":
                    self._parse_next_method(node)

    def _parse_class_assignment(self, node: ast.Assign):
        """Parse class-level assignments (e.g., params)."""
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "params":
                self._parse_params(node.value)

    def _parse_params(self, value_node: ast.expr):
        """Parse the params tuple or dict."""
        if isinstance(value_node, ast.Tuple):
            # params = ('period', 20, 'threshold', 30)
            elements = value_node.elts
            for i in range(0, len(elements) - 1, 2):
                key_node = elements[i]
                val_node = elements[i + 1]
                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                    key = key_node.value
                    val = self._extract_constant(val_node)
                    if val is not None:
                        self._current_strategy.params[key] = val

        elif isinstance(value_node, ast.Dict):
            # params = {'period': 20, 'threshold': 30}
            for key_node, val_node in zip(value_node.keys, value_node.values):
                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                    key = key_node.value
                    val = self._extract_constant(val_node)
                    if val is not None:
                        self._current_strategy.params[key] = val

    def _parse_init_method(self, node: ast.FunctionDef):
        """Parse __init__ method to extract indicator definitions."""
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                self._parse_indicator_assignment(stmt)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                # Handle indicator assignment without storing (rare)
                pass

    def _parse_indicator_assignment(self, node: ast.Assign):
        """Parse an assignment that might be an indicator definition."""
        if not node.targets:
            return

        target = node.targets[0]

        # Handle self.indicator_name = bt.indicators.SMA(...)
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            if target.value.id == "self":
                var_name = target.attr
                indicator_config = self._parse_indicator_call(node.value, var_name)
                if indicator_config:
                    self._current_strategy.indicators.append(indicator_config)
                    self._indicator_vars[var_name] = indicator_config.indicator_type.value

    def _parse_indicator_call(
        self, node: ast.expr, var_name: str
    ) -> IndicatorConfig | None:
        """Parse an indicator instantiation call."""
        if not isinstance(node, ast.Call):
            return None

        # Get the indicator class name
        indicator_name = self._get_indicator_name(node.func)
        if not indicator_name:
            return None

        # Check if it's a supported indicator
        indicator_type = BT_INDICATOR_MAP.get(indicator_name)
        if not indicator_type:
            self._current_strategy.unsupported_features.append(
                f"Unsupported indicator: {indicator_name}"
            )
            return None

        # Parse indicator parameters
        params = self._parse_indicator_params(node)
        source = self._determine_data_source(node)

        return IndicatorConfig(
            name=var_name,
            indicator_type=indicator_type,
            params=params,
            source=source,
        )

    def _get_indicator_name(self, func_node: ast.expr) -> str | None:
        """Extract the indicator class name from a call node."""
        if isinstance(func_node, ast.Attribute):
            # bt.indicators.SMA or bt.ind.SMA
            return func_node.attr
        elif isinstance(func_node, ast.Name):
            # Direct name (imported indicator)
            return func_node.id
        return None

    def _parse_indicator_params(self, call_node: ast.Call) -> dict[str, Any]:
        """Parse keyword arguments to an indicator."""
        params = {}
        for keyword in call_node.keywords:
            if keyword.arg:
                val = self._extract_constant(keyword.value)
                if val is not None:
                    params[keyword.arg] = val
                elif isinstance(keyword.value, ast.Attribute):
                    # self.params.period -> reference to param
                    params[keyword.arg] = f"params.{keyword.value.attr}"
        return params

    def _determine_data_source(self, call_node: ast.Call) -> str:
        """Determine which price series the indicator uses."""
        if call_node.args:
            first_arg = call_node.args[0]
            if isinstance(first_arg, ast.Attribute):
                # self.data.close, self.data0.close, etc.
                if first_arg.attr in ("close", "open", "high", "low", "volume"):
                    return first_arg.attr
        return "close"  # Default

    def _parse_next_method(self, node: ast.FunctionDef):
        """Parse the next() method to extract trading rules."""
        for stmt in node.body:
            self._parse_next_statement(stmt)

    def _parse_next_statement(self, stmt: ast.stmt):
        """Parse a statement in the next() method."""
        if isinstance(stmt, ast.If):
            self._parse_if_statement(stmt)
        elif isinstance(stmt, ast.Expr):
            # Direct buy/sell without condition (unusual but possible)
            pass

    def _parse_if_statement(self, node: ast.If):
        """Parse an if statement that might contain trading logic."""
        # Extract conditions
        conditions = self._parse_condition(node.test)

        # Look for buy/sell calls in the body
        for stmt in node.body:
            action = self._find_order_action(stmt)
            if action:
                rule = TradingRule(
                    conditions=conditions,
                    action=action,
                    order_type=OrderType.MARKET,
                )
                if action == PositionAction.BUY:
                    self._current_strategy.entry_rules.append(rule)
                else:
                    self._current_strategy.exit_rules.append(rule)

        # Handle elif/else
        for elif_stmt in node.orelse:
            if isinstance(elif_stmt, ast.If):
                self._parse_if_statement(elif_stmt)
            else:
                self._parse_next_statement(elif_stmt)

    def _parse_condition(self, node: ast.expr) -> list[SignalCondition]:
        """Parse a condition expression into SignalConditions."""
        conditions = []

        if isinstance(node, ast.BoolOp):
            # Handle 'and' / 'or' operations
            if isinstance(node.op, ast.And):
                for value in node.values:
                    conditions.extend(self._parse_condition(value))
            elif isinstance(node.op, ast.Or):
                # OR is more complex - for v1, we'll treat it as a warning
                self._current_strategy.warnings.append(
                    "OR conditions are simplified - may affect signal accuracy"
                )
                conditions.extend(self._parse_condition(node.values[0]))

        elif isinstance(node, ast.Compare):
            condition = self._parse_comparison(node)
            if condition:
                conditions.append(condition)

        elif isinstance(node, ast.Call):
            # CrossOver/CrossDown calls
            condition = self._parse_crossover_call(node)
            if condition:
                conditions.append(condition)

        elif isinstance(node, ast.Subscript):
            # Direct indicator value as condition (truthy check)
            operand = self._extract_operand(node)
            if operand:
                conditions.append(
                    SignalCondition(
                        left_operand=operand,
                        operator=ComparisonOperator.GT,
                        right_operand=0.0,
                    )
                )

        return conditions

    def _parse_comparison(self, node: ast.Compare) -> SignalCondition | None:
        """Parse a comparison expression."""
        if len(node.ops) != 1 or len(node.comparators) != 1:
            self._current_strategy.warnings.append(
                "Chained comparisons simplified to first comparison"
            )

        left = self._extract_operand(node.left)
        right = self._extract_operand(node.comparators[0])
        op = self._map_comparison_op(node.ops[0])

        left_offset = self._extract_offset(node.left)
        right_offset = self._extract_offset(node.comparators[0])

        if left and right and op:
            return SignalCondition(
                left_operand=left,
                operator=op,
                right_operand=right,
                left_offset=left_offset,
                right_offset=right_offset,
            )
        return None

    def _parse_crossover_call(self, node: ast.Call) -> SignalCondition | None:
        """Parse bt.CrossOver or bt.CrossDown calls."""
        func_name = self._get_indicator_name(node.func)
        if func_name not in ("CrossOver", "CrossDown"):
            return None

        if len(node.args) < 2:
            return None

        left = self._extract_operand(node.args[0])
        right = self._extract_operand(node.args[1])

        if left and right:
            op = (
                ComparisonOperator.CROSS_ABOVE
                if func_name == "CrossOver"
                else ComparisonOperator.CROSS_BELOW
            )
            return SignalCondition(
                left_operand=left,
                operator=op,
                right_operand=right,
            )
        return None

    def _extract_operand(self, node: ast.expr) -> str | float | None:
        """Extract an operand from an expression."""
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Subscript):
            # self.sma[0], self.data.close[0], etc.
            return self._extract_subscript_operand(node)

        if isinstance(node, ast.Attribute):
            # self.sma, self.data.close
            return self._extract_attribute_chain(node)

        if isinstance(node, ast.Name):
            return node.id

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            # Negative number
            inner = self._extract_operand(node.operand)
            if isinstance(inner, (int, float)):
                return -inner

        return None

    def _extract_subscript_operand(self, node: ast.Subscript) -> str | None:
        """Extract operand from subscript like self.sma[0]."""
        base = self._extract_attribute_chain(node.value)
        return base

    def _extract_attribute_chain(self, node: ast.expr) -> str | None:
        """Extract the full attribute chain, resolving self references."""
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return node.attr
            elif isinstance(node.value, ast.Attribute):
                parent = self._extract_attribute_chain(node.value)
                if parent:
                    return f"{parent}.{node.attr}"
        elif isinstance(node, ast.Name):
            return node.id
        return None

    def _extract_offset(self, node: ast.expr) -> int:
        """Extract the lookback offset from a subscript."""
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant):
                val = node.slice.value
                if isinstance(val, int):
                    return val
            elif isinstance(node.slice, ast.UnaryOp) and isinstance(node.slice.op, ast.USub):
                if isinstance(node.slice.operand, ast.Constant):
                    return -node.slice.operand.value
        return 0

    def _map_comparison_op(self, op: ast.cmpop) -> ComparisonOperator | None:
        """Map AST comparison operator to our enum."""
        mapping = {
            ast.Gt: ComparisonOperator.GT,
            ast.GtE: ComparisonOperator.GE,
            ast.Lt: ComparisonOperator.LT,
            ast.LtE: ComparisonOperator.LE,
            ast.Eq: ComparisonOperator.EQ,
            ast.NotEq: ComparisonOperator.NE,
        }
        return mapping.get(type(op))

    def _find_order_action(self, stmt: ast.stmt) -> PositionAction | None:
        """Find buy/sell/close calls in a statement."""
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute):
                if isinstance(call.func.value, ast.Name) and call.func.value.id == "self":
                    method = call.func.attr
                    if method == "buy":
                        return PositionAction.BUY
                    elif method == "sell":
                        return PositionAction.SELL
                    elif method == "close":
                        return PositionAction.CLOSE
        return None

    def _extract_constant(self, node: ast.expr) -> Any:
        """Extract a constant value from an AST node."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Num):  # Python 3.7 compatibility
            return node.n
        if isinstance(node, ast.Str):  # Python 3.7 compatibility
            return node.s
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self._extract_constant(node.operand)
            if isinstance(inner, (int, float)):
                return -inner
        return None
