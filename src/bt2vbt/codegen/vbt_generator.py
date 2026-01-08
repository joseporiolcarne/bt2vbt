"""
Generate vectorbt Python code from parsed Backtrader strategies.

This module produces standalone Python code that replicates the strategy
logic using vectorbt's native functions.
"""

from typing import Any

from jinja2 import Template

from bt2vbt.core.models import (
    ComparisonOperator,
    IndicatorConfig,
    ParsedStrategy,
    SignalCondition,
    SupportedIndicator,
    TradingRule,
)


# Template for generated vectorbt code
VBT_CODE_TEMPLATE = '''"""
Vectorbt strategy: {{ strategy_name }}

Auto-generated from Backtrader strategy by bt2vbt.
"""

import pandas as pd
import numpy as np
import vectorbt as vbt


def compute_indicators(data: pd.DataFrame, params: dict) -> dict:
    """Compute all indicators for the strategy."""
    indicators = {}

{% for indicator in indicators %}
    # {{ indicator.name }}: {{ indicator.indicator_type.value }}
{{ indicator.code }}

{% endfor %}
    return indicators


def compute_crossover(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """Compute crossover signal (series1 crosses above series2)."""
    above = series1 > series2
    prev_above = above.shift(1).fillna(False)
    return above & ~prev_above


def compute_crossdown(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """Compute crossdown signal (series1 crosses below series2)."""
    below = series1 < series2
    prev_below = below.shift(1).fillna(False)
    return below & ~prev_below


def generate_signals(data: pd.DataFrame, params: dict | None = None) -> tuple[pd.Series, pd.Series]:
    """
    Generate entry and exit signals.

    Args:
        data: OHLCV DataFrame with datetime index.
        params: Strategy parameters (uses defaults if None).

    Returns:
        Tuple of (entries, exits) as boolean Series.
    """
    # Default parameters
    if params is None:
        params = {{ default_params }}

    # Normalize column names
    data = data.copy()
    data.columns = [c.lower() for c in data.columns]

    # Compute indicators
    indicators = compute_indicators(data, params)

    # Entry conditions
{{ entry_logic }}

    # Exit conditions
{{ exit_logic }}

    return entries, exits


def run_backtest(
    data: pd.DataFrame,
    params: dict | None = None,
    init_cash: float = 10000.0,
    fees: float = 0.001,
) -> vbt.Portfolio:
    """
    Run the vectorbt backtest.

    Args:
        data: OHLCV DataFrame.
        params: Strategy parameters.
        init_cash: Initial cash amount.
        fees: Trading fees as a fraction.

    Returns:
        vectorbt Portfolio object.
    """
    entries, exits = generate_signals(data, params)

    portfolio = vbt.Portfolio.from_signals(
        close=data["close"] if "close" in data.columns else data["Close"],
        entries=entries,
        exits=exits,
        init_cash=init_cash,
        fees=fees,
        freq="1D",  # Adjust based on your data frequency
    )

    return portfolio


if __name__ == "__main__":
    # Example usage
    import yfinance as yf

    # Download sample data
    data = yf.download("SPY", start="2020-01-01", end="2023-12-31")

    # Run backtest
    portfolio = run_backtest(data, init_cash=10000)

    # Print results
    print(f"Total Return: {portfolio.total_return():.2%}")
    print(f"Sharpe Ratio: {portfolio.sharpe_ratio():.2f}")
    print(f"Max Drawdown: {portfolio.max_drawdown():.2%}")
    print(f"Total Trades: {portfolio.stats()['Total Trades']}")
'''


class VBTCodeGenerator:
    """
    Generate vectorbt Python code from parsed Backtrader strategies.

    The generated code is standalone and can be run independently of bt2vbt.
    """

    def __init__(self):
        self._template = Template(VBT_CODE_TEMPLATE)

    def generate(
        self, strategy: ParsedStrategy, params: dict[str, Any] | None = None
    ) -> str:
        """
        Generate vectorbt Python code for a parsed strategy.

        Args:
            strategy: Parsed strategy definition.
            params: Strategy parameters to embed as defaults.

        Returns:
            Complete Python source code as a string.
        """
        effective_params = {**strategy.params, **(params or {})}

        # Generate indicator code
        indicator_code = [
            self._generate_indicator_code(ind) for ind in strategy.indicators
        ]

        # Generate entry/exit logic
        entry_logic = self._generate_signal_logic(strategy.entry_rules, "entries")
        exit_logic = self._generate_signal_logic(strategy.exit_rules, "exits")

        return self._template.render(
            strategy_name=strategy.class_name,
            indicators=indicator_code,
            default_params=repr(effective_params),
            entry_logic=entry_logic,
            exit_logic=exit_logic,
        )

    def _generate_indicator_code(self, config: IndicatorConfig) -> dict:
        """Generate Python code for a single indicator."""
        code_generators = {
            SupportedIndicator.SMA: self._gen_sma,
            SupportedIndicator.EMA: self._gen_ema,
            SupportedIndicator.WMA: self._gen_wma,
            SupportedIndicator.RSI: self._gen_rsi,
            SupportedIndicator.MACD: self._gen_macd,
            SupportedIndicator.STOCHASTIC: self._gen_stochastic,
            SupportedIndicator.ROC: self._gen_roc,
            SupportedIndicator.MOM: self._gen_momentum,
            SupportedIndicator.ATR: self._gen_atr,
            SupportedIndicator.BBANDS: self._gen_bbands,
            SupportedIndicator.STDDEV: self._gen_stddev,
            SupportedIndicator.OBV: self._gen_obv,
            SupportedIndicator.ADX: self._gen_adx,
        }

        generator = code_generators.get(config.indicator_type)
        if generator:
            code = generator(config)
        else:
            code = f"    # Unsupported indicator: {config.indicator_type.value}\n"
            code += f"    indicators['{config.name}'] = None"

        return {
            "name": config.name,
            "indicator_type": config.indicator_type,
            "code": code,
        }

    def _get_source(self, config: IndicatorConfig) -> str:
        """Get the source series reference."""
        return f"data['{config.source}']"

    def _get_param(self, config: IndicatorConfig, name: str, default: Any) -> str:
        """Get a parameter reference or default value."""
        if name in config.params:
            val = config.params[name]
            if isinstance(val, str) and val.startswith("params."):
                return f"params.get('{val[7:]}', {default})"
            return repr(val)
        return repr(default)

    def _gen_sma(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 20)
        return f"    indicators['{config.name}'] = {self._get_source(config)}.rolling(window={period}).mean()"

    def _gen_ema(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 20)
        return f"    indicators['{config.name}'] = {self._get_source(config)}.ewm(span={period}, adjust=False).mean()"

    def _gen_wma(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 20)
        lines = [
            f"    _period = {period}",
            f"    _weights = np.arange(1, _period + 1)",
            f"    indicators['{config.name}'] = {self._get_source(config)}.rolling(window=_period).apply(",
            "        lambda x: np.dot(x, _weights) / _weights.sum(), raw=True",
            "    )",
        ]
        return "\n".join(lines)

    def _gen_rsi(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 14)
        lines = [
            f"    _delta = {self._get_source(config)}.diff()",
            "    _gain = _delta.where(_delta > 0, 0.0)",
            "    _loss = (-_delta).where(_delta < 0, 0.0)",
            f"    _avg_gain = _gain.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean()",
            f"    _avg_loss = _loss.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean()",
            "    _rs = _avg_gain / _avg_loss",
            f"    indicators['{config.name}'] = 100 - (100 / (1 + _rs))",
        ]
        return "\n".join(lines)

    def _gen_macd(self, config: IndicatorConfig) -> str:
        me1 = self._get_param(config, "period_me1", 12)
        me2 = self._get_param(config, "period_me2", 26)
        signal = self._get_param(config, "period_signal", 9)
        src = self._get_source(config)
        lines = [
            f"    _ema_fast = {src}.ewm(span={me1}, adjust=False).mean()",
            f"    _ema_slow = {src}.ewm(span={me2}, adjust=False).mean()",
            "    _macd_line = _ema_fast - _ema_slow",
            f"    _signal_line = _macd_line.ewm(span={signal}, adjust=False).mean()",
            "    _histogram = _macd_line - _signal_line",
            f"    indicators['{config.name}'] = pd.DataFrame({{'macd': _macd_line, 'signal': _signal_line, 'histogram': _histogram}})",
        ]
        return "\n".join(lines)

    def _gen_stochastic(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 14)
        period_d = self._get_param(config, "period_dfast", 3)
        lines = [
            f"    _low_min = data['low'].rolling(window={period}).min()",
            f"    _high_max = data['high'].rolling(window={period}).max()",
            f"    _k = 100 * ({self._get_source(config)} - _low_min) / (_high_max - _low_min)",
            f"    _d = _k.rolling(window={period_d}).mean()",
            f"    indicators['{config.name}'] = pd.DataFrame({{'k': _k, 'd': _d}})",
        ]
        return "\n".join(lines)

    def _gen_roc(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 12)
        return f"    indicators['{config.name}'] = {self._get_source(config)}.pct_change(periods={period}) * 100"

    def _gen_momentum(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 12)
        return f"    indicators['{config.name}'] = {self._get_source(config)}.diff(periods={period})"

    def _gen_atr(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 14)
        lines = [
            "    _prev_close = data['close'].shift(1)",
            "    _tr1 = data['high'] - data['low']",
            "    _tr2 = (data['high'] - _prev_close).abs()",
            "    _tr3 = (data['low'] - _prev_close).abs()",
            "    _tr = pd.concat([_tr1, _tr2, _tr3], axis=1).max(axis=1)",
            f"    indicators['{config.name}'] = _tr.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean()",
        ]
        return "\n".join(lines)

    def _gen_bbands(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 20)
        dev = self._get_param(config, "devfactor", 2.0)
        src = self._get_source(config)
        lines = [
            f"    _mid = {src}.rolling(window={period}).mean()",
            f"    _std = {src}.rolling(window={period}).std()",
            f"    _top = _mid + (_std * {dev})",
            f"    _bot = _mid - (_std * {dev})",
            f"    indicators['{config.name}'] = pd.DataFrame({{'mid': _mid, 'top': _top, 'bot': _bot}})",
        ]
        return "\n".join(lines)

    def _gen_stddev(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 20)
        return f"    indicators['{config.name}'] = {self._get_source(config)}.rolling(window={period}).std()"

    def _gen_obv(self, config: IndicatorConfig) -> str:
        lines = [
            "    _sign = np.sign(data['close'].diff())",
            "    _sign.iloc[0] = 0",
            f"    indicators['{config.name}'] = (_sign * data['volume']).cumsum()",
        ]
        return "\n".join(lines)

    def _gen_adx(self, config: IndicatorConfig) -> str:
        period = self._get_param(config, "period", 14)
        lines = [
            "    _prev_close = data['close'].shift(1)",
            "    _tr = pd.concat([",
            "        data['high'] - data['low'],",
            "        (data['high'] - _prev_close).abs(),",
            "        (data['low'] - _prev_close).abs()",
            "    ], axis=1).max(axis=1)",
            "    _up_move = data['high'].diff()",
            "    _down_move = -data['low'].diff()",
            "    _plus_dm = np.where((_up_move > _down_move) & (_up_move > 0), _up_move, 0.0)",
            "    _minus_dm = np.where((_down_move > _up_move) & (_down_move > 0), _down_move, 0.0)",
            "    _plus_dm = pd.Series(_plus_dm, index=data.index)",
            "    _minus_dm = pd.Series(_minus_dm, index=data.index)",
            f"    _atr = _tr.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean()",
            f"    _plus_di = 100 * _plus_dm.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean() / _atr",
            f"    _minus_di = 100 * _minus_dm.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean() / _atr",
            "    _dx = 100 * (_plus_di - _minus_di).abs() / (_plus_di + _minus_di)",
            f"    _adx = _dx.ewm(alpha=1/{period}, min_periods={period}, adjust=False).mean()",
            f"    indicators['{config.name}'] = pd.DataFrame({{'adx': _adx, 'plus_di': _plus_di, 'minus_di': _minus_di}})",
        ]
        return "\n".join(lines)

    def _generate_signal_logic(
        self, rules: list[TradingRule], var_name: str
    ) -> str:
        """Generate Python code for entry or exit signal logic."""
        if not rules:
            return f"    {var_name} = pd.Series(False, index=data.index)"

        lines = []
        for i, rule in enumerate(rules):
            rule_var = f"_rule_{i}"
            rule_code = self._generate_rule_code(rule, rule_var)
            lines.append(rule_code)

        # Combine rules with OR
        rule_vars = [f"_rule_{i}" for i in range(len(rules))]
        if len(rule_vars) == 1:
            lines.append(f"    {var_name} = {rule_vars[0]}")
        else:
            combined = " | ".join(rule_vars)
            lines.append(f"    {var_name} = {combined}")

        return "\n".join(lines)

    def _generate_rule_code(self, rule: TradingRule, var_name: str) -> str:
        """Generate code for a single trading rule."""
        if not rule.conditions:
            return f"    {var_name} = pd.Series(False, index=data.index)"

        condition_codes = []
        for i, cond in enumerate(rule.conditions):
            cond_code = self._generate_condition_code(cond, f"_cond_{var_name}_{i}")
            condition_codes.append(cond_code)

        # Combine conditions with AND
        cond_vars = [f"_cond_{var_name}_{i}" for i in range(len(rule.conditions))]
        lines = condition_codes
        if len(cond_vars) == 1:
            lines.append(f"    {var_name} = {cond_vars[0]}")
        else:
            combined = " & ".join(cond_vars)
            lines.append(f"    {var_name} = {combined}")

        return "\n".join(lines)

    def _generate_condition_code(
        self, cond: SignalCondition, var_name: str
    ) -> str:
        """Generate code for a single condition."""
        left = self._operand_to_code(cond.left_operand, cond.left_offset)
        right = self._operand_to_code(cond.right_operand, cond.right_offset)

        if cond.operator == ComparisonOperator.CROSS_ABOVE:
            return f"    {var_name} = compute_crossover({left}, {right})"
        elif cond.operator == ComparisonOperator.CROSS_BELOW:
            return f"    {var_name} = compute_crossdown({left}, {right})"
        else:
            op = self._operator_to_code(cond.operator)
            return f"    {var_name} = {left} {op} {right}"

    def _operand_to_code(self, operand: str | float, offset: int = 0) -> str:
        """Convert an operand to Python code."""
        if isinstance(operand, (int, float)):
            return repr(operand)

        # Handle data fields
        if operand in ("close", "open", "high", "low", "volume"):
            expr = f"data['{operand}']"
        elif operand.startswith("data."):
            field = operand.replace("data.", "")
            expr = f"data['{field}']"
        # Handle indicator sub-fields
        elif "." in operand:
            parts = operand.split(".", 1)
            expr = f"indicators['{parts[0]}']['{parts[1]}']"
        # Handle direct indicator reference
        else:
            expr = f"indicators['{operand}']"

        # Apply offset
        if offset != 0:
            expr = f"{expr}.shift({-offset})"

        return expr

    def _operator_to_code(self, op: ComparisonOperator) -> str:
        """Convert comparison operator to Python code."""
        mapping = {
            ComparisonOperator.GT: ">",
            ComparisonOperator.GE: ">=",
            ComparisonOperator.LT: "<",
            ComparisonOperator.LE: "<=",
            ComparisonOperator.EQ: "==",
            ComparisonOperator.NE: "!=",
        }
        return mapping.get(op, "==")
