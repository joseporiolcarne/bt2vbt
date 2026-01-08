"""Data models for strategy parsing and conversion."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SupportedIndicator(Enum):
    """Indicators supported for conversion in v1."""

    # Moving Averages
    SMA = "sma"
    EMA = "ema"
    WMA = "wma"

    # Momentum
    RSI = "rsi"
    MACD = "macd"
    STOCHASTIC = "stochastic"
    ROC = "roc"
    MOM = "momentum"

    # Volatility
    ATR = "atr"
    BBANDS = "bollinger_bands"
    STDDEV = "stddev"

    # Volume
    OBV = "obv"

    # Trend
    ADX = "adx"

    # Price-based (pseudo-indicators)
    CROSSOVER = "crossover"
    CROSSDOWN = "crossdown"


class OrderType(Enum):
    """Order types supported in v1."""

    MARKET = "market"
    # Future versions may add LIMIT, STOP, etc.


class PositionAction(Enum):
    """Position actions that can be taken."""

    BUY = "buy"
    SELL = "sell"
    CLOSE = "close"


class ComparisonOperator(Enum):
    """Comparison operators for signal conditions."""

    GT = ">"
    GE = ">="
    LT = "<"
    LE = "<="
    EQ = "=="
    NE = "!="
    CROSS_ABOVE = "cross_above"
    CROSS_BELOW = "cross_below"


@dataclass
class IndicatorConfig:
    """Configuration for a single indicator."""

    name: str  # Variable name in the strategy
    indicator_type: SupportedIndicator
    params: dict[str, Any] = field(default_factory=dict)
    source: str = "close"  # Which price series to use (close, high, low, etc.)

    def __repr__(self) -> str:
        return f"IndicatorConfig({self.name}: {self.indicator_type.value}, params={self.params})"


@dataclass
class SignalCondition:
    """A single condition that contributes to a trading signal."""

    left_operand: str  # Indicator name or price field
    operator: ComparisonOperator
    right_operand: str | float  # Another indicator, price field, or constant
    left_offset: int = 0  # Lookback offset (0 = current bar, -1 = previous bar)
    right_offset: int = 0

    def __repr__(self) -> str:
        left = f"{self.left_operand}[{self.left_offset}]" if self.left_offset else self.left_operand
        right = (
            f"{self.right_operand}[{self.right_offset}]"
            if isinstance(self.right_operand, str) and self.right_offset
            else self.right_operand
        )
        return f"SignalCondition({left} {self.operator.value} {right})"


@dataclass
class TradingRule:
    """A complete trading rule with conditions and action."""

    conditions: list[SignalCondition]  # AND-ed together
    action: PositionAction
    order_type: OrderType = OrderType.MARKET
    size: float | str | None = None  # None = all-in, str = reference to param

    def __repr__(self) -> str:
        conds = " AND ".join(str(c) for c in self.conditions)
        return f"TradingRule({conds} -> {self.action.value})"


@dataclass
class ParsedStrategy:
    """Result of parsing a Backtrader strategy."""

    class_name: str
    indicators: list[IndicatorConfig] = field(default_factory=list)
    entry_rules: list[TradingRule] = field(default_factory=list)  # Buy/long entry
    exit_rules: list[TradingRule] = field(default_factory=list)  # Sell/close
    params: dict[str, Any] = field(default_factory=dict)
    source_code: str | None = None

    # Parsing metadata
    warnings: list[str] = field(default_factory=list)
    unsupported_features: list[str] = field(default_factory=list)

    @property
    def is_fully_supported(self) -> bool:
        """Check if all strategy features are supported for conversion."""
        return len(self.unsupported_features) == 0

    def __repr__(self) -> str:
        return (
            f"ParsedStrategy({self.class_name}, "
            f"indicators={len(self.indicators)}, "
            f"entry_rules={len(self.entry_rules)}, "
            f"exit_rules={len(self.exit_rules)})"
        )


@dataclass
class VBTSignals:
    """Vectorbt-compatible signal arrays."""

    entries: Any  # pd.Series of booleans
    exits: Any  # pd.Series of booleans
    # For more complex strategies, we might have:
    # short_entries: Any = None
    # short_exits: Any = None

    def __repr__(self) -> str:
        entry_count = self.entries.sum() if self.entries is not None else 0
        exit_count = self.exits.sum() if self.exits is not None else 0
        return f"VBTSignals(entries={entry_count}, exits={exit_count})"


@dataclass
class ConversionResult:
    """Result of converting a Backtrader strategy to vectorbt."""

    parsed_strategy: ParsedStrategy
    signals: VBTSignals | None = None
    generated_code: str | None = None
    indicator_data: dict[str, Any] = field(default_factory=dict)

    # Conversion metadata
    success: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        status = "success" if self.success else "failed"
        return f"ConversionResult({self.parsed_strategy.class_name}, {status})"


@dataclass
class BacktestMetrics:
    """Common backtesting metrics for comparison."""

    total_return: float
    sharpe_ratio: float | None
    sortino_ratio: float | None
    max_drawdown: float
    win_rate: float
    total_trades: int
    profit_factor: float | None

    # Additional metrics
    avg_trade_return: float | None = None
    avg_win: float | None = None
    avg_loss: float | None = None
    exposure_time: float | None = None  # Percentage of time in market

    def __repr__(self) -> str:
        return (
            f"BacktestMetrics(return={self.total_return:.2%}, "
            f"sharpe={self.sharpe_ratio}, trades={self.total_trades})"
        )


@dataclass
class ComparisonResult:
    """Result of comparing Backtrader and vectorbt execution."""

    # Signal comparison
    entry_signal_match_rate: float  # 0.0 to 1.0
    exit_signal_match_rate: float
    signal_timing_diffs: list[int]  # List of bar differences where signals differ

    # Metrics comparison
    bt_metrics: BacktestMetrics
    vbt_metrics: BacktestMetrics
    metrics_diff: dict[str, float]  # Percentage difference for each metric

    # Trade-level comparison
    trade_count_diff: int
    trades_matched: int
    trades_bt_only: int
    trades_vbt_only: int

    # Overall assessment
    signals_aligned: bool  # True if signals match within tolerance
    metrics_aligned: bool  # True if metrics match within tolerance

    def __repr__(self) -> str:
        return (
            f"ComparisonResult(signal_match={self.entry_signal_match_rate:.1%}, "
            f"metrics_aligned={self.metrics_aligned})"
        )
