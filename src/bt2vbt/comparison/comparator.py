"""
Strategy comparison - compare Backtrader and vectorbt execution results.

This module provides the main comparison functionality for validating
that converted strategies produce equivalent results.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

import backtrader as bt

from bt2vbt.core.converter import StrategyConverter
from bt2vbt.core.models import BacktestMetrics, ComparisonResult, VBTSignals
from bt2vbt.runners.backtrader_runner import BacktraderResult, BacktraderRunner
from bt2vbt.runners.vectorbt_runner import VectorBTResult, VectorBTRunner


@dataclass
class DetailedComparison:
    """Detailed comparison results with additional analysis."""

    # Basic comparison
    comparison: ComparisonResult

    # Full results
    bt_result: BacktraderResult
    vbt_result: VectorBTResult

    # Signal-level analysis
    entry_signal_diff: pd.DataFrame  # Shows where signals differ
    exit_signal_diff: pd.DataFrame

    # Trade-level matching
    matched_trades: list[dict] = field(default_factory=list)
    bt_only_trades: list[dict] = field(default_factory=list)
    vbt_only_trades: list[dict] = field(default_factory=list)

    # Equity curve correlation
    equity_correlation: float = 0.0

    def __repr__(self) -> str:
        return (
            f"DetailedComparison("
            f"signal_match={self.comparison.entry_signal_match_rate:.1%}, "
            f"equity_corr={self.equity_correlation:.3f})"
        )


class StrategyComparator:
    """
    Compare Backtrader strategy execution with vectorbt conversion.

    Runs the same strategy on both engines and produces a detailed
    comparison report showing signal alignment and metrics differences.

    Example:
        >>> comparator = StrategyComparator()
        >>> comparison = comparator.compare(MyStrategy, data)
        >>> print(comparison.comparison.signals_aligned)
    """

    def __init__(
        self,
        initial_cash: float = 10000.0,
        commission: float = 0.001,
        signal_tolerance: int = 1,  # Allow 1-bar timing difference
        metrics_tolerance: float = 0.05,  # 5% metrics difference tolerance
    ):
        self.initial_cash = initial_cash
        self.commission = commission
        self.signal_tolerance = signal_tolerance
        self.metrics_tolerance = metrics_tolerance

        self.converter = StrategyConverter()
        self.bt_runner = BacktraderRunner(initial_cash, commission)
        self.vbt_runner = VectorBTRunner(initial_cash, commission)

    def compare(
        self,
        strategy: type,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> DetailedComparison:
        """
        Compare a Backtrader strategy against its vectorbt conversion.

        Args:
            strategy: Backtrader Strategy class.
            data: OHLCV DataFrame with datetime index.
            params: Strategy parameters to use for both runs.

        Returns:
            DetailedComparison with full analysis.
        """
        # Validate strategy
        if not isinstance(strategy, type) or not issubclass(strategy, bt.Strategy):
            raise TypeError("Strategy must be a Backtrader Strategy class")

        # Step 1: Convert strategy to vectorbt signals
        conversion = self.converter.convert(strategy, data, params)
        if not conversion.success:
            raise ValueError(f"Strategy conversion failed: {conversion.errors}")

        # Step 2: Run Backtrader
        bt_result = self.bt_runner.run(strategy, data, params)

        # Step 3: Run vectorbt with converted signals
        vbt_result = self.vbt_runner.run(conversion.signals, data)

        # Step 4: Compare results
        comparison = self._compare_results(bt_result, vbt_result)

        # Step 5: Calculate signal differences
        entry_diff = self._calculate_signal_diff(
            bt_result.signals["entry"], vbt_result.signals["entry"]
        )
        exit_diff = self._calculate_signal_diff(
            bt_result.signals["exit"], vbt_result.signals["exit"]
        )

        # Step 6: Match trades
        matched, bt_only, vbt_only = self._match_trades(bt_result, vbt_result)

        # Step 7: Calculate equity correlation
        equity_corr = self._calculate_equity_correlation(
            bt_result.equity_curve, vbt_result.equity_curve
        )

        return DetailedComparison(
            comparison=comparison,
            bt_result=bt_result,
            vbt_result=vbt_result,
            entry_signal_diff=entry_diff,
            exit_signal_diff=exit_diff,
            matched_trades=matched,
            bt_only_trades=bt_only,
            vbt_only_trades=vbt_only,
            equity_correlation=equity_corr,
        )

    def compare_signals_only(
        self,
        strategy: type,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Quick comparison of just signals without full backtest.

        Useful for validation during development.

        Returns:
            Dictionary with signal match statistics.
        """
        # Convert to vectorbt signals
        conversion = self.converter.convert(strategy, data, params)
        if not conversion.success:
            raise ValueError(f"Conversion failed: {conversion.errors}")

        # The converted signals represent what the strategy "should" produce
        # For comparison, we need the actual signals from Backtrader
        bt_result = self.bt_runner.run(strategy, data, params)

        vbt_entries = conversion.signals.entries
        vbt_exits = conversion.signals.exits
        bt_entries = bt_result.signals["entry"]
        bt_exits = bt_result.signals["exit"]

        # Calculate match rates
        entry_match = (vbt_entries == bt_entries).mean()
        exit_match = (vbt_exits == bt_exits).mean()

        # Count signals
        return {
            "entry_match_rate": entry_match,
            "exit_match_rate": exit_match,
            "vbt_entry_count": vbt_entries.sum(),
            "bt_entry_count": bt_entries.sum(),
            "vbt_exit_count": vbt_exits.sum(),
            "bt_exit_count": bt_exits.sum(),
            "conversion_warnings": conversion.warnings,
        }

    def _compare_results(
        self, bt_result: BacktraderResult, vbt_result: VectorBTResult
    ) -> ComparisonResult:
        """Compare results from both engines."""
        # Signal comparison
        entry_match = self._calculate_signal_match_rate(
            bt_result.signals["entry"],
            vbt_result.signals["entry"],
        )
        exit_match = self._calculate_signal_match_rate(
            bt_result.signals["exit"],
            vbt_result.signals["exit"],
        )

        # Find timing differences
        timing_diffs = self._find_timing_differences(
            bt_result.signals["entry"],
            vbt_result.signals["entry"],
        )

        # Calculate metrics differences
        metrics_diff = self._calculate_metrics_diff(
            bt_result.metrics, vbt_result.metrics
        )

        # Trade matching
        trades_bt = len(bt_result.trades)
        trades_vbt = len(vbt_result.trades)
        trade_diff = trades_vbt - trades_bt

        # Assess alignment
        signals_aligned = (
            entry_match >= (1 - self.signal_tolerance / 100)
            and exit_match >= (1 - self.signal_tolerance / 100)
        )

        metrics_aligned = all(
            abs(v) <= self.metrics_tolerance
            for v in metrics_diff.values()
            if v is not None
        )

        return ComparisonResult(
            entry_signal_match_rate=entry_match,
            exit_signal_match_rate=exit_match,
            signal_timing_diffs=timing_diffs,
            bt_metrics=bt_result.metrics,
            vbt_metrics=vbt_result.metrics,
            metrics_diff=metrics_diff,
            trade_count_diff=trade_diff,
            trades_matched=min(trades_bt, trades_vbt),
            trades_bt_only=max(0, trades_bt - trades_vbt),
            trades_vbt_only=max(0, trades_vbt - trades_bt),
            signals_aligned=signals_aligned,
            metrics_aligned=metrics_aligned,
        )

    def _calculate_signal_match_rate(
        self, series1: pd.Series, series2: pd.Series
    ) -> float:
        """Calculate the match rate between two signal series."""
        # Align indices
        common = series1.index.intersection(series2.index)
        if len(common) == 0:
            return 0.0

        s1 = series1.loc[common]
        s2 = series2.loc[common]

        return (s1 == s2).mean()

    def _find_timing_differences(
        self, series1: pd.Series, series2: pd.Series
    ) -> list[int]:
        """Find bars where signals differ."""
        common = series1.index.intersection(series2.index)
        s1 = series1.loc[common]
        s2 = series2.loc[common]

        diff_mask = s1 != s2
        diff_indices = diff_mask[diff_mask].index.tolist()

        # Return as integer positions
        return [common.get_loc(idx) for idx in diff_indices[:50]]  # Limit to first 50

    def _calculate_signal_diff(
        self, bt_signals: pd.Series, vbt_signals: pd.Series
    ) -> pd.DataFrame:
        """Calculate detailed signal differences."""
        common = bt_signals.index.intersection(vbt_signals.index)

        df = pd.DataFrame(
            {
                "bt": bt_signals.loc[common],
                "vbt": vbt_signals.loc[common],
            },
            index=common,
        )
        df["match"] = df["bt"] == df["vbt"]
        df["bt_only"] = df["bt"] & ~df["vbt"]
        df["vbt_only"] = df["vbt"] & ~df["bt"]

        return df

    def _calculate_metrics_diff(
        self, bt_metrics: BacktestMetrics, vbt_metrics: BacktestMetrics
    ) -> dict[str, float | None]:
        """Calculate percentage differences between metrics."""

        def pct_diff(a: float | None, b: float | None) -> float | None:
            if a is None or b is None:
                return None
            if a == 0 and b == 0:
                return 0.0
            if a == 0:
                return float("inf") if b != 0 else 0.0
            return (b - a) / abs(a)

        return {
            "total_return": pct_diff(bt_metrics.total_return, vbt_metrics.total_return),
            "sharpe_ratio": pct_diff(bt_metrics.sharpe_ratio, vbt_metrics.sharpe_ratio),
            "max_drawdown": pct_diff(bt_metrics.max_drawdown, vbt_metrics.max_drawdown),
            "win_rate": pct_diff(bt_metrics.win_rate, vbt_metrics.win_rate),
            "total_trades": pct_diff(
                float(bt_metrics.total_trades), float(vbt_metrics.total_trades)
            ),
        }

    def _match_trades(
        self, bt_result: BacktraderResult, vbt_result: VectorBTResult
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Match trades between engines based on entry dates."""
        matched = []
        bt_only = []
        vbt_only = []

        bt_trades = {t.entry_date: t for t in bt_result.trades}
        vbt_trades = {t.entry_date: t for t in vbt_result.trades}

        all_dates = set(bt_trades.keys()) | set(vbt_trades.keys())

        for date in all_dates:
            bt_trade = bt_trades.get(date)
            vbt_trade = vbt_trades.get(date)

            if bt_trade and vbt_trade:
                matched.append(
                    {
                        "date": date,
                        "bt_pnl": bt_trade.pnl,
                        "vbt_pnl": vbt_trade.pnl,
                        "bt_size": bt_trade.size,
                        "vbt_size": vbt_trade.size,
                    }
                )
            elif bt_trade:
                bt_only.append(
                    {
                        "date": date,
                        "pnl": bt_trade.pnl,
                        "size": bt_trade.size,
                    }
                )
            elif vbt_trade:
                vbt_only.append(
                    {
                        "date": date,
                        "pnl": vbt_trade.pnl,
                        "size": vbt_trade.size,
                    }
                )

        return matched, bt_only, vbt_only

    def _calculate_equity_correlation(
        self, bt_equity: pd.Series, vbt_equity: pd.Series
    ) -> float:
        """Calculate correlation between equity curves."""
        common = bt_equity.index.intersection(vbt_equity.index)
        if len(common) < 2:
            return 0.0

        bt = bt_equity.loc[common].dropna()
        vbt = vbt_equity.loc[common].dropna()

        common = bt.index.intersection(vbt.index)
        if len(common) < 2:
            return 0.0

        return bt.loc[common].corr(vbt.loc[common])


def compare_strategy(
    strategy: type,
    data: pd.DataFrame,
    params: dict[str, Any] | None = None,
    initial_cash: float = 10000.0,
    commission: float = 0.001,
) -> DetailedComparison:
    """
    Convenience function to compare a strategy.

    Example:
        >>> from bt2vbt import compare_strategy
        >>> comparison = compare_strategy(MySMAStrategy, df)
        >>> print(comparison.comparison.signals_aligned)
    """
    comparator = StrategyComparator(initial_cash, commission)
    return comparator.compare(strategy, data, params)
