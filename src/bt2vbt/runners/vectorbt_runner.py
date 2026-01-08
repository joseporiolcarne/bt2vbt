"""
VectorBT execution runner.

Runs vectorbt strategies and captures metrics for comparison.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
import vectorbt as vbt

from bt2vbt.core.models import BacktestMetrics, VBTSignals


@dataclass
class VBTTradeRecord:
    """Record of a single trade from vectorbt."""

    entry_date: datetime
    exit_date: datetime | None
    entry_price: float
    exit_price: float | None
    size: float
    pnl: float | None = None
    pnl_pct: float | None = None
    is_long: bool = True


@dataclass
class VectorBTResult:
    """Result from running a vectorbt strategy."""

    metrics: BacktestMetrics
    trades: list[VBTTradeRecord]
    equity_curve: pd.Series
    signals: pd.DataFrame  # DataFrame with 'entry' and 'exit' columns
    portfolio: vbt.Portfolio
    final_value: float
    initial_value: float


class VectorBTRunner:
    """
    Run vectorbt strategies and capture results.

    Provides a consistent interface for running strategies and
    extracting comparable metrics.
    """

    def __init__(
        self,
        initial_cash: float = 10000.0,
        fees: float = 0.001,
        freq: str = "1D",
    ):
        self.initial_cash = initial_cash
        self.fees = fees
        self.freq = freq

    def run(
        self,
        signals: VBTSignals,
        data: pd.DataFrame,
    ) -> VectorBTResult:
        """
        Run a vectorbt backtest using provided signals.

        Args:
            signals: VBTSignals with entry and exit boolean arrays.
            data: OHLCV DataFrame with datetime index.

        Returns:
            VectorBTResult with metrics, trades, and portfolio.
        """
        # Normalize column names
        df = data.copy()
        col_map = {}
        for col in df.columns:
            if col.lower() in ("open", "high", "low", "close", "volume"):
                col_map[col] = col.lower()
        df = df.rename(columns=col_map)

        close = df["close"]

        # Create portfolio from signals
        portfolio = vbt.Portfolio.from_signals(
            close=close,
            entries=signals.entries,
            exits=signals.exits,
            init_cash=self.initial_cash,
            fees=self.fees,
            freq=self.freq,
        )

        return self._extract_results(portfolio, signals, close.index)

    def run_from_code(
        self,
        code: str,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> VectorBTResult:
        """
        Run a generated vectorbt strategy code.

        Args:
            code: Generated Python code string.
            data: OHLCV DataFrame.
            params: Strategy parameters.

        Returns:
            VectorBTResult with metrics, trades, and portfolio.
        """
        # Execute the code in a namespace
        namespace: dict[str, Any] = {}
        exec(code, namespace)

        # Call generate_signals function
        generate_signals = namespace["generate_signals"]
        entries, exits = generate_signals(data, params)

        signals = VBTSignals(entries=entries, exits=exits)
        return self.run(signals, data)

    def _extract_results(
        self,
        portfolio: vbt.Portfolio,
        signals: VBTSignals,
        index: pd.DatetimeIndex,
    ) -> VectorBTResult:
        """Extract results from a completed vectorbt run."""
        # Get stats
        stats = portfolio.stats()

        # Calculate metrics
        total_return = portfolio.total_return()
        if hasattr(total_return, "item"):
            total_return = total_return.item()

        sharpe = portfolio.sharpe_ratio()
        if hasattr(sharpe, "item"):
            sharpe = sharpe.item() if not pd.isna(sharpe) else None

        sortino = portfolio.sortino_ratio()
        if hasattr(sortino, "item"):
            sortino = sortino.item() if not pd.isna(sortino) else None

        max_dd = portfolio.max_drawdown()
        if hasattr(max_dd, "item"):
            max_dd = max_dd.item()

        # Trade statistics
        total_trades = stats.get("Total Trades", 0)
        if hasattr(total_trades, "item"):
            total_trades = int(total_trades.item())

        win_rate = stats.get("Win Rate [%]", 0)
        if hasattr(win_rate, "item"):
            win_rate = win_rate.item() / 100 if not pd.isna(win_rate) else 0.0
        else:
            win_rate = win_rate / 100 if win_rate else 0.0

        profit_factor = stats.get("Profit Factor", None)
        if profit_factor is not None and hasattr(profit_factor, "item"):
            profit_factor = profit_factor.item() if not pd.isna(profit_factor) else None

        # Final value
        final_value = portfolio.final_value()
        if hasattr(final_value, "item"):
            final_value = final_value.item()

        metrics = BacktestMetrics(
            total_return=total_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            win_rate=win_rate,
            total_trades=int(total_trades),
            profit_factor=profit_factor,
        )

        # Extract trades
        trades = self._extract_trades(portfolio)

        # Create signals DataFrame
        signals_df = pd.DataFrame(
            {
                "entry": signals.entries,
                "exit": signals.exits,
            },
            index=index,
        )

        # Get equity curve
        equity_curve = portfolio.value()

        return VectorBTResult(
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
            signals=signals_df,
            portfolio=portfolio,
            final_value=final_value,
            initial_value=self.initial_cash,
        )

    def _extract_trades(self, portfolio: vbt.Portfolio) -> list[VBTTradeRecord]:
        """Extract trade records from portfolio."""
        trades = []

        try:
            records = portfolio.trades.records_readable
            for _, row in records.iterrows():
                trades.append(
                    VBTTradeRecord(
                        entry_date=row.get("Entry Timestamp", row.get("Entry Index")),
                        exit_date=row.get("Exit Timestamp", row.get("Exit Index")),
                        entry_price=row.get("Avg Entry Price", row.get("Entry Price", 0)),
                        exit_price=row.get("Avg Exit Price", row.get("Exit Price")),
                        size=row.get("Size", 0),
                        pnl=row.get("PnL", None),
                        pnl_pct=row.get("Return", None),
                        is_long=row.get("Direction", "Long") == "Long",
                    )
                )
        except Exception:
            # If trade extraction fails, return empty list
            pass

        return trades
