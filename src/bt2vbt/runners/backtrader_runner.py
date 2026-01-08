"""
Backtrader execution runner.

Runs Backtrader strategies and captures trades, signals, and metrics.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import backtrader as bt
import pandas as pd

from bt2vbt.core.models import BacktestMetrics


@dataclass
class TradeRecord:
    """Record of a single trade."""

    entry_date: datetime
    exit_date: datetime | None
    entry_price: float
    exit_price: float | None
    size: float
    pnl: float | None = None
    pnl_pct: float | None = None
    is_long: bool = True


@dataclass
class BacktraderResult:
    """Result from running a Backtrader strategy."""

    metrics: BacktestMetrics
    trades: list[TradeRecord]
    equity_curve: pd.Series
    signals: pd.DataFrame  # DataFrame with 'entry' and 'exit' columns
    final_value: float
    initial_value: float


class SignalCapture(bt.Analyzer):
    """Analyzer to capture entry/exit signals."""

    def __init__(self):
        self.signals = []

    def notify_order(self, order):
        if order.status == order.Completed:
            dt = self.strategy.data.datetime.datetime(0)
            if order.isbuy():
                self.signals.append({"date": dt, "type": "entry", "price": order.executed.price})
            else:
                self.signals.append({"date": dt, "type": "exit", "price": order.executed.price})

    def get_analysis(self):
        return {"signals": self.signals}


class TradeCapture(bt.Analyzer):
    """Analyzer to capture trade details."""

    def __init__(self):
        self.trades: list[TradeRecord] = []
        self._pending_entry: dict | None = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.trades.append(
                TradeRecord(
                    entry_date=bt.num2date(trade.dtopen),
                    exit_date=bt.num2date(trade.dtclose),
                    entry_price=trade.price,
                    exit_price=trade.price + (trade.pnl / trade.size) if trade.size else None,
                    size=abs(trade.size),
                    pnl=trade.pnl,
                    pnl_pct=trade.pnlcomm / (trade.price * abs(trade.size)) if trade.size else None,
                    is_long=trade.size > 0,
                )
            )

    def get_analysis(self):
        return {"trades": self.trades}


class BacktraderRunner:
    """
    Run Backtrader strategies and capture results.

    Provides a consistent interface for running strategies and
    extracting comparable metrics.
    """

    def __init__(
        self,
        initial_cash: float = 10000.0,
        commission: float = 0.001,
    ):
        self.initial_cash = initial_cash
        self.commission = commission

    def run(
        self,
        strategy_class: type,
        data: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> BacktraderResult:
        """
        Run a Backtrader strategy on the provided data.

        Args:
            strategy_class: Backtrader Strategy class.
            data: OHLCV DataFrame with datetime index.
            params: Strategy parameters to override defaults.

        Returns:
            BacktraderResult with metrics, trades, and signals.
        """
        # Create cerebro engine
        cerebro = bt.Cerebro()

        # Add strategy with params
        if params:
            cerebro.addstrategy(strategy_class, **params)
        else:
            cerebro.addstrategy(strategy_class)

        # Convert data to Backtrader format
        bt_data = self._create_bt_data(data)
        cerebro.adddata(bt_data)

        # Set broker settings
        cerebro.broker.setcash(self.initial_cash)
        cerebro.broker.setcommission(commission=self.commission)

        # Add analyzers
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
        cerebro.addanalyzer(SignalCapture, _name="signals")
        cerebro.addanalyzer(TradeCapture, _name="trade_capture")

        # Run backtest
        results = cerebro.run()
        strat = results[0]

        # Extract results
        return self._extract_results(strat, data.index)

    def _create_bt_data(self, data: pd.DataFrame) -> bt.feeds.PandasData:
        """Convert pandas DataFrame to Backtrader data feed."""
        # Normalize column names
        df = data.copy()
        col_map = {}
        for col in df.columns:
            if col.lower() in ("open", "high", "low", "close", "volume"):
                col_map[col] = col.lower()
        df = df.rename(columns=col_map)

        # Ensure required columns exist
        required = ["open", "high", "low", "close"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        if "volume" not in df.columns:
            df["volume"] = 0

        return bt.feeds.PandasData(
            dataname=df,
            datetime=None,  # Use index
            open="open",
            high="high",
            low="low",
            close="close",
            volume="volume",
            openinterest=-1,
        )

    def _extract_results(
        self, strat: bt.Strategy, index: pd.DatetimeIndex
    ) -> BacktraderResult:
        """Extract results from a completed Backtrader run."""
        # Get analyzers
        sharpe_analyzer = strat.analyzers.sharpe.get_analysis()
        drawdown_analyzer = strat.analyzers.drawdown.get_analysis()
        trades_analyzer = strat.analyzers.trades.get_analysis()
        returns_analyzer = strat.analyzers.returns.get_analysis()
        signals_analyzer = strat.analyzers.signals.get_analysis()
        trade_capture = strat.analyzers.trade_capture.get_analysis()

        # Calculate metrics
        final_value = strat.broker.getvalue()
        total_return = (final_value - self.initial_cash) / self.initial_cash

        # Extract trade stats
        total_trades = trades_analyzer.get("total", {}).get("total", 0)
        won = trades_analyzer.get("won", {}).get("total", 0)
        win_rate = won / total_trades if total_trades > 0 else 0.0

        # Profit factor
        gross_profit = trades_analyzer.get("won", {}).get("pnl", {}).get("total", 0)
        gross_loss = abs(trades_analyzer.get("lost", {}).get("pnl", {}).get("total", 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else None

        # Sharpe ratio
        sharpe = sharpe_analyzer.get("sharperatio")

        # Max drawdown
        max_dd = drawdown_analyzer.get("max", {}).get("drawdown", 0) / 100

        # Create metrics object
        metrics = BacktestMetrics(
            total_return=total_return,
            sharpe_ratio=sharpe,
            sortino_ratio=None,  # Not directly available
            max_drawdown=max_dd,
            win_rate=win_rate,
            total_trades=total_trades,
            profit_factor=profit_factor,
            avg_trade_return=returns_analyzer.get("ravg", None),
        )

        # Convert signals to DataFrame
        signals_list = signals_analyzer.get("signals", [])
        signals_df = self._signals_to_dataframe(signals_list, index)

        # Get trades
        trades = trade_capture.get("trades", [])

        # Create equity curve (simplified - actual equity curve would need more work)
        equity_curve = pd.Series(index=index, dtype=float)
        equity_curve.iloc[0] = self.initial_cash
        equity_curve.iloc[-1] = final_value
        equity_curve = equity_curve.interpolate()

        return BacktraderResult(
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
            signals=signals_df,
            final_value=final_value,
            initial_value=self.initial_cash,
        )

    def _signals_to_dataframe(
        self, signals: list[dict], index: pd.DatetimeIndex
    ) -> pd.DataFrame:
        """Convert signal list to DataFrame with boolean columns."""
        df = pd.DataFrame(index=index)
        df["entry"] = False
        df["exit"] = False

        for signal in signals:
            dt = signal["date"]
            if dt in df.index:
                if signal["type"] == "entry":
                    df.loc[dt, "entry"] = True
                else:
                    df.loc[dt, "exit"] = True

        return df
