"""
Basic example of converting a Backtrader strategy to vectorbt.

This script demonstrates:
1. Defining a simple Backtrader strategy
2. Converting it to vectorbt signals
3. Running a comparison between both engines
4. Generating a standalone vectorbt Python file
"""

import backtrader as bt

from bt2vbt import StrategyConverter, StrategyComparator
from bt2vbt.comparison import ReportGenerator
from bt2vbt.utils.data_utils import generate_sample_data


# Define a simple SMA Crossover strategy
class SMACrossStrategy(bt.Strategy):
    """
    Simple Moving Average Crossover Strategy.

    Buys when fast SMA crosses above slow SMA.
    Sells when fast SMA crosses below slow SMA.
    """

    params = (
        ("fast_period", 10),
        ("slow_period", 30),
    )

    def __init__(self):
        self.fast_sma = bt.indicators.SMA(
            self.data.close, period=self.params.fast_period
        )
        self.slow_sma = bt.indicators.SMA(
            self.data.close, period=self.params.slow_period
        )
        self.crossover = bt.indicators.CrossOver(self.fast_sma, self.slow_sma)

    def next(self):
        if self.crossover[0] > 0:
            if not self.position:
                self.buy()
        elif self.crossover[0] < 0:
            if self.position:
                self.sell()


def main():
    # Generate sample data
    print("Generating sample data...")
    data = generate_sample_data(n_bars=500, seed=42)
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")

    # Step 1: Convert strategy to vectorbt signals
    print("\n" + "=" * 60)
    print("STEP 1: Converting strategy to vectorbt signals")
    print("=" * 60)

    converter = StrategyConverter()
    result = converter.convert(SMACrossStrategy, data, generate_code=True)

    if result.success:
        print(f"✓ Conversion successful!")
        print(f"  - Indicators parsed: {len(result.parsed_strategy.indicators)}")
        print(f"  - Entry rules: {len(result.parsed_strategy.entry_rules)}")
        print(f"  - Exit rules: {len(result.parsed_strategy.exit_rules)}")
        print(f"  - Entry signals: {result.signals.entries.sum()}")
        print(f"  - Exit signals: {result.signals.exits.sum()}")
    else:
        print(f"✗ Conversion failed: {result.errors}")
        return

    if result.warnings:
        print("\nWarnings:")
        for w in result.warnings:
            print(f"  - {w}")

    # Step 2: Run full comparison
    print("\n" + "=" * 60)
    print("STEP 2: Running comparison between engines")
    print("=" * 60)

    comparator = StrategyComparator(
        initial_cash=10000.0,
        commission=0.001,
    )
    comparison = comparator.compare(SMACrossStrategy, data)

    print(f"\nSignal Alignment:")
    print(f"  - Entry match rate: {comparison.comparison.entry_signal_match_rate:.1%}")
    print(f"  - Exit match rate: {comparison.comparison.exit_signal_match_rate:.1%}")

    print(f"\nMetrics Comparison:")
    bt_metrics = comparison.bt_result.metrics
    vbt_metrics = comparison.vbt_result.metrics

    print(f"  {'Metric':<20} {'Backtrader':<15} {'VectorBT':<15}")
    print(f"  {'-' * 50}")
    print(
        f"  {'Total Return':<20} {bt_metrics.total_return:>14.2%} {vbt_metrics.total_return:>14.2%}"
    )
    print(
        f"  {'Max Drawdown':<20} {bt_metrics.max_drawdown:>14.2%} {vbt_metrics.max_drawdown:>14.2%}"
    )
    print(f"  {'Total Trades':<20} {bt_metrics.total_trades:>14} {vbt_metrics.total_trades:>14}")

    print(f"\nEquity Correlation: {comparison.equity_correlation:.4f}")

    # Step 3: Generate standalone vectorbt code
    print("\n" + "=" * 60)
    print("STEP 3: Generated vectorbt code")
    print("=" * 60)

    if result.generated_code:
        # Save to file
        output_path = "sma_cross_vbt.py"
        with open(output_path, "w") as f:
            f.write(result.generated_code)
        print(f"✓ Generated code saved to: {output_path}")

        # Print first 50 lines
        lines = result.generated_code.split("\n")[:50]
        print("\nFirst 50 lines of generated code:")
        print("-" * 40)
        for line in lines:
            print(line)
        print("...")

    # Step 4: Generate comparison report
    print("\n" + "=" * 60)
    print("STEP 4: Generating comparison report")
    print("=" * 60)

    generator = ReportGenerator()

    # Generate text report
    text_report = generator.generate(
        comparison, format="text", strategy_name="SMACrossStrategy"
    )
    text_report.save("comparison_report.txt")
    print("✓ Text report saved to: comparison_report.txt")

    # Generate HTML report
    html_report = generator.generate(
        comparison, format="html", strategy_name="SMACrossStrategy"
    )
    html_report.save("comparison_report.html")
    print("✓ HTML report saved to: comparison_report.html")

    # Generate JSON report
    json_report = generator.generate(
        comparison, format="json", strategy_name="SMACrossStrategy"
    )
    json_report.save("comparison_report.json")
    print("✓ JSON report saved to: comparison_report.json")

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
