"""
Command-line interface for bt2vbt.

Provides commands for converting strategies, running comparisons,
and generating reports.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import backtrader as bt


def load_strategy_from_file(path: str, class_name: str | None = None) -> type:
    """
    Load a Backtrader strategy class from a Python file.

    Args:
        path: Path to the Python file containing the strategy.
        class_name: Name of the strategy class. If None, finds the first
                    bt.Strategy subclass.

    Returns:
        The strategy class.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Strategy file not found: {path}")

    # Load the module
    spec = importlib.util.spec_from_file_location("strategy_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Find strategy class
    if class_name:
        if not hasattr(module, class_name):
            raise ValueError(f"Class '{class_name}' not found in {path}")
        strategy = getattr(module, class_name)
    else:
        # Find first bt.Strategy subclass
        strategy = None
        for name in dir(module):
            obj = getattr(module, name)
            if (
                isinstance(obj, type)
                and issubclass(obj, bt.Strategy)
                and obj is not bt.Strategy
            ):
                strategy = obj
                break

        if strategy is None:
            raise ValueError(f"No bt.Strategy subclass found in {path}")

    return strategy


def cmd_convert(args: argparse.Namespace) -> int:
    """Handle the 'convert' command."""
    from bt2vbt.core.converter import StrategyConverter
    from bt2vbt.utils.data_utils import generate_sample_data, load_csv_data

    try:
        # Load strategy
        strategy = load_strategy_from_file(args.strategy, args.class_name)
        print(f"Loaded strategy: {strategy.__name__}")

        # Load or generate data
        if args.data:
            data = load_csv_data(args.data)
            print(f"Loaded data from {args.data}: {len(data)} bars")
        else:
            data = generate_sample_data(n_bars=252, seed=42)
            print(f"Generated sample data: {len(data)} bars")

        # Convert
        converter = StrategyConverter()
        result = converter.convert(
            strategy, data, generate_code=args.generate_code
        )

        if not result.success:
            print(f"Conversion failed: {result.errors}")
            return 1

        print(f"\nConversion successful!")
        print(f"  Indicators: {len(result.parsed_strategy.indicators)}")
        print(f"  Entry rules: {len(result.parsed_strategy.entry_rules)}")
        print(f"  Exit rules: {len(result.parsed_strategy.exit_rules)}")

        if result.signals:
            print(f"  Entry signals: {result.signals.entries.sum()}")
            print(f"  Exit signals: {result.signals.exits.sum()}")

        if result.warnings:
            print(f"\nWarnings:")
            for w in result.warnings:
                print(f"  - {w}")

        # Save generated code
        if args.generate_code and result.generated_code:
            output_path = args.output or f"{strategy.__name__}_vbt.py"
            with open(output_path, "w") as f:
                f.write(result.generated_code)
            print(f"\nGenerated code saved to: {output_path}")

        return 0

    except Exception as e:
        print(f"Error: {e}")
        return 1


def cmd_compare(args: argparse.Namespace) -> int:
    """Handle the 'compare' command."""
    from bt2vbt.comparison.comparator import StrategyComparator
    from bt2vbt.comparison.report import ReportGenerator
    from bt2vbt.utils.data_utils import generate_sample_data, load_csv_data

    try:
        # Load strategy
        strategy = load_strategy_from_file(args.strategy, args.class_name)
        print(f"Loaded strategy: {strategy.__name__}")

        # Load or generate data
        if args.data:
            data = load_csv_data(args.data)
            print(f"Loaded data from {args.data}: {len(data)} bars")
        else:
            data = generate_sample_data(n_bars=252, seed=42)
            print(f"Generated sample data: {len(data)} bars")

        # Run comparison
        print("\nRunning comparison...")
        comparator = StrategyComparator(
            initial_cash=args.cash,
            commission=args.commission,
        )
        comparison = comparator.compare(strategy, data)

        # Generate report
        generator = ReportGenerator()
        report = generator.generate(
            comparison,
            format=args.format,
            strategy_name=strategy.__name__,
        )

        # Output report
        if args.output:
            report.save(args.output)
            print(f"\nReport saved to: {args.output}")
        else:
            print(report.content)

        # Return exit code based on alignment
        if comparison.comparison.signals_aligned and comparison.comparison.metrics_aligned:
            return 0
        else:
            return 2  # Differences found

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


def cmd_parse(args: argparse.Namespace) -> int:
    """Handle the 'parse' command."""
    from bt2vbt.core.strategy_parser import StrategyParser

    try:
        # Load strategy
        strategy = load_strategy_from_file(args.strategy, args.class_name)
        print(f"Loaded strategy: {strategy.__name__}\n")

        # Parse
        parser = StrategyParser()
        result = parser.parse(strategy)

        print("=" * 60)
        print(f"Strategy: {result.class_name}")
        print("=" * 60)

        print("\nParameters:")
        if result.params:
            for k, v in result.params.items():
                print(f"  {k}: {v}")
        else:
            print("  (none)")

        print("\nIndicators:")
        if result.indicators:
            for ind in result.indicators:
                print(f"  {ind.name}: {ind.indicator_type.value} ({ind.params})")
        else:
            print("  (none)")

        print("\nEntry Rules:")
        if result.entry_rules:
            for rule in result.entry_rules:
                print(f"  {rule}")
        else:
            print("  (none)")

        print("\nExit Rules:")
        if result.exit_rules:
            for rule in result.exit_rules:
                print(f"  {rule}")
        else:
            print("  (none)")

        if result.warnings:
            print("\nWarnings:")
            for w in result.warnings:
                print(f"  - {w}")

        if result.unsupported_features:
            print("\nUnsupported Features:")
            for f in result.unsupported_features:
                print(f"  - {f}")

        print("\n" + "=" * 60)
        print(f"Fully supported: {result.is_fully_supported}")

        return 0

    except Exception as e:
        print(f"Error: {e}")
        return 1


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="bt2vbt",
        description="Convert Backtrader strategies to vectorbt and compare results.",
    )
    parser.add_argument(
        "--version", action="version", version="bt2vbt 0.1.0"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Convert command
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a Backtrader strategy to vectorbt signals/code",
    )
    convert_parser.add_argument(
        "strategy",
        help="Path to Python file containing the Backtrader strategy",
    )
    convert_parser.add_argument(
        "--class-name", "-c",
        help="Name of the strategy class (auto-detected if not specified)",
    )
    convert_parser.add_argument(
        "--data", "-d",
        help="Path to OHLCV CSV data file (generates sample data if not specified)",
    )
    convert_parser.add_argument(
        "--generate-code", "-g",
        action="store_true",
        help="Generate standalone vectorbt Python code",
    )
    convert_parser.add_argument(
        "--output", "-o",
        help="Output path for generated code",
    )
    convert_parser.set_defaults(func=cmd_convert)

    # Compare command
    compare_parser = subparsers.add_parser(
        "compare",
        help="Run strategy on both engines and compare results",
    )
    compare_parser.add_argument(
        "strategy",
        help="Path to Python file containing the Backtrader strategy",
    )
    compare_parser.add_argument(
        "--class-name", "-c",
        help="Name of the strategy class (auto-detected if not specified)",
    )
    compare_parser.add_argument(
        "--data", "-d",
        help="Path to OHLCV CSV data file (generates sample data if not specified)",
    )
    compare_parser.add_argument(
        "--format", "-f",
        choices=["text", "html", "json"],
        default="text",
        help="Report output format (default: text)",
    )
    compare_parser.add_argument(
        "--output", "-o",
        help="Output path for report",
    )
    compare_parser.add_argument(
        "--cash",
        type=float,
        default=10000.0,
        help="Initial cash (default: 10000)",
    )
    compare_parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="Commission rate (default: 0.001)",
    )
    compare_parser.set_defaults(func=cmd_compare)

    # Parse command
    parse_parser = subparsers.add_parser(
        "parse",
        help="Parse a strategy and show extracted information",
    )
    parse_parser.add_argument(
        "strategy",
        help="Path to Python file containing the Backtrader strategy",
    )
    parse_parser.add_argument(
        "--class-name", "-c",
        help="Name of the strategy class (auto-detected if not specified)",
    )
    parse_parser.set_defaults(func=cmd_parse)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
