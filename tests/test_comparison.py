"""Tests for the comparison module."""

import pytest

from bt2vbt.comparison.comparator import StrategyComparator, DetailedComparison, compare_strategy
from bt2vbt.comparison.report import ReportGenerator, ComparisonReport


class TestStrategyComparator:
    """Tests for StrategyComparator class."""

    @pytest.fixture
    def comparator(self):
        """Create a StrategyComparator instance."""
        return StrategyComparator(
            initial_cash=10000.0,
            commission=0.001,
            signal_tolerance=1,
            metrics_tolerance=0.10,  # 10% tolerance for tests
        )

    def test_compare_sma_strategy(self, comparator, sample_sma_strategy, sample_data):
        """Test comparing an SMA strategy."""
        result = comparator.compare(sample_sma_strategy, sample_data)

        assert isinstance(result, DetailedComparison)
        assert result.bt_result is not None
        assert result.vbt_result is not None
        assert result.comparison is not None

    def test_compare_rsi_strategy(self, comparator, sample_rsi_strategy, sample_data):
        """Test comparing an RSI strategy."""
        result = comparator.compare(sample_rsi_strategy, sample_data)

        assert isinstance(result, DetailedComparison)

    def test_compare_metrics_available(
        self, comparator, sample_sma_strategy, sample_data
    ):
        """Test that metrics are available in comparison."""
        result = comparator.compare(sample_sma_strategy, sample_data)

        assert result.comparison.bt_metrics is not None
        assert result.comparison.vbt_metrics is not None
        assert result.comparison.metrics_diff is not None

    def test_compare_signal_match_rates(
        self, comparator, sample_sma_strategy, sample_data
    ):
        """Test that signal match rates are calculated."""
        result = comparator.compare(sample_sma_strategy, sample_data)

        assert 0.0 <= result.comparison.entry_signal_match_rate <= 1.0
        assert 0.0 <= result.comparison.exit_signal_match_rate <= 1.0

    def test_compare_equity_correlation(
        self, comparator, sample_sma_strategy, sample_data
    ):
        """Test that equity correlation is calculated."""
        result = comparator.compare(sample_sma_strategy, sample_data)

        assert -1.0 <= result.equity_correlation <= 1.0

    def test_compare_signals_only(
        self, comparator, sample_sma_strategy, sample_data
    ):
        """Test the compare_signals_only method."""
        result = comparator.compare_signals_only(sample_sma_strategy, sample_data)

        assert isinstance(result, dict)
        assert "entry_match_rate" in result
        assert "exit_match_rate" in result
        assert "vbt_entry_count" in result
        assert "bt_entry_count" in result

    def test_compare_with_params(
        self, comparator, sample_sma_strategy, sample_data
    ):
        """Test comparing with parameter overrides."""
        params = {"fast_period": 5, "slow_period": 20}
        result = comparator.compare(sample_sma_strategy, sample_data, params=params)

        assert isinstance(result, DetailedComparison)


class TestCompareStrategyFunction:
    """Tests for the compare_strategy convenience function."""

    def test_compare_strategy_function(self, sample_sma_strategy, sample_data):
        """Test the compare_strategy convenience function."""
        result = compare_strategy(sample_sma_strategy, sample_data)

        assert isinstance(result, DetailedComparison)


class TestReportGenerator:
    """Tests for ReportGenerator class."""

    @pytest.fixture
    def generator(self):
        """Create a ReportGenerator instance."""
        return ReportGenerator()

    @pytest.fixture
    def sample_comparison(self, sample_sma_strategy, sample_data):
        """Create a sample comparison for testing."""
        comparator = StrategyComparator()
        return comparator.compare(sample_sma_strategy, sample_data)

    def test_generate_text_report(self, generator, sample_comparison):
        """Test generating a text report."""
        report = generator.generate(
            sample_comparison, format="text", strategy_name="TestStrategy"
        )

        assert isinstance(report, ComparisonReport)
        assert report.format == "text"
        assert "COMPARISON REPORT" in report.content
        assert "TestStrategy" in report.content

    def test_generate_html_report(self, generator, sample_comparison):
        """Test generating an HTML report."""
        report = generator.generate(
            sample_comparison, format="html", strategy_name="TestStrategy"
        )

        assert isinstance(report, ComparisonReport)
        assert report.format == "html"
        assert "<!DOCTYPE html>" in report.content
        assert "TestStrategy" in report.content

    def test_generate_json_report(self, generator, sample_comparison):
        """Test generating a JSON report."""
        import json

        report = generator.generate(
            sample_comparison, format="json", strategy_name="TestStrategy"
        )

        assert isinstance(report, ComparisonReport)
        assert report.format == "json"

        # Should be valid JSON
        data = json.loads(report.content)
        assert "metadata" in data
        assert "summary" in data
        assert "backtrader_metrics" in data
        assert "vectorbt_metrics" in data

    def test_report_has_timestamp(self, generator, sample_comparison):
        """Test that reports have timestamps."""
        report = generator.generate(sample_comparison, format="text")

        assert report.timestamp is not None

    def test_print_report(self, generator, sample_comparison, capsys):
        """Test printing a report."""
        generator.print_report(sample_comparison, strategy_name="TestStrategy")

        captured = capsys.readouterr()
        assert "COMPARISON REPORT" in captured.out

    def test_invalid_format_raises(self, generator, sample_comparison):
        """Test that invalid format raises error."""
        with pytest.raises(ValueError):
            generator.generate(sample_comparison, format="invalid")
