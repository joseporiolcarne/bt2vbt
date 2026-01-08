"""
Report generation for strategy comparisons.

Produces formatted reports in various formats showing comparison results.
"""

from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from typing import TextIO

from jinja2 import Template

from bt2vbt.comparison.comparator import DetailedComparison


# Text report template
TEXT_REPORT_TEMPLATE = """
================================================================================
                    BT2VBT STRATEGY COMPARISON REPORT
================================================================================

Generated: {{ timestamp }}
Strategy:  {{ strategy_name }}

--------------------------------------------------------------------------------
                               SUMMARY
--------------------------------------------------------------------------------

Overall Result: {{ "✓ ALIGNED" if aligned else "✗ DIFFERENCES FOUND" }}

Signal Alignment:
  - Entry signals match: {{ "%.1f"|format(entry_match * 100) }}%
  - Exit signals match:  {{ "%.1f"|format(exit_match * 100) }}%

Metrics Alignment:
  - Metrics within tolerance: {{ "Yes" if metrics_aligned else "No" }}
  - Equity curve correlation: {{ "%.3f"|format(equity_corr) }}

--------------------------------------------------------------------------------
                            METRICS COMPARISON
--------------------------------------------------------------------------------

Metric              | Backtrader      | VectorBT        | Difference
--------------------|-----------------|-----------------|------------
Total Return        | {{ "%.2f"|format(bt_return * 100) }}%            | {{ "%.2f"|format(vbt_return * 100) }}%            | {{ diff_return }}
Sharpe Ratio        | {{ bt_sharpe or "N/A" }}             | {{ vbt_sharpe or "N/A" }}             | {{ diff_sharpe }}
Max Drawdown        | {{ "%.2f"|format(bt_dd * 100) }}%            | {{ "%.2f"|format(vbt_dd * 100) }}%            | {{ diff_dd }}
Win Rate            | {{ "%.2f"|format(bt_winrate * 100) }}%            | {{ "%.2f"|format(vbt_winrate * 100) }}%            | {{ diff_winrate }}
Total Trades        | {{ bt_trades }}               | {{ vbt_trades }}               | {{ diff_trades }}

--------------------------------------------------------------------------------
                            SIGNAL ANALYSIS
--------------------------------------------------------------------------------

Signal Statistics:
  - Backtrader entries: {{ bt_entry_count }}
  - VectorBT entries:   {{ vbt_entry_count }}
  - Backtrader exits:   {{ bt_exit_count }}
  - VectorBT exits:     {{ vbt_exit_count }}

{% if timing_diffs %}
First {{ timing_diffs|length }} timing differences (bar indices):
  {{ timing_diffs }}
{% else %}
No timing differences detected.
{% endif %}

--------------------------------------------------------------------------------
                            TRADE MATCHING
--------------------------------------------------------------------------------

Trade Statistics:
  - Trades matched:     {{ trades_matched }}
  - Backtrader only:    {{ trades_bt_only }}
  - VectorBT only:      {{ trades_vbt_only }}
  - Trade count diff:   {{ trade_diff }}

{% if matched_trades %}
Sample Matched Trades:
{% for trade in matched_trades[:5] %}
  {{ trade.date }}: BT PnL={{ trade.bt_pnl }}, VBT PnL={{ trade.vbt_pnl }}
{% endfor %}
{% endif %}

--------------------------------------------------------------------------------
                            RECOMMENDATIONS
--------------------------------------------------------------------------------

{% if aligned %}
The strategy conversion appears successful. Both engines produce equivalent
results within the configured tolerances.
{% else %}
Differences detected. Potential causes:

{% if entry_match < 0.95 %}
- Entry signal timing differs. Check indicator lookback periods and
  data alignment between engines.
{% endif %}

{% if exit_match < 0.95 %}
- Exit signal timing differs. Verify exit condition logic is correctly
  converted, especially any cross-over/cross-down operations.
{% endif %}

{% if not metrics_aligned %}
- Metrics differ beyond tolerance. This could be due to:
  - Different execution models (bar timing)
  - Fee/commission calculation differences
  - Position sizing logic
{% endif %}

Recommended actions:
1. Review the parsed strategy to verify all indicators were recognized
2. Check for any unsupported features in the conversion warnings
3. Consider adjusting tolerance parameters if differences are acceptable
{% endif %}

================================================================================
                              END OF REPORT
================================================================================
"""


# HTML report template
HTML_REPORT_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>BT2VBT Comparison Report - {{ strategy_name }}</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background: #f5f5f5; }
        .container { max-width: 900px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; border-bottom: 2px solid #007bff; padding-bottom: 10px; }
        h2 { color: #555; margin-top: 30px; }
        .summary { background: {{ '#d4edda' if aligned else '#f8d7da' }}; padding: 20px; border-radius: 8px; margin: 20px 0; }
        .summary h3 { margin-top: 0; color: {{ '#155724' if aligned else '#721c24' }}; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background: #f8f9fa; font-weight: 600; }
        .metric-good { color: #28a745; }
        .metric-bad { color: #dc3545; }
        .metric-neutral { color: #6c757d; }
        .footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; font-size: 0.9em; }
        .stat-box { display: inline-block; padding: 15px 25px; margin: 5px; background: #f8f9fa; border-radius: 4px; text-align: center; }
        .stat-value { font-size: 24px; font-weight: bold; color: #333; }
        .stat-label { font-size: 12px; color: #666; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Strategy Comparison Report</h1>
        <p><strong>Strategy:</strong> {{ strategy_name }} | <strong>Generated:</strong> {{ timestamp }}</p>

        <div class="summary">
            <h3>{{ "✓ Strategies Aligned" if aligned else "✗ Differences Found" }}</h3>
            <div class="stat-box">
                <div class="stat-value">{{ "%.1f"|format(entry_match * 100) }}%</div>
                <div class="stat-label">Entry Match</div>
            </div>
            <div class="stat-box">
                <div class="stat-value">{{ "%.1f"|format(exit_match * 100) }}%</div>
                <div class="stat-label">Exit Match</div>
            </div>
            <div class="stat-box">
                <div class="stat-value">{{ "%.3f"|format(equity_corr) }}</div>
                <div class="stat-label">Equity Correlation</div>
            </div>
        </div>

        <h2>Metrics Comparison</h2>
        <table>
            <tr><th>Metric</th><th>Backtrader</th><th>VectorBT</th><th>Difference</th></tr>
            <tr>
                <td>Total Return</td>
                <td>{{ "%.2f"|format(bt_return * 100) }}%</td>
                <td>{{ "%.2f"|format(vbt_return * 100) }}%</td>
                <td class="{{ 'metric-good' if diff_return_raw and abs(diff_return_raw) < 0.05 else 'metric-neutral' }}">{{ diff_return }}</td>
            </tr>
            <tr>
                <td>Sharpe Ratio</td>
                <td>{{ "%.2f"|format(bt_sharpe) if bt_sharpe else "N/A" }}</td>
                <td>{{ "%.2f"|format(vbt_sharpe) if vbt_sharpe else "N/A" }}</td>
                <td>{{ diff_sharpe }}</td>
            </tr>
            <tr>
                <td>Max Drawdown</td>
                <td>{{ "%.2f"|format(bt_dd * 100) }}%</td>
                <td>{{ "%.2f"|format(vbt_dd * 100) }}%</td>
                <td>{{ diff_dd }}</td>
            </tr>
            <tr>
                <td>Win Rate</td>
                <td>{{ "%.2f"|format(bt_winrate * 100) }}%</td>
                <td>{{ "%.2f"|format(vbt_winrate * 100) }}%</td>
                <td>{{ diff_winrate }}</td>
            </tr>
            <tr>
                <td>Total Trades</td>
                <td>{{ bt_trades }}</td>
                <td>{{ vbt_trades }}</td>
                <td>{{ diff_trades }}</td>
            </tr>
        </table>

        <h2>Trade Matching</h2>
        <table>
            <tr><th>Category</th><th>Count</th></tr>
            <tr><td>Matched Trades</td><td>{{ trades_matched }}</td></tr>
            <tr><td>Backtrader Only</td><td>{{ trades_bt_only }}</td></tr>
            <tr><td>VectorBT Only</td><td>{{ trades_vbt_only }}</td></tr>
        </table>

        <div class="footer">
            <p>Generated by bt2vbt v0.1.0</p>
        </div>
    </div>
</body>
</html>
"""


@dataclass
class ComparisonReport:
    """A generated comparison report."""

    content: str
    format: str  # 'text', 'html', 'json'
    timestamp: datetime

    def save(self, path: str) -> None:
        """Save the report to a file."""
        with open(path, "w") as f:
            f.write(self.content)

    def __str__(self) -> str:
        return self.content


class ReportGenerator:
    """
    Generate comparison reports in various formats.

    Supports text, HTML, and JSON output formats.
    """

    def __init__(self):
        self._text_template = Template(TEXT_REPORT_TEMPLATE)
        self._html_template = Template(HTML_REPORT_TEMPLATE)

    def generate(
        self,
        comparison: DetailedComparison,
        format: str = "text",
        strategy_name: str | None = None,
    ) -> ComparisonReport:
        """
        Generate a comparison report.

        Args:
            comparison: DetailedComparison from StrategyComparator.
            format: Output format - 'text', 'html', or 'json'.
            strategy_name: Optional strategy name for the report title.

        Returns:
            ComparisonReport with generated content.
        """
        if format == "text":
            content = self._generate_text(comparison, strategy_name)
        elif format == "html":
            content = self._generate_html(comparison, strategy_name)
        elif format == "json":
            content = self._generate_json(comparison, strategy_name)
        else:
            raise ValueError(f"Unsupported format: {format}")

        return ComparisonReport(
            content=content,
            format=format,
            timestamp=datetime.now(),
        )

    def print_report(
        self,
        comparison: DetailedComparison,
        output: TextIO | None = None,
        strategy_name: str | None = None,
    ) -> None:
        """Print a text report to stdout or a file object."""
        report = self.generate(comparison, format="text", strategy_name=strategy_name)
        if output is None:
            print(report.content)
        else:
            output.write(report.content)

    def _get_template_context(
        self, comparison: DetailedComparison, strategy_name: str | None
    ) -> dict:
        """Build the template context dictionary."""
        c = comparison.comparison
        bt = c.bt_metrics
        vbt = c.vbt_metrics

        def format_diff(val: float | None) -> str:
            if val is None:
                return "N/A"
            if abs(val) == float("inf"):
                return "∞"
            return f"{val:+.1%}"

        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "strategy_name": strategy_name or "Unknown Strategy",
            "aligned": c.signals_aligned and c.metrics_aligned,
            "entry_match": c.entry_signal_match_rate,
            "exit_match": c.exit_signal_match_rate,
            "metrics_aligned": c.metrics_aligned,
            "equity_corr": comparison.equity_correlation,
            # Backtrader metrics
            "bt_return": bt.total_return,
            "bt_sharpe": bt.sharpe_ratio,
            "bt_dd": bt.max_drawdown,
            "bt_winrate": bt.win_rate,
            "bt_trades": bt.total_trades,
            # VectorBT metrics
            "vbt_return": vbt.total_return,
            "vbt_sharpe": vbt.sharpe_ratio,
            "vbt_dd": vbt.max_drawdown,
            "vbt_winrate": vbt.win_rate,
            "vbt_trades": vbt.total_trades,
            # Differences
            "diff_return": format_diff(c.metrics_diff.get("total_return")),
            "diff_return_raw": c.metrics_diff.get("total_return"),
            "diff_sharpe": format_diff(c.metrics_diff.get("sharpe_ratio")),
            "diff_dd": format_diff(c.metrics_diff.get("max_drawdown")),
            "diff_winrate": format_diff(c.metrics_diff.get("win_rate")),
            "diff_trades": format_diff(c.metrics_diff.get("total_trades")),
            # Signal counts
            "bt_entry_count": comparison.bt_result.signals["entry"].sum(),
            "vbt_entry_count": comparison.vbt_result.signals["entry"].sum(),
            "bt_exit_count": comparison.bt_result.signals["exit"].sum(),
            "vbt_exit_count": comparison.vbt_result.signals["exit"].sum(),
            # Timing
            "timing_diffs": c.signal_timing_diffs[:10],
            # Trades
            "trades_matched": c.trades_matched,
            "trades_bt_only": c.trades_bt_only,
            "trades_vbt_only": c.trades_vbt_only,
            "trade_diff": c.trade_count_diff,
            "matched_trades": comparison.matched_trades[:5],
        }

    def _generate_text(
        self, comparison: DetailedComparison, strategy_name: str | None
    ) -> str:
        """Generate text format report."""
        context = self._get_template_context(comparison, strategy_name)
        return self._text_template.render(**context)

    def _generate_html(
        self, comparison: DetailedComparison, strategy_name: str | None
    ) -> str:
        """Generate HTML format report."""
        context = self._get_template_context(comparison, strategy_name)
        return self._html_template.render(**context)

    def _generate_json(
        self, comparison: DetailedComparison, strategy_name: str | None
    ) -> str:
        """Generate JSON format report."""
        import json

        c = comparison.comparison
        bt = c.bt_metrics
        vbt = c.vbt_metrics

        data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "strategy_name": strategy_name or "Unknown",
                "version": "0.1.0",
            },
            "summary": {
                "signals_aligned": c.signals_aligned,
                "metrics_aligned": c.metrics_aligned,
                "entry_signal_match_rate": c.entry_signal_match_rate,
                "exit_signal_match_rate": c.exit_signal_match_rate,
                "equity_correlation": comparison.equity_correlation,
            },
            "backtrader_metrics": {
                "total_return": bt.total_return,
                "sharpe_ratio": bt.sharpe_ratio,
                "sortino_ratio": bt.sortino_ratio,
                "max_drawdown": bt.max_drawdown,
                "win_rate": bt.win_rate,
                "total_trades": bt.total_trades,
                "profit_factor": bt.profit_factor,
            },
            "vectorbt_metrics": {
                "total_return": vbt.total_return,
                "sharpe_ratio": vbt.sharpe_ratio,
                "sortino_ratio": vbt.sortino_ratio,
                "max_drawdown": vbt.max_drawdown,
                "win_rate": vbt.win_rate,
                "total_trades": vbt.total_trades,
                "profit_factor": vbt.profit_factor,
            },
            "metrics_diff": c.metrics_diff,
            "trade_matching": {
                "trades_matched": c.trades_matched,
                "trades_bt_only": c.trades_bt_only,
                "trades_vbt_only": c.trades_vbt_only,
                "trade_count_diff": c.trade_count_diff,
            },
            "signal_timing_diffs": c.signal_timing_diffs,
        }

        return json.dumps(data, indent=2, default=str)
