"""Generate plots and a summary CSV for the GAM vs GA2M study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gam_ga2m.reporting import build_summary_dataframe, plot_performance_diagnostics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to the manifest.csv produced by the sweep")
    parser.add_argument("stability", type=Path, help="Path to stability_metrics.json")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Output CSV that aggregates sweep + stability metrics",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Directory where diagnostic plots will be saved",
    )
    parser.add_argument(
        "--summary-report",
        type=Path,
        default=None,
        help="Output Markdown report path with human-readable findings",
    )
    return parser


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _markdown_table(columns: list[str], rows: list[list]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(_format_value(v) for v in row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _write_markdown_report(
    summary: pd.DataFrame,
    stability: dict,
    summary_path: Path,
    report_path: Path,
    plots_dir: Path,
) -> None:
    selected = summary[summary["selected"]].copy()
    metric_name = summary["metric"].iloc[0] if "metric" in summary.columns and not summary.empty else "metric"
    best_row = summary.sort_values("metric_value", ascending=False).iloc[0]
    by_type = (
        selected.groupby("model_type")["metric_value"]
        .agg(["count", "mean", "max"])
        .reset_index()
        if not selected.empty and "model_type" in selected.columns
        else pd.DataFrame(columns=["model_type", "count", "mean", "max"])
    )

    top_selected = (
        selected.sort_values("metric_value", ascending=False)
        .head(10)[["model_type", "metric_value", "seed", "interaction_limit", "learning_rate", "l2"]]
        if not selected.empty
        else pd.DataFrame(columns=["model_type", "metric_value", "seed", "interaction_limit", "learning_rate", "l2"])
    )

    stability_rows = [
        ["selected_models", stability.get("selected_models", "n/a")],
        ["interaction_overlap", stability.get("interaction_overlap", "n/a")],
        ["importance_variance", stability.get("importance_variance", "n/a")],
        ["prediction_disagreement", stability.get("prediction_disagreement", "n/a")],
    ]

    sections = [
        "# GAM vs GA2M Study Report",
        "",
        "## Overview",
        f"- Total runs: {len(summary)}",
        f"- Rashomon-selected runs: {len(selected)}",
        f"- Best {metric_name}: {_format_value(float(best_row['metric_value']))}",
        f"- Best model type: {best_row.get('model_type', 'n/a')}",
        f"- Best interaction limit: {best_row.get('interaction_limit', 'n/a')}",
        f"- CSV summary: `{summary_path.resolve()}`",
        f"- Plots: `{plots_dir.resolve()}`",
        "",
        "## Stability Metrics",
        _markdown_table(["metric", "value"], stability_rows),
        "",
        "## Performance by Model Type (Selected Only)",
        _markdown_table(
            ["model_type", "count", f"mean_{metric_name}", f"max_{metric_name}"],
            by_type[["model_type", "count", "mean", "max"]].values.tolist(),
        )
        if not by_type.empty
        else "No selected models to summarize.",
        "",
        "## Top Selected Configurations",
        _markdown_table(
            ["model_type", metric_name, "seed", "interaction_limit", "learning_rate", "l2"],
            top_selected.values.tolist(),
        )
        if not top_selected.empty
        else "No selected models to list.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    stability = json.loads(args.stability.read_text())
    records = []
    for rec in manifest.to_dict("records"):
        rec.update(stability)
        records.append(rec)
    summary = build_summary_dataframe(records)

    summary_path = args.summary_csv or args.manifest.parent / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    plots_dir = args.plots_dir or args.manifest.parent / "plots"
    plot_performance_diagnostics(summary, plots_dir)

    report_path = args.summary_report or args.manifest.parent / "summary_report.md"
    _write_markdown_report(
        summary=summary,
        stability=stability,
        summary_path=summary_path,
        report_path=report_path,
        plots_dir=plots_dir,
    )
    print(
        f"Wrote summary to {summary_path}, plots to {plots_dir}, and report to {report_path}"
    )


if __name__ == "__main__":
    main()
