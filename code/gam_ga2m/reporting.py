"""Reporting helpers for Rashomon study summaries and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def build_summary_dataframe(records: list[dict]) -> pd.DataFrame:
    """Convert merged manifest/stability records into a flat summary frame."""

    frame = pd.DataFrame.from_records(records)
    if "selected" in frame.columns:
        frame["selected"] = frame["selected"].astype(bool)
    return frame


def _plot_metric_against_column(
    summary: pd.DataFrame,
    x_col: str,
    x_label: str,
    output_path: Path,
) -> None:
    if x_col not in summary.columns or "metric_value" not in summary.columns or summary.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    sns.set_theme(style="whitegrid")
    sns.scatterplot(
        data=summary,
        x=x_col,
        y="metric_value",
        hue="model_type" if "model_type" in summary.columns else None,
        style="selected" if "selected" in summary.columns else None,
        s=80,
    )
    plt.xlabel(x_label)
    plt.ylabel(summary["metric"].iloc[0].upper() if "metric" in summary.columns else "Metric")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_performance_diagnostics(summary: pd.DataFrame, plots_dir: Path) -> None:
    """Generate simple diagnostics relating score to interaction count and learning rate."""

    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_metric_against_column(
        summary=summary,
        x_col="interaction_limit",
        x_label="Interaction Limit",
        output_path=plots_dir / "performance_vs_interactions.png",
    )
    _plot_metric_against_column(
        summary=summary,
        x_col="learning_rate",
        x_label="Learning Rate",
        output_path=plots_dir / "performance_vs_learning_rate.png",
    )
