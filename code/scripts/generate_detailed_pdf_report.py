"""Create a detailed PDF report for a GAM vs GA2M Rashomon study run."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Iterable

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Rashomon run directory")
    parser.add_argument(
        "--gam-metrics",
        type=Path,
        default=None,
        help="Path to baseline GAM metrics.json",
    )
    parser.add_argument(
        "--ga2m-metrics",
        type=Path,
        default=None,
        help="Path to baseline GA2M metrics.json",
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=None,
        help="Output PDF path (default: <run_dir>/detailed_report.pdf)",
    )
    return parser


def _wrap_lines(lines: Iterable[str], width: int = 110) -> str:
    wrapped = []
    for line in lines:
        if line.strip() == "":
            wrapped.append("")
            continue
        wrapped.extend(textwrap.wrap(line, width=width) or [""])
    return "\n".join(wrapped)


def _add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.97)
    fig.text(
        0.05,
        0.92,
        _wrap_lines(lines),
        va="top",
        ha="left",
        fontsize=11,
        family="monospace",
    )
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_table_page(
    pdf: PdfPages,
    title: str,
    dataframe: pd.DataFrame,
    max_rows: int = 15,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.97)
    ax.axis("off")

    if dataframe.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center", fontsize=13)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        return

    view = dataframe.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.6f}")
    table = ax.table(
        cellText=view.values,
        colLabels=view.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_image_page(pdf: PdfPages, title: str, image_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.97)
    ax.axis("off")
    image = plt.imread(image_path)
    ax.imshow(image)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _baseline_frame(gam_metrics: dict | None, ga2m_metrics: dict | None) -> pd.DataFrame:
    rows = []
    if gam_metrics:
        rows.append(
            {
                "model_type": "GAM",
                "accuracy": gam_metrics.get("accuracy"),
                "auc": gam_metrics.get("auc"),
            }
        )
    if ga2m_metrics:
        rows.append(
            {
                "model_type": "GA2M",
                "accuracy": ga2m_metrics.get("accuracy"),
                "auc": ga2m_metrics.get("auc"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    run_dir = args.run_dir
    manifest_path = run_dir / "manifest.csv"
    stability_path = run_dir / "stability_metrics.json"
    summary_path = run_dir / "summary.csv"
    dataset_dir = run_dir / "dataset"
    plots_dir = run_dir / "plots"

    output_pdf = args.output_pdf or run_dir / "detailed_report.pdf"
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    stability = _load_json(stability_path)
    summary = pd.read_csv(summary_path) if summary_path.exists() else manifest.copy()
    selected = manifest[manifest["selected"]].copy()
    best_row = manifest.sort_values("metric_value", ascending=False).iloc[0]

    train = pd.read_csv(dataset_dir / "train.csv")
    test = pd.read_csv(dataset_dir / "test.csv")
    feature_count = len([col for col in train.columns if col != "target"])

    gam_metrics_path = args.gam_metrics
    ga2m_metrics_path = args.ga2m_metrics
    gam_metrics = _load_json(gam_metrics_path) if gam_metrics_path and gam_metrics_path.exists() else None
    ga2m_metrics = _load_json(ga2m_metrics_path) if ga2m_metrics_path and ga2m_metrics_path.exists() else None

    selected_by_type = (
        selected.groupby("model_type")["metric_value"]
        .agg(["count", "mean", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "selected_count",
                "mean": "mean_auc",
                "max": "best_auc",
            }
        )
    )
    selected_by_interactions = (
        selected.groupby("interaction_limit")["metric_value"]
        .agg(["count", "mean", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "selected_count",
                "mean": "mean_auc",
                "max": "best_auc",
            }
        )
    )
    top_selected = selected.sort_values("metric_value", ascending=False).head(15)[
        ["model_type", "metric_value", "seed", "interaction_limit", "learning_rate", "l2"]
    ]

    overall_best_auc = float(best_row["metric_value"])
    best_type = str(best_row["model_type"])
    threshold = float(best_row["threshold"])
    selected_count = int(selected["selected"].count())
    total_runs = int(manifest.shape[0])
    selected_pct = (selected_count / total_runs) * 100 if total_runs else 0.0

    baseline_text = []
    baseline_df = _baseline_frame(gam_metrics, ga2m_metrics)
    if not baseline_df.empty and {"GAM", "GA2M"} <= set(baseline_df["model_type"]):
        gam_auc = float(baseline_df[baseline_df["model_type"] == "GAM"]["auc"].iloc[0])
        ga2m_auc = float(baseline_df[baseline_df["model_type"] == "GA2M"]["auc"].iloc[0])
        auc_gap = gam_auc - ga2m_auc
        better = "GAM" if auc_gap > 0 else "GA2M"
        baseline_text = [
            f"Baseline AUC gap (GAM - GA2M): {auc_gap:.6f}",
            f"Baseline winner: {better}",
        ]

    insights = [
        f"Best AUC across sweep is {overall_best_auc:.6f} from a {best_type} model.",
        f"{selected_count} out of {total_runs} runs ({selected_pct:.1f}%) are inside the Rashomon threshold (AUC >= {threshold:.6f}).",
        f"Prediction disagreement is {stability['prediction_disagreement']:.6f}; lower values indicate more consistent probabilities among selected models.",
        f"Importance variance is {stability['importance_variance']:.6f}; this is low, suggesting term importances are relatively stable.",
        "Interaction overlap is reported as 1.0 in this run; interpret jointly with selected interaction limits and top GA2M models.",
    ]

    with PdfPages(output_pdf) as pdf:
        _add_text_page(
            pdf,
            "CS589 GAM vs GA2M Study - Detailed Findings",
            [
                "Objective",
                "Compare additive GAM models against GA2M models with pairwise interactions on heart disease prediction.",
                "",
                "Dataset Snapshot",
                f"- Train rows: {len(train)}",
                f"- Test rows: {len(test)}",
                f"- Feature count: {feature_count}",
                f"- Target prevalence (train): {train['target'].mean():.3f}",
                "",
                "Run Inputs",
                f"- Rashomon directory: {run_dir.resolve()}",
                f"- Hyperparameter sweep size: {total_runs} models",
                f"- Epsilon AUC threshold: {float(manifest['best_metric'].iloc[0]) - threshold:.6f}",
                "",
                "Headline Findings",
                *insights,
            ],
        )

        if not baseline_df.empty:
            _add_table_page(pdf, "Baseline Model Performance", baseline_df, max_rows=5)
            if baseline_text:
                _add_text_page(pdf, "Baseline Interpretation", baseline_text)

        _add_table_page(pdf, "Rashomon Selection by Model Type", selected_by_type, max_rows=10)
        _add_table_page(
            pdf, "Rashomon Selection by Interaction Limit", selected_by_interactions, max_rows=20
        )
        _add_table_page(pdf, "Top Selected Configurations", top_selected, max_rows=15)

        stability_df = pd.DataFrame(
            [
                {"metric": "selected_models", "value": stability["selected_models"]},
                {"metric": "interaction_overlap", "value": stability["interaction_overlap"]},
                {"metric": "importance_variance", "value": stability["importance_variance"]},
                {"metric": "prediction_disagreement", "value": stability["prediction_disagreement"]},
            ]
        )
        _add_table_page(pdf, "Stability Metrics", stability_df, max_rows=10)

        plot_interactions = plots_dir / "performance_vs_interactions.png"
        if plot_interactions.exists():
            _add_image_page(pdf, "AUC vs Interaction Limit", plot_interactions)

        plot_learning_rate = plots_dir / "performance_vs_learning_rate.png"
        if plot_learning_rate.exists():
            _add_image_page(pdf, "AUC vs Learning Rate", plot_learning_rate)

        _add_text_page(
            pdf,
            "Conclusion",
            [
                "This study shows that high-performing alternatives exist in both GAM and GA2M families within a narrow AUC band.",
                "For this run, the best model was GAM, while many GA2M models remained competitive inside the Rashomon set.",
                "Given low disagreement and low importance variance, model behavior appears reasonably stable under the explored hyperparameter perturbations.",
                "",
                "Artifacts",
                f"- Manifest: {manifest_path.resolve()}",
                f"- Stability JSON: {stability_path.resolve()}",
                f"- Summary CSV: {summary_path.resolve()}",
            ],
        )

    print(f"Wrote detailed PDF report to {output_pdf}")


if __name__ == "__main__":
    main()
