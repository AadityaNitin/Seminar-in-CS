"""Generate interaction-term reports from GA2M models or Rashomon manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import pandas as pd

from gam_ga2m.metrics import extract_interaction_terms


def _bootstrap_local_site_packages() -> None:
    for site_packages in REPO_ROOT.glob(".venv/lib/python*/site-packages"):
        if str(site_packages) not in sys.path:
            sys.path.append(str(site_packages))


_bootstrap_local_site_packages()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Path to a GA2M model.joblib or to a Rashomon manifest.csv",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of interaction rows to show in the output tables",
    )
    parser.add_argument(
        "--top-k-per-model",
        type=int,
        default=5,
        help="For manifest input, number of top interactions to keep from each model",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output CSV path",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output Markdown report path",
    )
    return parser


def _load_model(model_path: Path):
    return joblib.load(model_path)


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No interaction terms found."
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = [
        "| " + " | ".join(_format_value(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *body])


def summarize_single_model(model_path: Path, top_k: int) -> pd.DataFrame:
    model = _load_model(model_path)
    terms = extract_interaction_terms(model, top_k=None)
    rows = [
        {"rank": rank, "interaction": name, "importance": importance}
        for rank, (name, importance) in enumerate(terms, start=1)
    ]
    return pd.DataFrame(rows).head(top_k)


def summarize_manifest(manifest_path: Path, top_k: int, top_k_per_model: int) -> tuple[pd.DataFrame, int]:
    manifest = pd.read_csv(manifest_path)
    selected = manifest.copy()
    if "selected" in selected.columns:
        selected = selected[selected["selected"]]
    if "model_type" in selected.columns:
        selected = selected[selected["model_type"] == "GA2M"]

    rows = []
    for model_path in selected["model_path"]:
        model = _load_model(Path(model_path))
        terms = extract_interaction_terms(model, top_k=top_k_per_model)
        for rank, (name, importance) in enumerate(terms, start=1):
            rows.append(
                {
                    "model_path": model_path,
                    "interaction": name,
                    "importance": importance,
                    "within_model_rank": rank,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["interaction", "models", "share_of_models", "mean_importance", "max_importance", "best_rank"]), len(selected)

    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby("interaction")
        .agg(
            models=("model_path", "nunique"),
            mean_importance=("importance", "mean"),
            max_importance=("importance", "max"),
            best_rank=("within_model_rank", "min"),
        )
        .reset_index()
    )
    total_models = max(selected["model_path"].nunique(), 1)
    summary["share_of_models"] = summary["models"] / total_models
    summary = summary[
        ["interaction", "models", "share_of_models", "mean_importance", "max_importance", "best_rank"]
    ].sort_values(
        ["models", "mean_importance", "max_importance"],
        ascending=[False, False, False],
    )
    return summary.head(top_k), total_models


def write_markdown_report(
    source: Path,
    output_path: Path,
    summary: pd.DataFrame,
    *,
    total_models: int | None = None,
) -> None:
    lines = [
        "# Interaction Term Report",
        "",
        f"- Source: `{source.resolve()}`",
    ]
    if total_models is not None:
        lines.append(f"- Selected GA2M models analyzed: {total_models}")
        lines.append("- Table columns: `models` counts how many selected GA2M models include the pair in their top interactions.")
    lines.extend(
        [
            "",
            "## Top Interaction Terms",
            _markdown_table(summary),
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def main() -> None:
    args = build_parser().parse_args()
    source = args.source

    if source.name == "manifest.csv":
        summary, total_models = summarize_manifest(
            manifest_path=source,
            top_k=args.top_k,
            top_k_per_model=args.top_k_per_model,
        )
        csv_path = args.output_csv or source.parent / "interaction_summary.csv"
        md_path = args.output_md or source.parent / "interaction_summary.md"
        summary.to_csv(csv_path, index=False)
        write_markdown_report(source, md_path, summary, total_models=total_models)
        print(f"Wrote interaction summary CSV to {csv_path} and Markdown report to {md_path}")
        return

    summary = summarize_single_model(source, top_k=args.top_k)
    csv_path = args.output_csv or source.with_name("interaction_terms.csv")
    md_path = args.output_md or source.with_name("interaction_terms.md")
    summary.to_csv(csv_path, index=False)
    write_markdown_report(source, md_path, summary)
    print(f"Wrote interaction summary CSV to {csv_path} and Markdown report to {md_path}")


if __name__ == "__main__":
    main()
