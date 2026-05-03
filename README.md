# Seminar Final Submission

This folder is a cleaned submission package containing only the heart-disease and diabetes materials from the project.

## Included Contents

- `code/`: reusable modules and scripts used for data loading, EBM training, Rashomon summaries, and interaction reporting.
- `notebooks/`: the diabetes Colab notebook used for the diabetes runs.
- `data/`: the diabetes raw CSVs and the prepared heart-disease local splits.
- `results/baseline/`: the baseline GAM vs GA2M diabetes comparison table.
- `results/rashomon/`: full Rashomon artifacts for the three diabetes datasets and the local heart-disease dataset.

## Start Here

- Open `results/combined_results_summary.md` for the one-page overview.
- For each dataset, open `results/rashomon/<dataset>/summary_report.md` first.
- For interaction interpretation, open `results/rashomon/<dataset>/interaction_summary.md` and `best_ga2m_interaction_terms.md`.

## Notes

- The multiclass `diabetes_012` Rashomon run was originally split across `artifacts/` and `content/`; this package merges it into one self-contained folder.
- Existing legacy PDFs and plots were preserved where they already existed in the source artifacts.
- No original project data was deleted; this is a separate submission copy.
