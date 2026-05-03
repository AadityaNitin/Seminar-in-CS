# Combined Results Summary

## Dataset-Level Overview

| dataset | best_model_type | best_auc | best_ga2m_minus_gam | selected_runs | interaction_overlap | importance_variance | prediction_disagreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diabetes_binary_health_indicators_BRFSS2015 | GA2M | 0.828299 | 0.003398 | 81 | 1.000000 | 0.000205 | 0.008235 |
| diabetes_binary_5050split_health_indicators_BRFSS2015 | GA2M | 0.833901 | 0.001760 | 81 | 1.000000 | 0.000152 | 0.015125 |
| diabetes_012_health_indicators_BRFSS2015 | GA2M | 0.784780 | 0.003181 | 81 | 1.000000 | 0.000050 | 0.006106 |
| heart_disease_local | GAM | 0.909732 | -0.002511 | 29 | 1.000000 | 0.000774 | 0.030433 |

## Baseline Diabetes Results

| dataset | baseline_gam_auc | baseline_ga2m_auc | baseline_auc_delta | baseline_gam_accuracy | baseline_ga2m_accuracy | baseline_accuracy_delta |
| --- | --- | --- | --- | --- | --- | --- |
| diabetes_binary_health_indicators_BRFSS2015 | 0.824839 | 0.828080 | 0.003241 | 0.866840 | 0.867392 | 0.000552 |
| diabetes_binary_5050split_health_indicators_BRFSS2015 | 0.832074 | 0.833887 | 0.001813 | 0.753094 | 0.755004 | 0.001910 |
| diabetes_012_health_indicators_BRFSS2015 | 0.781506 | 0.784093 | 0.002586 | 0.849870 | 0.850698 | 0.000828 |

## Quick Interpretation

- GA2M is best on all three diabetes datasets, with modest positive AUC gains.
- GAM is best on the local heart-disease dataset.
- Interaction summary files inside each Rashomon folder show which pairwise terms recur across the selected GA2M models.
