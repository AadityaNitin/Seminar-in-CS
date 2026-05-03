# diabetes_012_health_indicators_BRFSS2015 Rashomon Summary

## Overview
- Total runs: 81
- Rashomon-selected runs: 81
- Best auc: 0.784780
- Best model type: GA2M
- Best interaction limit: 10

## Stability Metrics
| metric | value |
| --- | --- |
| selected_models | 81 |
| interaction_overlap | 1.000000 |
| importance_variance | 0.000050 |
| prediction_disagreement | 0.006106 |

## Performance By Model Type
| model_type | count | mean_metric | max_metric |
| --- | --- | --- | --- |
| GA2M | 54 | 0.784361 | 0.784780 |
| GAM | 27 | 0.781431 | 0.781599 |

## Top Selected Configurations
| model_type | metric | seed | interaction_limit | learning_rate | l2 |
| --- | --- | --- | --- | --- | --- |
| GA2M | 0.784780 | 1 | 10 | 0.010000 | 0.000000 |
| GA2M | 0.784772 | 1 | 10 | 0.100000 | 0.010000 |
| GA2M | 0.784769 | 2 | 10 | 0.100000 | 0.000000 |
| GA2M | 0.784769 | 2 | 10 | 0.100000 | 0.001000 |
| GA2M | 0.784766 | 2 | 10 | 0.100000 | 0.010000 |
| GA2M | 0.784763 | 1 | 10 | 0.010000 | 0.001000 |
| GA2M | 0.784760 | 1 | 10 | 0.010000 | 0.010000 |
| GA2M | 0.784702 | 1 | 10 | 0.100000 | 0.000000 |
| GA2M | 0.784699 | 1 | 10 | 0.100000 | 0.001000 |
| GA2M | 0.784691 | 1 | 10 | 0.050000 | 0.010000 |