# diabetes_binary_health_indicators_BRFSS2015 Rashomon Summary

## Overview
- Total runs: 81
- Rashomon-selected runs: 81
- Best auc: 0.828299
- Best model type: GA2M
- Best interaction limit: 10

## Stability Metrics
| metric | value |
| --- | --- |
| selected_models | 81 |
| interaction_overlap | 1.000000 |
| importance_variance | 0.000205 |
| prediction_disagreement | 0.008235 |

## Performance By Model Type
| model_type | count | mean_metric | max_metric |
| --- | --- | --- | --- |
| GA2M | 54 | 0.827703 | 0.828299 |
| GAM | 27 | 0.824837 | 0.824900 |

## Top Selected Configurations
| model_type | metric | seed | interaction_limit | learning_rate | l2 |
| --- | --- | --- | --- | --- | --- |
| GA2M | 0.828299 | 2 | 10 | 0.100000 | 0.010000 |
| GA2M | 0.828298 | 2 | 10 | 0.100000 | 0.001000 |
| GA2M | 0.828298 | 2 | 10 | 0.100000 | 0.000000 |
| GA2M | 0.828263 | 2 | 10 | 0.010000 | 0.001000 |
| GA2M | 0.828125 | 2 | 10 | 0.050000 | 0.001000 |
| GA2M | 0.828124 | 2 | 10 | 0.050000 | 0.000000 |
| GA2M | 0.828111 | 2 | 10 | 0.050000 | 0.010000 |
| GA2M | 0.828105 | 1 | 10 | 0.050000 | 0.010000 |
| GA2M | 0.828095 | 0 | 10 | 0.050000 | 0.010000 |
| GA2M | 0.828091 | 0 | 10 | 0.050000 | 0.001000 |