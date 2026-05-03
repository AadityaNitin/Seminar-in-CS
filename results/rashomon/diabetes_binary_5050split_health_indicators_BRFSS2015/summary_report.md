# diabetes_binary_5050split_health_indicators_BRFSS2015 Rashomon Summary

## Overview
- Total runs: 81
- Rashomon-selected runs: 81
- Best auc: 0.833901
- Best model type: GA2M
- Best interaction limit: 10

## Stability Metrics
| metric | value |
| --- | --- |
| selected_models | 81 |
| interaction_overlap | 1.000000 |
| importance_variance | 0.000152 |
| prediction_disagreement | 0.015125 |

## Performance By Model Type
| model_type | count | mean_metric | max_metric |
| --- | --- | --- | --- |
| GA2M | 54 | 0.833562 | 0.833901 |
| GAM | 27 | 0.832017 | 0.832140 |

## Top Selected Configurations
| model_type | metric | seed | interaction_limit | learning_rate | l2 |
| --- | --- | --- | --- | --- | --- |
| GA2M | 0.833901 | 0 | 10 | 0.050000 | 0.010000 |
| GA2M | 0.833880 | 0 | 10 | 0.100000 | 0.010000 |
| GA2M | 0.833880 | 0 | 10 | 0.100000 | 0.001000 |
| GA2M | 0.833866 | 0 | 10 | 0.050000 | 0.000000 |
| GA2M | 0.833864 | 0 | 10 | 0.050000 | 0.001000 |
| GA2M | 0.833853 | 1 | 10 | 0.050000 | 0.010000 |
| GA2M | 0.833845 | 1 | 10 | 0.050000 | 0.000000 |
| GA2M | 0.833843 | 1 | 10 | 0.050000 | 0.001000 |
| GA2M | 0.833836 | 0 | 10 | 0.100000 | 0.000000 |
| GA2M | 0.833818 | 2 | 10 | 0.100000 | 0.000000 |