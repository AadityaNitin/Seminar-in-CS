# heart_disease_local Rashomon Summary

## Overview
- Total runs: 36
- Rashomon-selected runs: 29
- Best auc: 0.909732
- Best model type: GAM
- Best interaction limit: 0

## Stability Metrics
| metric | value |
| --- | --- |
| selected_models | 29 |
| interaction_overlap | 1.000000 |
| importance_variance | 0.000774 |
| prediction_disagreement | 0.030433 |

## Performance By Model Type
| model_type | count | mean_metric | max_metric |
| --- | --- | --- | --- |
| GA2M | 17 | 0.903621 | 0.907221 |
| GAM | 12 | 0.906654 | 0.909732 |

## Top Selected Configurations
| model_type | metric | seed | interaction_limit | learning_rate | l2 |
| --- | --- | --- | --- | --- | --- |
| GAM | 0.909732 | 0 | 0 | 0.050000 | 0.000000 |
| GAM | 0.909374 | 0 | 0 | 0.050000 | 0.001000 |
| GAM | 0.908895 | 1 | 0 | 0.010000 | 0.000000 |
| GAM | 0.908656 | 1 | 0 | 0.010000 | 0.001000 |
| GAM | 0.907819 | 1 | 0 | 0.050000 | 0.001000 |
| GA2M | 0.907221 | 0 | 5 | 0.050000 | 0.001000 |
| GA2M | 0.907102 | 0 | 10 | 0.050000 | 0.000000 |
| GA2M | 0.906863 | 0 | 5 | 0.050000 | 0.000000 |
| GAM | 0.906743 | 0 | 0 | 0.010000 | 0.000000 |
| GAM | 0.906624 | 1 | 0 | 0.050000 | 0.000000 |