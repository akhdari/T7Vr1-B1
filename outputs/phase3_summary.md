# T7Vr1-B1 Phase 3 results summary

## Evaluation comparison

| Evaluation | Model | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Reference nested RepeatedKFold 5x3 | ElasticNet | 0.7245 +/- 0.0111 | 0.9951 +/- 0.0221 | 0.0276 +/- 0.0071 |
| Reference nested RepeatedKFold 5x3 | DummyRegressor(mean) | 0.7466 +/- 0.0104 | 1.0094 +/- 0.0233 | -0.0005 +/- 0.0008 |
| S1 80/20 mean over seeds 42-51 | ElasticNet | 0.7330 +/- 0.0115 | 1.0130 +/- 0.0231 | 0.0264 +/- 0.0063 |
| S1 80/20 mean over seeds 42-51 | DummyRegressor(mean) | 0.7542 +/- 0.0113 | 1.0270 +/- 0.0251 | -0.0005 +/- 0.0008 |
| S2 10/90 seed 42 | ElasticNet | 0.7410 | 1.0045 | 0.0125 |
| S2 10/90 seed 42 | DummyRegressor(mean) | 0.7470 | 1.0109 | -0.0000 |
| S3 day/night seed 42 | ElasticNet | 0.8051 | 1.1162 | -0.0128 |
| S3 day/night seed 42 | DummyRegressor(mean) | 0.7946 | 1.1210 | -0.0217 |
| A1 full features (reference) | ElasticNet | 0.7245 +/- 0.0111 | 0.9951 +/- 0.0221 | 0.0276 +/- 0.0071 |
| A1 without weather/light | ElasticNet | 0.7264 +/- 0.0113 | 0.9963 +/- 0.0223 | 0.0253 +/- 0.0068 |

The reference protocol is nested RepeatedKFold (5 folds x 3 repeats, random_state=42). Inner 5-fold CV selects encoding, target transform, alpha and l1_ratio using only each outer training fold. StandardScaler is fixed on for the primary model as required by the assignment; max_iter=5000. The Phase 2 alpha=0.01 and l1_ratio=0.8 are the initial candidate configuration; selected parameters are recorded per outer fold/seed. This intentionally replaces fixed Phase 2 parameters in Phase 3 because the prior Phase 2 training rows overlap several required outer test sets.

S1 uses 10 nested 80/20 splits with seeds 42-51; S2 uses one nested 10/90 split with seed 42. The dataset has no year/date column, so S3 trains on daytime accidents (06:00-17:59) and tests on nighttime accidents (8,840/4,223). Inner selection uses only the corresponding training portion.

Reference metrics are outer-fold means and sample SDs. Residual plots and subgroup errors use one averaged cross-fitted prediction per accident from the three outer repeats; no prediction used to compute these residuals comes from a model trained on that accident.

## Residual patterns

Positive residuals mean casualties were underpredicted; negative residuals mean overprediction. Circumstance-level groups require at least 30 accidents and are descriptive, not causal:

| Circumstance | Category | n | Mean absolute error | Mean residual |
|---|---|---:|---:|---:|
| Type_of_vehicle | Ridden horse | 82 | 0.876 | 0.097 |
| Light_conditions | Darkness - no lighting | 223 | 0.870 | 0.062 |
| Age_band_of_driver | Under 18 | 864 | 0.857 | 0.034 |
| Types_of_Junction | T | 109 | 0.847 | -0.007 |
| Type_of_collision | Collision with animals | 171 | 0.833 | 0.070 |

Casualty counts are small and right-skewed (mostly one or two), while features describe recorded circumstances rather than the full causal context. R2 is therefore expected to be low, predictions tend toward the mean, and rare large counts are harder to predict. Police-recorded data may contain reporting and documentation bias. Predictions can be fractional; Poisson deviance clips predictions to positive values only for that optional metric.

## A1 ablation: weather and light

Paired outer-fold change (without weather/light minus full): MAE +0.00193 +/- 0.00060, RMSE +0.00120 +/- 0.00064, R2 -0.00234 +/- 0.00123. The ablation uses the same outer folds and each fold's full-feature-selected configuration; this is not a causal conclusion.

## Remaining work for the final report and group comparison

- Obtain the other G1 pairs' reference results and compare MAE, RMSE, R2, variability, and fit/prediction time under the same outer protocol.
- Discuss hypotheses, target transformation and scaling results; explain the nested-selection change from fixed Phase 2 parameters.
- Complete the 8-page report with dataset exploration, preprocessing rationale, ElasticNet objective, limitations/reporting bias, and citations.
- Prepare the 10-slide presentation (7 minutes plus questions) and verify pairs use the same features and reference split protocol.

Figures are in `outputs/figures/`; comparison data are in `outputs/phase3_comparison.csv`, and cross-fitted circumstance errors are in `outputs/phase3_residual_error_by_circumstance.csv`.