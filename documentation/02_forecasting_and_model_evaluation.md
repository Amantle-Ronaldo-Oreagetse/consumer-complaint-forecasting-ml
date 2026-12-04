# Forecasting and Model Evaluation

## 1. Introduction

Following data inspection and preparation, the project proceeded to the development and evaluation of monthly consumer complaint forecasting models.

The objective was to identify a forecasting method capable of estimating future monthly complaint volumes using historical complaint patterns.

The prepared dataset contains 74 consecutive monthly observations covering June 2017 to July 2023.

The forecasting target is the monthly number of consumer complaints submitted to the Consumer Financial Protection Bureau (CFPB).

The modelling process included:

1. Chronological dataset splitting.
2. Baseline forecasting.
3. Exponential smoothing model development.
4. Rolling-origin validation.
5. Model comparison and selection.
6. Final evaluation on an untouched test period.
7. Forecast error analysis.

The final model selection was based on validation performance rather than the results obtained from the final test period.

## 2. Forecasting Methodology

### 2.1 Time Series Forecasting Approach

The project was treated as a univariate time series forecasting problem.

The target variable was the monthly complaint count.

Unlike conventional machine learning approaches that randomly divide observations into training and testing sets, time series forecasting requires chronological separation.

This prevents future observations from being used to predict earlier observations.

The modelling process therefore preserved the original temporal order of the data.

### 2.2 Forecast Evaluation Metrics

Three primary evaluation metrics were used:

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted complaint counts.

A lower MAE indicates that predictions are closer to the observed values on average.

**Root Mean Squared Error (RMSE)**

RMSE measures the square root of the average squared prediction errors.

Because errors are squared before averaging, RMSE gives greater weight to large forecasting errors.

This is particularly relevant when evaluating a series containing unusually high complaint volumes.

**Weighted Absolute Percentage Error (WAPE)**

WAPE expresses the sum of absolute forecasting errors as a proportion of the total actual complaint volume.

It provides a percentage-based measure of forecasting accuracy.

Lower values of all three metrics indicate better forecasting performance.

MAE and RMSE are expressed in complaint counts, while WAPE is expressed as a percentage.

## 3. Chronological Data Splitting

The 74 monthly observations were divided into two validation folds and one final test period.

Each validation fold used an expanding training window and a subsequent 12-month validation period.

The final test period was kept separate from model selection.

### 3.1 Validation and Test Periods

| Dataset | Training period | Evaluation period | Training observations | Evaluation observations |
|---|---|---|---:|---:|
| Fold 1 | June 2017 – July 2020 | August 2020 – July 2021 | 38 | 12 |
| Fold 2 | June 2017 – July 2021 | August 2021 – July 2022 | 50 | 12 |
| Final test | June 2017 – July 2022 | August 2022 – July 2023 | 62 | 12 |

Each evaluation period covered 12 consecutive months.

The expanding-window approach allowed the models to be evaluated under different historical training conditions.

Fold 1 used a shorter training history, while Fold 2 incorporated an additional year of observations.

The final test period represented the most recent 12 months available in the prepared dataset.

### 3.2 Protection of the Final Test Period

The final test period was not used for model selection or parameter tuning.

Model comparisons and the preferred model decision were based on the two validation folds.

Only after selecting the preferred forecasting method was the final test period used to assess its performance alongside the other candidate models.

This separation reduces the risk of selecting a model based on information from the final evaluation period.

## 4. Baseline Forecasting Models

Two baseline forecasting methods were implemented.

Baseline models provide reference performance against which more advanced forecasting methods can be compared.

### 4.1 Naive Forecast

The naive forecasting method uses the last observed training value as the forecast for every month in the evaluation period.

For example, if the final training observation is 1,044 complaints, the model forecasts 1,044 complaints for each month of the subsequent 12-month period.

This method assumes that the most recently observed complaint volume remains representative of the near future.

### 4.2 Seasonal Naive Forecast

The seasonal naive method uses the observation from the same calendar month in the previous year.

For example, an August forecast uses the previous August's observed complaint count.

This method assumes that annual seasonal patterns repeat over time.

### 4.3 Baseline Validation Results

The following results were obtained:

| Model | Fold | MAE | RMSE | WAPE |
|---|---|---:|---:|---:|
| Naive | 1 | 245.167 | 260.789 | 26.966% |
| Seasonal Naive | 1 | 245.833 | 270.157 | 27.039% |
| Naive | 2 | 64.833 | 83.559 | 6.744% |
| Seasonal Naive | 2 | 65.167 | 84.790 | 6.779% |

The results show substantial differences between the two validation periods.

Both baseline methods performed relatively poorly in Fold 1 but considerably better in Fold 2.

This indicates that forecasting difficulty varied across historical periods.

### 4.4 Baseline Final Test Results

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Naive | 151.833 | 234.483 | 12.743% |
| Seasonal Naive | 233.167 | 291.972 | 19.569% |

The naive model outperformed the seasonal naive model on the final test period.

This suggests that simply repeating the most recent observed complaint volume provided a stronger baseline than assuming that the previous year's monthly pattern would repeat.

## 5. Exponential Smoothing Models

Three exponential smoothing methods were evaluated.

Exponential smoothing methods estimate future values using weighted information from historical observations.

They are suitable candidates for time series forecasting, particularly when recent observations and underlying trend patterns are important.

### 5.1 Holt Linear Trend

Holt's linear trend method models the level and trend components of a time series.

It allows the forecast to reflect an underlying upward or downward trend rather than assuming a constant level.

The method does not explicitly model seasonality.

### 5.2 Holt Damped Trend

Holt's damped trend method extends the linear trend approach by gradually reducing the contribution of the estimated trend as the forecast horizon increases.

This prevents the trend from continuing indefinitely at its full estimated rate.

It is useful when a historical trend exists but may not continue at the same rate over longer forecast horizons.

### 5.3 Holt-Winters Additive

The additive Holt-Winters method models three components:

- Level.
- Trend.
- Seasonality.

The seasonal component is additive, meaning seasonal effects are represented as absolute changes around the underlying level and trend.

This method was included to investigate whether an explicit repeating seasonal component improved forecasting performance.

### 5.4 Model Configuration

The exponential smoothing models were fitted independently on each training fold.

The Holt Damped Trend model used the following configuration:

```python
ExponentialSmoothing(
    series,
    trend="add",
    damped_trend=True,
    seasonal=None,
    initialization_method="estimated"
).fit(optimized=True)
```

The model parameters were estimated from the training observations.

No final test observations were used during validation model fitting or model selection.

## 6. Validation Model Comparison

The baseline and exponential smoothing models were compared using the two validation folds.

Five candidate models were evaluated:

1. Naive.
2. Seasonal Naive.
3. Holt Linear Trend.
4. Holt Damped Trend.
5. Holt-Winters Additive.

### 6.1 Fold 1 Results

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Holt Damped | 229.340 | 245.970 | 25.225% |
| Holt Linear | 233.019 | 249.780 | 25.630% |
| Naive | 245.167 | 260.789 | 26.966% |
| Seasonal Naive | 245.833 | 270.157 | 27.039% |
| Holt-Winters Additive | 292.439 | 316.495 | 32.166% |

Holt Damped Trend achieved the best performance across all three metrics in Fold 1.

It outperformed both baseline methods and the other exponential smoothing candidates.

However, all five models produced relatively large errors during this period.

### 6.2 Fold 2 Results

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Holt-Winters Additive | 62.701 | 74.491 | 6.522% |
| Holt Damped | 63.856 | 76.961 | 6.642% |
| Holt Linear | 64.733 | 76.742 | 6.734% |
| Naive | 64.833 | 83.559 | 6.744% |
| Seasonal Naive | 65.167 | 84.790 | 6.779% |

Holt-Winters Additive achieved the best performance in Fold 2.

However, the differences between the five models were relatively small.

Holt Damped Trend remained competitive, ranking second across the three metrics.

### 6.3 Combined Validation Results

The two validation folds contained 24 evaluation observations in total.

The combined metrics were calculated across these observations.

| Model | MAE | RMSE | WAPE | Overall rank |
|---|---:|---:|---:|---:|
| Holt Damped | 146.598 | 182.242 | 15.675% | 1 |
| Holt Linear | 148.876 | 184.769 | 15.918% | 2 |
| Naive | 155.000 | 193.640 | 16.573% | 3 |
| Seasonal Naive | 155.500 | 200.218 | 16.627% | 4 |
| Holt-Winters Additive | 177.570 | 229.911 | 18.986% | 5 |

Holt Damped Trend achieved the best combined validation performance.

Compared with the naive baseline, it reduced:

- MAE by approximately 5.42%.
- RMSE by approximately 5.89%.
- WAPE by approximately 5.42%.

These improvements were relatively modest.

Nevertheless, Holt Damped Trend performed consistently well across the two validation folds and achieved the best combined validation metrics.

### 6.4 Validation Model Selection

Holt Damped Trend was selected as the preferred model based on its combined validation performance.

The decision was supported by:

- The lowest combined MAE.
- The lowest combined RMSE.
- The lowest combined WAPE.
- The best performance in Fold 1.
- Competitive performance in Fold 2.

Although Holt-Winters Additive performed best in Fold 2, it had the weakest combined validation performance.

The selected model was therefore Holt Damped Trend.

Importantly, this decision was made before examining final test performance.

## 7. Validation Error Analysis

Additional error analysis was conducted to understand the behaviour of the candidate models beyond their aggregate evaluation metrics.

The residual was defined as:

**Residual = Actual complaints − Predicted complaints**

Therefore:

- A positive residual indicates underprediction.
- A negative residual indicates overprediction.
- A residual close to zero indicates a relatively accurate forecast.

### 7.1 Overall Error Direction

Across the 24 validation observations, the models generally underestimated complaint volume.

| Model | Underpredictions | Overpredictions |
|---|---:|---:|
| Holt Damped | 16 | 8 |
| Holt Linear | 16 | 8 |
| Naive | 18 | 6 |
| Seasonal Naive | 21 | 3 |
| Holt-Winters Additive | 17 | 7 |

The tendency to underestimate complaint volume was particularly evident in Fold 1.

### 7.2 Differences Between Validation Folds

All five models underestimated every observation in Fold 1.

The March 2021 observation was particularly challenging.

Actual complaint volume was 1,098, while the forecasts ranged from 608 to 680 complaints.

The corresponding errors were:

| Model | Forecast | Underprediction |
|---|---:|---:|
| Naive | 664 | 434 |
| Seasonal Naive | 637 | 461 |
| Holt Linear | 675 | 423 |
| Holt Damped | 680 | 418 |
| Holt-Winters Additive | 608 | 490 |

Fold 2 produced substantially smaller errors and a more balanced pattern of underprediction and overprediction.

This demonstrates that model performance was dependent on the historical period being forecast.

### 7.3 High-Volume Month Analysis

The 75th percentile of the 24 validation monthly actual values was approximately 963.5 complaints.

This value was used as a descriptive threshold to separate high-volume observations from the remaining observations.

For Holt Damped Trend:

| Category | Observations | MAE | WAPE |
|---|---:|---:|---:|
| High-volume months | 6 | 169.526 | 16.133% |
| Other months | 18 | 138.956 | 15.496% |

The model produced larger errors during high-volume months.

This suggests that periods of elevated complaint activity were more difficult to forecast accurately.

The analysis was descriptive and did not establish the cause of the larger errors.

### 7.4 Validation Error Analysis Conclusion

The validation error analysis supported the selection of Holt Damped Trend while highlighting important limitations.

In particular:

- Forecasting performance differed substantially between validation folds.
- All models underestimated the observations in Fold 1.
- High-volume months generally produced larger errors.
- The models were not equally accurate across all historical periods.

The selected model was retained without additional tuning based on individual validation errors.

## 8. Final Model Evaluation

After selecting Holt Damped Trend using validation results, all five candidate models were evaluated on the untouched final test period.

The final training dataset covered June 2017 to July 2022, containing 62 observations.

The final test period covered August 2022 to July 2023, containing 12 observations.

Each model was fitted using the final training period and generated forecasts for the 12 test months.

### 8.1 Final Test Performance

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Holt Linear | 149.566 | 226.622 | 12.553% |
| Naive | 151.833 | 234.483 | 12.743% |
| Holt Damped | 154.691 | 232.763 | 12.983% |
| Holt-Winters Additive | 164.742 | 227.474 | 13.826% |
| Seasonal Naive | 233.167 | 291.972 | 19.569% |

Holt Linear achieved the lowest MAE and WAPE.

Holt-Winters Additive achieved the lowest RMSE.

Holt Damped Trend ranked third in MAE and WAPE and third in RMSE.

The final test results therefore did not reproduce the exact ranking observed during validation.

### 8.2 Interpretation of Final Test Results

The final test results indicate that the forecasting models achieved different levels of accuracy on the most recent 12-month period.

Holt Linear performed best according to MAE and WAPE, while Holt-Winters Additive achieved the lowest RMSE.

Holt Damped Trend did not achieve the lowest final test error.

However, the final test period was not used to select the preferred model.

Changing the selected model after observing final test results would introduce test-set selection bias.

Consequently, Holt Damped Trend remained the validation-selected model despite Holt Linear achieving better MAE and WAPE on the final test period.

This distinction preserves the methodological separation between model selection and final evaluation.

## 9. Final Test Error Analysis

The final test predictions were examined to identify the periods and conditions associated with larger forecasting errors.

### 9.1 Error Direction

The final test residual analysis showed that all five models generally underestimated complaint volume.

| Model | Underpredictions | Overpredictions |
|---|---:|---:|
| Holt Linear | 10 | 2 |
| Naive | 11 | 1 |
| Holt Damped | 11 | 1 |
| Holt-Winters Additive | 10 | 2 |
| Seasonal Naive | 11 | 1 |

The mean residuals were also positive for all models.

For Holt Damped Trend, the mean residual was approximately 147.43 complaints.

This indicates a tendency for the model to forecast below the actual complaint volume during the final test period.

### 9.2 Final Test High-Volume Analysis

The 75th percentile of the 12 final test actual observations was approximately 1,202.75 complaints.

This threshold identified three high-volume months.

The MAE comparison was:

| Model | High-volume MAE | Other-month MAE |
|---|---:|---:|
| Naive | 375.667 | 77.222 |
| Seasonal Naive | 392.333 | 180.111 |
| Holt Linear | 363.835 | 78.143 |
| Holt Damped | 373.727 | 81.678 |
| Holt-Winters Additive | 336.332 | 107.545 |

All five models performed considerably worse during high-volume months.

Holt-Winters Additive achieved the lowest MAE among the high-volume observations, although it did not achieve the best overall MAE or WAPE.

The threshold was calculated from the final test observations solely for descriptive error analysis. It was not used to fit, select, or tune the models.

### 9.3 July 2023 Forecasting Error

July 2023 was the largest forecasting error for every candidate model.

The actual complaint volume was 1,749.

| Model | Forecast | Underprediction |
|---|---:|---:|
| Naive | 1,044 | 705 |
| Seasonal Naive | 1,044 | 705 |
| Holt Linear | 1,082.34 | 666.66 |
| Holt Damped | 1,065.39 | 683.61 |
| Holt-Winters Additive | 1,097.07 | 651.93 |

Even the strongest-performing model on this observation underestimated the actual complaint volume by approximately 652 complaints.

This confirms that the unusual July 2023 increase was difficult to anticipate using the historical monthly series alone.

### 9.4 Final Error Analysis Conclusion

The final test error analysis revealed that:

- All candidate models tended to underestimate complaint volume.
- High-volume months produced substantially larger errors.
- July 2023 was the most challenging observation.
- The models were more accurate during months with relatively ordinary complaint volumes.
- The historical series did not provide sufficient information to anticipate the magnitude of the July 2023 increase.

These findings highlight the limitations of forecasting methods that rely exclusively on historical monthly complaint counts.

## 10. Model Selection and Final Decision

Holt Damped Trend was retained as the project's preferred forecasting model.

The selection was based on its combined validation performance, where it achieved the best MAE, RMSE, and WAPE.

Although Holt Linear performed better on the final test period according to MAE and WAPE, the final test results were not used to change the model selection.

This decision preserves the integrity of the evaluation process.

The final model should therefore be interpreted as the model selected through the predefined validation procedure, not necessarily the model that would have achieved the lowest error on this particular final test period.

## 11. Limitations

Several limitations were identified during model development and evaluation.

### 11.1 Limited Historical Observations

The final modelling dataset contained only 74 monthly observations.

This restricts the amount of historical information available for identifying long-term trends and stable seasonal patterns.

### 11.2 Unusual Complaint Volume Changes

The July 2023 increase demonstrated that complaint volume can change substantially over short periods.

The evaluated models struggled to anticipate this increase.

### 11.3 Limited Evidence of Seasonality

The exploratory analysis did not establish a strong, stable annual seasonal pattern.

Although Holt-Winters Additive was evaluated, its overall validation performance was weaker than that of Holt Damped Trend.

### 11.4 Univariate Forecasting

The evaluated forecasting models relied on historical monthly complaint counts.

They did not incorporate external explanatory variables such as:

- Changes in financial product conditions.
- Regulatory developments.
- Company-specific operational changes.
- Economic indicators.
- Changes in complaint submission behaviour.

Consequently, the models cannot explain why complaint volume increases or decreases.

### 11.5 Forecast Uncertainty

The forecasts represent estimates rather than guaranteed future complaint volumes.

Unusual events, structural changes, and changes in complaint submission patterns may result in actual volumes differing substantially from predicted values.

### 11.6 Limited Validation Folds

Only two 12-month validation folds were available.

Although these folds provided an expanding-window evaluation, additional historical observations would allow more extensive rolling-origin validation.

## 12. Recommendations

Based on the analysis and model evaluation, the following recommendations are proposed:

1. Continue monitoring monthly complaint volumes and compare actual observations against forecasts.
2. Investigate unusually high complaint volumes when they occur rather than automatically treating them as errors.
3. Reassess model performance periodically as additional monthly observations become available.
4. Consider additional forecasting methods when a longer historical series becomes available.
5. Investigate the potential value of external explanatory variables.
6. Evaluate prediction intervals in future model development to communicate forecast uncertainty.
7. Consider separate models for individual financial product categories if sufficiently detailed historical data becomes available.

## 13. Generated Model Evaluation Outputs

The following files contain the numerical results and visualisations generated during model evaluation.

### 13.1 Baseline Evaluation

Location:

`results/baseline_evaluation/`

Key output:

- `baseline_predictions.csv`

### 13.2 Exponential Smoothing

Location:

`results/exponential_smoothing/`

Key output:

- `exponential_smoothing_predictions.csv`

### 13.3 Validation Model Comparison

Location:

`results/model_comparison/`

Key outputs:

- `validation_fold_model_comparison.csv`
- `combined_validation_model_comparison.csv`
- `validation_model_predictions.csv`

### 13.4 Validation Error Analysis

Location:

`results/validation_error_analysis/`

Key outputs:

- `overall_error_summary.csv`
- `fold_error_summary.csv`
- `monthly_forecast_errors.csv`
- `largest_forecast_errors.csv`
- `error_direction_summary.csv`
- `high_volume_error_summary.csv`

Figures are stored in:

`results/validation_error_analysis/figures/`

### 13.5 Final Test Evaluation

Location:

`results/final_evaluation/`

Key outputs:

- `final_test_predictions.csv`
- `final_test_model_performance.csv`

### 13.6 Final Test Error Analysis

Location:

`results/final_error_analysis/`

Key outputs:

- `final_error_summary.csv`
- `monthly_forecast_errors.csv`
- `largest_forecast_errors.csv`
- `error_direction_summary.csv`
- `high_volume_error_summary.csv`

Figures are stored in:

`results/final_error_analysis/figures/`

## 14. Conclusion

Five forecasting approaches were evaluated using chronological validation and a separate final test period.

The models included two baseline methods and three exponential smoothing methods.

Holt Damped Trend achieved the strongest combined validation performance and was selected as the preferred model.

Final test evaluation showed that Holt Linear achieved the lowest MAE and WAPE, while Holt-Winters Additive achieved the lowest RMSE.

The selected Holt Damped Trend model was nevertheless retained because model selection was based on validation results rather than final test performance.

Error analysis revealed a general tendency toward underprediction, particularly during high-volume months.

The July 2023 complaint increase was the most challenging observation for all candidate models.

Overall, the results demonstrate that exponential smoothing methods can provide useful monthly complaint volume forecasts, but their accuracy is limited when complaint activity changes unusually or rapidly.

The selected Holt Damped Trend model was subsequently fitted using all 74 available monthly observations and serialized for standalone inference.