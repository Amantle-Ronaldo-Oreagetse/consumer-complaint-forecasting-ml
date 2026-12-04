# Inference and Deployment

## 1. Introduction

Following model development, validation, and final testing, the selected forecasting model was prepared for standalone inference.

The preferred model was Holt Damped Trend, selected based on its combined performance across the two chronological validation folds.

The deployment preparation process involved:

1. Fitting the selected model using the complete modelling dataset.
2. Serializing the fitted model.
3. Saving model metadata.
4. Generating future monthly forecasts.
5. Verifying forecast reproducibility.
6. Implementing a standalone inference script.
7. Developing automated tests to validate the inference pipeline.

The objective was to ensure that the selected model could be loaded and used independently without repeating the model development process.

## 2. Final Model Selection

Holt Damped Trend was selected as the preferred model based on its combined validation performance.

Its validation results were:

| Metric | Validation performance |
|---|---:|
| MAE | 146.598 |
| RMSE | 182.242 |
| WAPE | 15.675% |

The model achieved the best combined validation performance among the five evaluated forecasting methods.

Although Holt Linear achieved better MAE and WAPE on the final test period, Holt Damped Trend was retained because the selection decision had already been made using validation results.

This preserved the separation between model selection and final evaluation.

## 3. Final Model Fitting

After model selection, the Holt Damped Trend model was refitted using all 74 available monthly observations.

The complete training period was:

**June 2017 – July 2023.**

This allowed the final model to incorporate all available historical complaint volume observations.

The model was configured as follows:

```python
ExponentialSmoothing(
    series,
    trend="add",
    damped_trend=True,
    seasonal=None,
    initialization_method="estimated"
).fit(optimized=True)
```

The configuration included:

- Additive trend.
- Damped trend.
- No explicit seasonal component.
- Estimated initial model values.
- Optimized smoothing parameters.

The fitted model contained the following estimated parameters:

| Parameter | Estimated value |
|---|---:|
| Smoothing level | 0.498226 |
| Smoothing trend | 0.000000 |
| Damping trend | 0.995000 |
| Initial level | 669.984328 |
| Initial trend | 10.593105 |

The smoothing trend estimate of zero was retained as produced by the optimization procedure. No manual adjustment was applied.

## 4. Model Serialization

The fitted model was serialized using Joblib.

Serialization allows the fitted model object to be saved to disk and reloaded later without retraining.

The following file was created:

`models/holt_damped_forecasting/holt_damped_model.joblib`

The serialized model was approximately 16.47 KB.

After saving, the model was reloaded and its forecasts were compared with those generated before serialization.

The comparison used numerical tolerance to verify that the predictions remained consistent.

The verification passed.

This established that the saved model could be reloaded without changing its forecast results.

## 5. Model Metadata

A separate metadata file was created to document the saved model.

File:

`models/holt_damped_forecasting/model_metadata.json`

The metadata records important information about the fitted model, including:

- Model name.
- Model type.
- Model configuration.
- Training period.
- Number of training observations.
- Validation performance.
- Final test performance.
- Forecast period.
- Estimated model parameters.
- Relevant library versions.
- Serialized model filename.

The metadata provides information about the model independently of the serialized Joblib object.

It also supports verification of the model's training period during standalone inference.

## 6. Initial Deployment Forecast

Following serialization, the fitted model generated a 12-month forecast.

The forecast period was:

**August 2023 – July 2024.**

The forecasts were:

| Forecast month | Predicted complaints | Rounded prediction |
|---|---:|---:|
| August 2023 | 1,417.95 | 1,418 |
| September 2023 | 1,425.19 | 1,425 |
| October 2023 | 1,432.39 | 1,432 |
| November 2023 | 1,439.55 | 1,440 |
| December 2023 | 1,446.68 | 1,447 |
| January 2024 | 1,453.78 | 1,454 |
| February 2024 | 1,460.83 | 1,461 |
| March 2024 | 1,467.86 | 1,468 |
| April 2024 | 1,474.84 | 1,475 |
| May 2024 | 1,481.80 | 1,482 |
| June 2024 | 1,488.71 | 1,489 |
| July 2024 | 1,495.60 | 1,496 |

The forecasted monthly complaint volume increased gradually throughout the forecast horizon.

This behaviour reflects the fitted model's estimated level and damped trend.

The forecasts were generated using observations available through July 2023.

They should therefore be interpreted as forecasts originating from the historical dataset endpoint, rather than current forecasts.

The deployment forecast was saved to:

`results/deployment_forecasts/holt_damped_future_forecast.csv`

## 7. Standalone Inference Pipeline

A standalone inference script was developed to demonstrate that the serialized model could be used independently.

Script:

`src/13_model_inference.py`

The script performs the following operations:

1. Loads the saved model metadata.
2. Loads the serialized Holt Damped model.
3. Verifies that the model's training endpoint agrees with its metadata.
4. Accepts a configured forecast horizon.
5. Generates future monthly predictions.
6. Validates the forecast values.
7. Compares the predictions with the original deployment forecast when generating the same 12-month horizon.
8. Saves the inference results.
9. Displays the forecast results and summary statistics.

### 7.1 Forecast Horizon

The inference script uses a configurable forecast horizon.

The default configuration is:

```python
FORECAST_HORIZON = 12
```

The horizon can be changed to generate a different number of future monthly predictions.

For example:

- 6 months.
- 12 months.
- 24 months.

The model is not refitted when the forecast horizon is changed.

The existing fitted model is loaded and used to generate the requested number of predictions.

### 7.2 Forecast Validation

The inference script checks that:

- The forecast horizon is a positive integer.
- The model file exists.
- The metadata file exists.
- The model can be loaded.
- The model training endpoint matches the metadata.
- The generated forecast has the requested number of observations.
- Forecast values are finite.
- Forecast values are non-negative.

These checks help prevent invalid outputs from being saved.

### 7.3 Forecast Reproducibility

When the inference script generates a 12-month forecast, it compares the results with the original deployment forecast.

The comparison uses numerical tolerance through NumPy's `allclose` function.

The comparison passed successfully.

The inference predictions matched the original deployment predictions.

This demonstrated that the model could be reloaded and used independently while preserving the original forecast results.

### 7.4 Inference Output

The standalone inference script generated the following output:

`results/inference/holt_damped_inference_forecast.csv`

The file contains three columns:

| Column | Description |
|---|---|
| Forecast_Month | Forecast month in YYYY-MM format. |
| Predicted_Complaints | Unrounded predicted complaint volume. |
| Rounded_Predicted_Complaints | Predicted complaint volume rounded to the nearest whole number. |

The generated output contained 12 monthly forecasts covering August 2023 to July 2024.

The inference process completed successfully.

## 8. Automated Testing

An automated test suite was implemented using Pytest.

Test file:

`tests/test_inference.py`

The purpose of the test suite was to verify the reliability of the saved model and standalone inference workflow.

The tests were executed using:

```powershell
python -m pytest tests/test_inference.py -v -s
```

### 8.1 Test Coverage

The test suite contains 12 tests.

| Test | Purpose |
|---|---|
| `test_saved_model_exists` | Verifies that the serialized model exists. |
| `test_model_can_be_loaded` | Verifies that the model can be loaded using Joblib. |
| `test_metadata_exists` | Verifies that the metadata file exists. |
| `test_metadata_is_valid` | Checks required metadata fields. |
| `test_model_generates_valid_forecasts` | Verifies forecast length and numerical validity. |
| `test_model_training_endpoint_matches_metadata` | Checks agreement between model and metadata dates. |
| `test_inference_script_executes_successfully` | Verifies successful execution of the inference script. |
| `test_inference_output_exists` | Checks that the inference CSV is generated. |
| `test_inference_output_structure` | Checks output columns and record count. |
| `test_forecast_months_are_consecutive` | Verifies consecutive monthly forecast dates. |
| `test_inference_predictions_are_valid` | Checks finite, non-negative predictions and rounding. |
| `test_inference_matches_deployment_forecast` | Verifies reproducibility against the original deployment forecast. |

### 8.2 Test Results

All 12 automated tests passed.

Final test output:

```text
=========================================
12 passed in 13.22s
=========================================
```

The successful tests established that:

- The serialized model exists and loads correctly.
- The model metadata is valid.
- The fitted model generates valid forecasts.
- The training endpoint is consistent.
- The standalone inference script executes successfully.
- The output file has the expected structure.
- The forecast dates are consecutive.
- The predictions are numerically valid.
- The inference forecasts reproduce the original deployment forecasts.

No test failures were recorded.

## 9. Deployment Files and Directory Structure

The final model and inference-related files are organized as follows:

```text
consumer-complaint-forecasting-ml/
│
├── models/
│   └── holt_damped_forecasting/
│       ├── holt_damped_model.joblib
│       └── model_metadata.json
│
├── src/
│   ├── 12_final_model_fitting_and_serialization.py
│   └── 13_model_inference.py
│
├── results/
│   ├── deployment_forecasts/
│   │   └── holt_damped_future_forecast.csv
│   │
│   └── inference/
│       └── holt_damped_inference_forecast.csv
│
└── tests/
    └── test_inference.py
```

The serialized model, metadata, deployment forecast, inference output, and test suite are maintained separately to support reproducibility and project organization.

## 10. Limitations and Deployment Considerations

Although the inference pipeline passed all automated tests, several considerations remain important.

### 10.1 Historical Forecast Origin

The model was trained using data ending in July 2023.

The generated August 2023 to July 2024 forecasts are therefore historical forecasts based on that training endpoint.

They should not be presented as current forecasts.

### 10.2 Model Updating

The model does not automatically incorporate new complaint records.

If additional observations become available, the dataset must be updated, the model refitted, and its performance reassessed.

### 10.3 Forecast Uncertainty

The generated values are point forecasts.

They do not provide prediction intervals or explicit uncertainty ranges.

Future development could incorporate prediction intervals to communicate the uncertainty associated with projected complaint volumes.

### 10.4 Model Monitoring

A practical forecasting system should compare actual monthly complaint counts against predictions as new data becomes available.

Large deviations should trigger further investigation.

The July 2023 investigation demonstrates why monitoring is important: unusually high complaint volumes may not be anticipated by models relying only on historical monthly patterns.

### 10.5 Reproducibility and Environment

The model was serialized using Joblib and depends on the Python scientific computing environment used during development.

The project requirements should therefore preserve the relevant package versions.

For long-term deployment, the Python and library environment should be recreated and tested before loading the saved model.

## 11. Conclusion

The selected Holt Damped Trend model was successfully fitted using all 74 available monthly observations and serialized for standalone use.

Model metadata was saved separately, and a 12-month deployment forecast was generated.

A standalone inference script was developed to load the saved model, verify its training period, generate predictions, and save the resulting forecast.

The inference forecasts matched the original deployment forecasts.

An automated Pytest suite containing 12 tests was also implemented, and all tests passed.

These results demonstrate that the final forecasting model can be saved, reloaded, and used through a reproducible inference workflow.

The project therefore provides not only model evaluation results but also a tested model artifact and a working standalone forecasting pipeline.