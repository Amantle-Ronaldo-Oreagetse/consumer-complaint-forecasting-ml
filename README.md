# Consumer Complaint Volume Forecasting

## Project Overview

This project develops a time-series forecasting solution to estimate monthly consumer complaint volumes using historical complaint records from the Consumer Financial Protection Bureau (CFPB).

The project was completed as part of the AnalystLab Africa Machine Learning Track.

The objective is to analyse historical complaint patterns, develop and evaluate forecasting models, select an appropriate model using chronological validation, and produce a reusable forecasting model with a standalone inference process.

The analysis focuses on monthly complaint volumes submitted to the CFPB concerning Bank of America.

## Business Problem

Financial institutions receive consumer complaints through regulatory channels. Monitoring complaint volumes can help organisations identify changes in customer concerns, allocate resources, and plan complaint-handling capacity.

However, complaint volumes may change over time, making it difficult to anticipate future demand using historical averages alone.

This project investigates whether historical monthly complaint counts can be used to generate useful forecasts of future complaint volumes.

### Project Objectives

- Inspect and assess the quality of the complaint dataset.
- Analyse historical complaint volume trends and possible seasonal patterns.
- Investigate unusual changes in monthly complaint volumes.
- Prepare a consistent monthly time series for forecasting.
- Establish baseline forecasting performance.
- Develop and compare multiple time-series forecasting methods.
- Evaluate models using chronological validation and an untouched final test period.
- Analyse forecast errors and model limitations.
- Select, serialize, and reload a forecasting model.
- Implement a standalone inference script.
- Validate the inference workflow through automated tests.

## Dataset

The project uses consumer complaint records obtained from the Consumer Financial Protection Bureau (CFPB).

The original dataset contains:

- **62,516 complaint records**
- **12 columns**
- Complaint submission and forwarding dates
- Product and sub-product categories
- Complaint issues and sub-issues
- Company response information
- Consumer submission channels
- State information

The original observation period runs from **1 May 2017 to 28 August 2023**.

### Forecasting Dataset

The target variable is the number of complaints submitted during each calendar month.

The original dataset produces 76 monthly observations. The first and last reporting months were excluded from model development in accordance with the assignment's instructions concerning incomplete reporting periods.

The final modelling dataset contains:

| Property | Value |
|---|---:|
| Monthly observations | 74 |
| Start month | June 2017 |
| End month | July 2023 |
| Target variable | Monthly complaint count |
| Forecast frequency | Monthly |

May 2017 begins on the first calendar day, but it was excluded because the assignment identifies the first reporting month as partial. August 2023 was excluded because the dataset ends on 28 August.

### Data Preparation

The preparation process included:

- Checking missing values and duplicate records.
- Validating date fields.
- Auditing the monthly reporting sequence.
- Aggregating complaint records into monthly counts.
- Investigating unusual monthly changes.
- Excluding the designated endpoint months.
- Confirming that the final modelling series contains consecutive monthly observations.

The July 2023 increase was investigated separately. It was retained in the modelling dataset because the investigation did not establish that the observations were erroneous.

## Project Workflow

The project follows a structured time-series forecasting workflow.

### 1. Dataset Inspection and Temporal Auditing

The initial analysis examined dataset structure, data types, missing values, duplicate records, date ranges, and categorical distributions.

A temporal audit was also performed to confirm that the monthly complaint series contained the expected reporting periods.

### 2. Exploratory Time-Series Analysis

The exploratory analysis examined:

- Long-term complaint volume trends.
- Annual complaint totals.
- Monthly distributions.
- Potential calendar-month patterns.
- Changes in monthly complaint volumes.
- Unusually high or low complaint periods.

The July 2023 increase received additional investigation using daily complaint counts.

### 3. Forecasting Dataset Preparation

The complaint records were aggregated into monthly observations.

The first and last reporting months were excluded, leaving 74 consecutive observations for modelling.

### 4. Chronological Model Evaluation

The dataset was divided chronologically to preserve the time order of observations.

Two validation folds were used for model comparison:

| Evaluation period | Training observations | Validation period |
|---|---:|---|
| Fold 1 | 38 months | August 2020 – July 2021 |
| Fold 2 | 50 months | August 2021 – July 2022 |

The final test period was kept separate from model selection.

| Dataset | Training period | Evaluation period |
|---|---|---|
| Final test | June 2017 – July 2022 | August 2022 – July 2023 |

This approach ensures that forecasts are evaluated against observations occurring after the corresponding training periods.

### 5. Forecasting Models

Five forecasting approaches were evaluated.

**Baseline models**
- Naive Forecast
- Seasonal Naive Forecast

**Exponential Smoothing models**
- Holt Linear Trend
- Holt Damped Trend
- Holt-Winters Additive

The baseline models provide reference performance against which the more advanced forecasting approaches can be compared.

### 6. Model Evaluation Metrics

The following metrics were used:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted complaint counts.
- **Root Mean Squared Error (RMSE):** Penalises larger forecasting errors more heavily.
- **Weighted Absolute Percentage Error (WAPE):** Measures total absolute forecasting error relative to total actual complaint volume.

Lower values indicate better forecasting performance.

### 7. Error Analysis

Forecast errors were examined to understand:

- Whether models systematically overpredicted or underpredicted.
- Which months produced the largest errors.
- How errors changed over time.
- Whether high-volume months were more difficult to forecast.
- How model performance differed between validation folds and the final test period.

The residual was calculated as:

`Residual = Actual Complaints - Predicted Complaints`

A positive residual indicates underprediction, while a negative residual indicates overprediction.

## Model Selection and Results

### Validation Results

Holt Damped Trend achieved the best combined validation performance across the two validation folds.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Holt Damped Trend | 146.598 | 182.242 | 15.675% |
| Holt Linear Trend | 148.876 | 184.769 | 15.918% |
| Naive Forecast | 155.000 | 193.640 | 16.573% |
| Seasonal Naive | 155.500 | 200.218 | 16.627% |
| Holt-Winters Additive | 177.570 | 229.911 | 18.986% |

Holt Damped Trend was selected as the preferred model based on its combined validation performance.

Its improvement over the naive baseline was modest, so the results do not suggest that the more complex model provides a drastic forecasting advantage.

### Final Test Results

The selected model and the other candidate models were evaluated on the untouched final test period.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Holt Linear Trend | 149.566 | 226.622 | 12.553% |
| Naive Forecast | 151.833 | 234.483 | 12.743% |
| Holt Damped Trend | 154.691 | 232.763 | 12.983% |
| Holt-Winters Additive | 164.742 | 227.474 | 13.826% |
| Seasonal Naive | 233.167 | 291.972 | 19.569% |

Holt Linear Trend achieved the lowest MAE and WAPE on the final test period. Holt Damped Trend did not achieve the best final test metrics.

However, Holt Damped Trend was retained as the selected model because model selection was based on validation performance, not the final test results. This avoids using the test set to make model-selection decisions.

### Important Forecasting Finding

All five models underestimated the July 2023 complaint volume.

The actual monthly complaint count was 1,749, considerably higher than the forecasts produced by the evaluated models.

This highlights a limitation of forecasting from historical monthly patterns: unusual increases in complaint volume may be difficult to anticipate without additional explanatory information.

## Model Fitting and Serialization

After model selection and final evaluation, the Holt Damped Trend model was refitted using all 74 available monthly observations, covering June 2017 to July 2023.

The model configuration was:

- Trend: Additive
- Damped trend: Enabled
- Seasonal component: None
- Parameter optimization: Enabled

The fitted model was serialized using Joblib.

Saved model:

`models/holt_damped_forecasting/holt_damped_model.joblib`

Model metadata:

`models/holt_damped_forecasting/model_metadata.json`

The saved model was reloaded and its forecasts were compared with the original model's forecasts. The consistency check passed.

## Historical Deployment Forecast

The serialized model generated a 12-month forecast beginning in August 2023.

| Forecast month | Predicted complaints |
|---|---:|
| August 2023 | 1,418 |
| September 2023 | 1,425 |
| October 2023 | 1,432 |
| November 2023 | 1,440 |
| December 2023 | 1,447 |
| January 2024 | 1,454 |
| February 2024 | 1,461 |
| March 2024 | 1,468 |
| April 2024 | 1,475 |
| May 2024 | 1,482 |
| June 2024 | 1,489 |
| July 2024 | 1,496 |

These are historical deployment forecasts generated from a model trained through July 2023. They are not forecasts updated with complaint data after that date.

The forecast output is saved in:

`results/deployment_forecasts/holt_damped_future_forecast.csv`

## Standalone Inference

A standalone inference script was developed to demonstrate that the serialized model can be used without repeating the model-training process.

Script:

`src/13_model_inference.py`

The script:

1. Loads the saved forecasting model.
2. Reads the model metadata.
3. Verifies the model's training endpoint.
4. Accepts a configurable forecast horizon.
5. Generates forecasts using the loaded model.
6. Validates the forecast values.
7. Saves the predictions to a CSV file.
8. Checks consistency against the original deployment forecast.

The inference output is saved in:

`results/inference/holt_damped_inference_forecast.csv`

## Automated Testing

Automated tests were implemented using pytest to validate the saved model and standalone inference workflow.

Test file:

`tests/test_inference.py`

The tests cover:

- Saved model availability.
- Model loading.
- Metadata availability and validity.
- Forecast generation.
- Training-period consistency.
- Successful inference script execution.
- Output file creation.
- Output structure and forecast horizon.
- Consecutive forecast months.
- Finite and non-negative predictions.
- Correct rounding.
- Consistency with the original deployment forecast.

All 12 automated tests passed.

Run the tests using:

```bash
python -m pytest tests/test_inference.py -v -s
```

## Repository Structure

```text
consumer-complaint-forecasting-ml/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── documentation/
│   ├── 01_data_understanding_and_preparation.md
│   ├── 02_forecasting_and_model_evaluation.md
│   └── 03_inference_and_deployment.md
│
├── models/
│   └── holt_damped_forecasting/
│       ├── holt_damped_model.joblib
│       └── model_metadata.json
│
├── results/
│   ├── temporal_audit/
│   ├── figures/
│   ├── july_2023_investigation/
│   ├── baseline_evaluation/
│   ├── exponential_smoothing/
│   ├── model_comparison/
│   ├── validation_error_analysis/
│   ├── final_evaluation/
│   ├── final_error_analysis/
│   ├── deployment_forecasts/
│   └── inference/
│
├── src/
│   ├── 01_dataset_inspection.py
│   ├── 02_temporal_data_audit.py
│   ├── 03_monthly_trend_analysis.py
│   ├── 04_july_2023_spike_investigation.py
│   ├── 05_forecasting_dataset_preparation.py
│   ├── 06_chronological_split_and_baseline.py
│   ├── 07_exponential_smoothing_models.py
│   ├── 08_validation_model_comparison.py
│   ├── 09_validation_error_analysis.py
│   ├── 10_final_model_evaluation.py
│   ├── 11_final_test_error_analysis.py
│   ├── 12_final_model_fitting_and_serialization.py
│   └── 13_model_inference.py
│
├── tests/
│   └── test_inference.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### Requirements

The project uses Python and the following principal libraries:

- pandas
- NumPy
- Matplotlib
- statsmodels
- scikit-learn
- Joblib
- openpyxl
- pytest

The exact project dependencies and versions are specified in `requirements.txt`.

### 1. Clone the Repository

```bash
git clone <repository-url>
```

Navigate into the project directory:

```bash
cd consumer-complaint-forecasting-ml
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the Raw Dataset

Place the downloaded complaint dataset and data dictionary in:

```text
data/raw/
```

The expected files are:

- `Consumer_Complaints.xlsx`
- `ConsumerComplaints_DataDictionary.csv`

The raw data is required to rerun the complete analysis and model-development workflow.

### 5. Run the Scripts

Execute the scripts from the project root directory in numerical order:

```bash
python src/01_dataset_inspection.py
python src/02_temporal_data_audit.py
python src/03_monthly_trend_analysis.py
python src/04_july_2023_spike_investigation.py
python src/05_forecasting_dataset_preparation.py
python src/06_chronological_split_and_baseline.py
python src/07_exponential_smoothing_models.py
python src/08_validation_model_comparison.py
python src/09_validation_error_analysis.py
python src/10_final_model_evaluation.py
python src/11_final_test_error_analysis.py
python src/12_final_model_fitting_and_serialization.py
python src/13_model_inference.py
```

The scripts generate processed datasets, evaluation results, visualisations, model artifacts, and inference outputs in their respective directories.

### 6. Run Automated Tests

```bash
python -m pytest tests/test_inference.py -v -s
```

**Note:** The standalone inference workflow requires the serialized model and metadata files generated by Script 12. The complete workflow should therefore be executed in the appropriate order.

## Documentation

Additional project documentation is available in the `documentation/` directory:

| Document | Description |
|---|---|
| `01_data_understanding_and_preparation.md` | Dataset inspection, temporal analysis, exploratory analysis, and preparation |
| `02_forecasting_and_model_evaluation.md` | Forecasting methods, chronological evaluation, model comparison, and error analysis |
| `03_inference_and_deployment.md` | Final model fitting, serialization, deployment forecasts, inference, and testing |

## Business Intelligence Dashboard

### Overview

The project was extended beyond time-series forecasting to include a business intelligence solution built with PostgreSQL and Microsoft Power BI.

The dashboard transforms the consumer complaint dataset into an interactive reporting solution, allowing users to explore complaint volumes, product categories, submission channels, geographic distributions, company response performance, and historical forecasting results.

### Technologies Used

- PostgreSQL — Data storage, cleaning, transformation, aggregation, and analytical views.
- SQL — Data quality assessment, data preparation, analytical queries, and view creation.
- Microsoft Power BI — Interactive dashboard development, data modelling, DAX measures, and visual analytics.

### Dashboard Pages

**1. Executive Overview**

Provides a high-level summary of complaint activity, including total complaints, timely responses, response rates, average forwarding time, product distributions, geographic patterns, and monthly complaint trends.

![Executive Overview](business_intelligence/exports/screenshots/01_executive_overview.png)

**2. Complaint Analysis**

Explores complaint issues, financial product categories, sub-products, and consumer submission channels.

![Complaint Analysis](business_intelligence/exports/screenshots/02_complaint_analysis.png)

**3. Company Response Performance**

Examines company response outcomes, response timeliness, pending complaints, and complaint forwarding-time distributions.

![Response Performance](business_intelligence/exports/screenshots/03_response_performance.png)

**4. Forecasting and Future Complaint Trends**

Compares historical complaint volumes with forecasts generated by the selected Holt Damped Trend model. It also presents projected monthly complaint volumes and a historical-versus-forecast comparison.

![Forecast Analysis](business_intelligence/exports/screenshots/04_forecast_analysis.png)

### Database and Data Modelling

The business intelligence solution uses a PostgreSQL database organised into three schemas:

- `staging` — Stores the imported source data.
- `analytics` — Contains cleaned and transformed complaint data and analytical views.
- `forecasting` — Stores the model-generated complaint forecasts.

SQL views were created to provide structured datasets for Power BI, reducing the need to perform complex transformations inside the reporting layer.

Power BI uses a date dimension, relationships, and DAX measures to support interactive reporting.

### Forecasting Considerations

The dashboard includes the historical deployment forecasts generated by the Holt Damped Trend model.

The model was trained using observations from June 2017 to July 2023 and generated a 12-month forecast covering August 2023 to July 2024.

These forecasts represent the original model deployment output. They are not updated predictions based on more recent complaint data.

### Dashboard Files

The Power BI project file and PDF export are maintained in:

- `business_intelligence/powerbi/`
- `business_intelligence/exports/`

The screenshots displayed above provide a preview of the dashboard.

## Limitations

Several limitations should be considered when interpreting the results.

1. **Historical data:** The modelling dataset ends in July 2023. The forecasts produced by this project reflect that historical training period.
2. **Limited observations:** The modelling dataset contains 74 monthly observations, which restricts the amount of historical information available for learning long-term patterns.
3. **Unusual complaint surges:** The July 2023 increase was difficult for all evaluated models to anticipate.
4. **Limited explanatory variables:** The forecasting models rely on historical complaint volumes rather than external factors that could influence complaint activity.
5. **Seasonality:** The analysis did not establish sufficiently strong and consistent seasonal patterns to justify relying on a seasonal model.
6. **Point forecasts:** The deployment workflow generates point forecasts rather than prediction intervals.
7. **Model maintenance:** The serialized model does not automatically update when new complaint records become available.

Consequently, the forecasts should be treated as estimates rather than guaranteed future complaint volumes.

## Conclusion

This project demonstrates an end-to-end time-series forecasting workflow, from raw complaint data inspection through exploratory analysis, chronological model evaluation, error analysis, model selection, serialization, and standalone inference.

Holt Damped Trend was selected using combined validation performance and subsequently evaluated on an untouched final test period. Although its performance was competitive, the final test results demonstrate that simpler forecasting methods can perform similarly.

The project also highlights the difficulty of forecasting unusual complaint surges using historical monthly counts alone.

Overall, the work provides a reproducible forecasting pipeline and a foundation for future improvements, including the incorporation of additional explanatory variables, forecast uncertainty estimation, and periodic model retraining.