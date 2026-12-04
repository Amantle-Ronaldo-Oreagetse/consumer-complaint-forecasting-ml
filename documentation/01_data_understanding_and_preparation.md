# Data Understanding and Preparation

## 1. Project Overview

This project develops a monthly consumer complaint volume forecasting system using consumer complaint records relating to Bank of America obtained from the Consumer Financial Protection Bureau (CFPB).

The objective is to analyse historical complaint patterns, investigate unusual changes in complaint volume, prepare a reliable monthly time series, and develop forecasting models capable of estimating future complaint volumes.

The original dataset covers the period from May 2017 to August 2023.

The primary forecasting variable is the monthly number of complaints submitted to the CFPB.

The project uses a time series forecasting approach rather than a conventional supervised classification or regression workflow. Consequently, the analysis focuses on temporal structure, historical trends, possible seasonality, chronological validation, and forecast accuracy.

## 2. Data Sources

Two files were supplied for the project:

| File | Description |
|---|---|
| `Consumer_Complaints.xlsx` | Contains individual consumer complaint records. |
| `ConsumerComplaints_DataDictionary.csv` | Provides descriptions of the dataset variables. |

The complaint dataset contains 62,516 records and 12 columns.

The data dictionary contains 12 variables and their corresponding descriptions.

The original dataset was retained in the raw data directory to preserve the source records.

## 3. Dataset Structure and Initial Inspection

Initial inspection identified the following variables:

| Variable | Description |
|---|---|
| Complaint ID | Unique complaint identifier. |
| Submitted via | Channel through which the complaint was submitted. |
| Date submitted | Date the CFPB received the complaint. |
| Date received | Date the CFPB sent the complaint to the company. |
| State | State associated with the complaint. |
| Product | Financial product associated with the complaint. |
| Sub-product | More specific product classification. |
| Issue | Main complaint category. |
| Sub-issue | More specific complaint classification. |
| Company public response | Company's public response information. |
| Company response to consumer | Status or outcome of the company's response to the consumer. |
| Timely response? | Indicates whether the company responded within the required timeframe. |

The dataset contained:

- 62,516 complaint records.
- 12 variables.
- Approximately 5.7 MB of data.
- 62,516 unique complaint identifiers.
- No duplicate complaint identifiers.
- No exact duplicate rows.

The complaint identifier was unique across all records, indicating that each record represented a distinct complaint.

### 3.1 Data Types

The dataset contained numerical, categorical, and datetime variables.

The `Complaint ID` variable was stored as an integer, while the date variables were stored as datetime values.

The remaining variables were categorical or text-based.

The two date variables were successfully interpreted as datetime values without missing or invalid dates.

### 3.2 Missing Values

The initial missing-value assessment produced the following results:

| Variable | Missing values | Missing percentage |
|---|---:|---:|
| Sub-issue | 10,858 | 17.37% |
| Company public response | 2,175 | 3.48% |
| Timely response? | 1,494 | 2.39% |
| Sub-product | 7 | 0.01% |
| All other variables | 0 | 0.00% |

The missing values were examined in relation to their respective variables.

The `Sub-issue` variable had the largest proportion of missing values. These missing values were retained because the project does not require detailed complaint classification for monthly volume forecasting.

The seven missing `Sub-product` values were also retained.

The 2,175 missing values in `Company public response` were not treated as failed company responses. This variable describes public response information and is not required for the forecasting target.

An important observation concerned the `Timely response?` variable.

All 1,494 records with missing timely response values corresponded to complaints whose `Company response to consumer` status was `In progress`.

These missing values were therefore not automatically interpreted as `No`. They were consistent with complaints for which a final response had not yet been recorded.

No missing values were identified in either date variable or in the complaint identifier.

### 3.3 Categorical Distributions

The dataset contained nine main product categories.

The most frequently represented categories were:

| Product | Number of complaints |
|---|---:|
| Checking or savings account | 24,814 |
| Credit card or prepaid card | 16,197 |
| Credit reporting | 7,710 |
| Mortgage | 6,601 |
| Money transfer | 3,453 |
| Debt collection | 2,736 |
| Vehicle loan | 633 |
| Payday, title, or personal loan | 333 |
| Student loan | 39 |

Checking and savings account complaints represented the largest product category.

The `Submitted via` variable was dominated by web submissions, with 45,423 records.

Other submission channels included referrals, telephone, postal mail, fax, and email.

These distributions provided an understanding of the dataset but were not used as direct predictors in the final monthly forecasting models.

## 4. Temporal Data Audit

Temporal integrity was particularly important because the project focuses on monthly forecasting.

The `Date submitted` variable was selected as the primary date field.

According to the data dictionary, this represents the date on which the CFPB received the complaint.

The `Date received` variable represents the date on which the CFPB sent the complaint to the company.

Therefore, `Date submitted` was used to determine when complaints entered the CFPB system.

### 4.1 Date Completeness

The temporal audit established that:

- There were no missing dates.
- There were no invalid dates.
- The earliest complaint submission date was 1 May 2017.
- The latest complaint submission date was 28 August 2023.
- The dataset covered 76 calendar months.
- All 76 months contained at least one complaint.

No missing calendar months were identified.

This established that the monthly complaint series could be constructed without filling missing monthly observations.

### 4.2 Date Forwarding Interval

The difference between `Date received` and `Date submitted` was also examined.

This measures the time between the CFPB receiving a complaint and forwarding it to the company.

The results were:

| Statistic | Result |
|---|---:|
| Mean | 1.22 days |
| Standard deviation | 5.65 days |
| Median | 0 days |
| 75th percentile | 0 days |
| 90th percentile | 2 days |
| 95th percentile | 5 days |
| 99th percentile | 25 days |
| Maximum | 275 days |
| Negative intervals | 0 |

Most complaints were forwarded to companies on the same day they were received.

This interval should not be interpreted as the company's complaint resolution time. It measures the CFPB's forwarding interval only.

The two date variables were therefore kept conceptually separate.

## 5. Monthly Complaint Volume Analysis

Individual complaint records were aggregated into monthly complaint counts using `Date submitted`.

The resulting time series contained 76 monthly observations.

### 5.1 Monthly Volume Summary

The initial monthly series had the following descriptive statistics:

| Statistic | Monthly complaints |
|---|---:|
| Number of months | 76 |
| Mean | 822.58 |
| Median | 749 |
| Standard deviation | 236.68 |
| Minimum | 356 |
| Maximum | 1,749 |

The monthly complaint volume varied considerably over the observation period.

The difference between the mean and median suggested that some months had relatively high complaint volumes.

The coefficient of variation was approximately 0.288, indicating meaningful variation relative to the average monthly complaint count.

### 5.2 Annual Complaint Volume

Annual aggregation showed an overall increase in complaint volume during the observation period.

| Year | Number of complaints |
|---|---:|
| 2017 | 5,394 |
| 2018 | 7,872 |
| 2019 | 7,075 |
| 2020 | 8,942 |
| 2021 | 11,149 |
| 2022 | 12,953 |
| 2023 | 9,131 |

The 2023 figure covers January through August only and is therefore not directly comparable with complete calendar years.

The annual figures indicate that complaint volume increased substantially between the earlier and later years of the dataset.

However, annual aggregation alone does not capture shorter-term fluctuations or unusual monthly movements.

### 5.3 Long-Term Trend

A 12-month rolling average was calculated to examine the underlying movement in complaint volume.

The rolling average increased over the observation period.

Examples include:

| Month | 12-month rolling average |
|---|---:|
| April 2018 | 696.08 |
| June 2022 | 953.92 |
| December 2022 | 1,079.42 |
| June 2023 | 1,132.75 |
| July 2023 | 1,191.50 |
| August 2023 | 1,144.50 |

The results suggest a general upward movement in monthly complaint volume.

This trend is relevant to model selection because forecasting methods that assume a constant historical level may struggle when the underlying series changes over time.

### 5.4 Monthly Seasonality

Complaint volumes were also grouped by calendar month to investigate possible seasonal patterns.

March and April generally exhibited relatively high complaint volumes, while February and November tended to have lower median values.

However, the number of observations for each calendar month was limited to approximately six or seven years.

The July 2023 spike also influenced the July distribution.

Consequently, the observed differences were not considered sufficient evidence of a strong or stable seasonal pattern.

This finding informed the later modelling stage, where both non-seasonal and seasonal forecasting approaches were evaluated rather than assuming seasonality existed.

## 6. Investigation of the July 2023 Complaint Spike

Exploratory analysis identified July 2023 as an unusually high-volume month.

The month recorded 1,749 complaints, compared with 1,018 complaints in June 2023.

This represented an increase of approximately 71.81%.

The following month, August 2023, recorded 717 complaints. However, August was incomplete because the dataset ended on 28 August.

The July increase was investigated at daily resolution to determine whether it resulted from a small number of isolated days or a more sustained increase.

### 6.1 Daily Complaint Volumes

The daily investigation covered June, July, and August 2023.

| Month | Number of days observed | Mean daily complaints | Median daily complaints | Total complaints |
|---|---:|---:|---:|---:|
| June 2023 | 30 | 33.93 | 38 | 1,018 |
| July 2023 | 31 | 56.42 | 53 | 1,749 |
| August 2023 | 28 | 25.61 | 21 | 717 |

July's average daily complaint volume was approximately 66.3% higher than June's.

The daily results confirmed that the increase was not simply caused by the difference in the number of calendar days.

### 6.2 Concentration of High-Volume Days

The investigation identified a particularly elevated period between 11 and 15 July 2023.

The five highest daily complaint counts occurred during this period.

Together, the five highest-volume days accounted for 618 complaints, representing approximately 35.33% of the month's total.

The highest daily count was recorded on 12 July, with 183 complaints.

However, elevated complaint volumes were also observed outside these five days.

This suggests that the July increase involved both a concentrated mid-month surge and higher daily volumes across the wider month.

### 6.3 Historical July Comparison

July 2023 was compared with July complaint counts from previous years.

| Year | July complaints |
|---|---:|
| 2017 | 701 |
| 2018 | 683 |
| 2019 | 678 |
| 2020 | 664 |
| 2021 | 955 |
| 2022 | 1,044 |
| 2023 | 1,749 |

The average July complaint volume between 2017 and 2022 was 787.50.

July 2023 was approximately 122.10% above this historical average.

This confirmed that the July 2023 observation was unusually high relative to the previous July observations.

### 6.4 Interpretation and Modelling Decision

The available records establish that July 2023 experienced an unusual increase in complaint submissions.

However, the dataset alone does not establish the underlying cause of the increase.

The analysis did not identify sufficient evidence to classify the observation as a data error.

Therefore, July 2023 was retained in the forecasting dataset.

Removing the observation would have eliminated a genuine recorded feature of the historical series and could have concealed an important forecasting challenge.

The spike was consequently documented as an unusual observation that could influence model estimation and forecast errors.

## 7. Forecasting Dataset Preparation

Following the exploratory analysis, the original complaint records were transformed into a monthly time series suitable for forecasting.

The aggregation process used the following steps:

1. Parse the complaint submission dates.
2. Extract the calendar month from each submission date.
3. Group complaint records by month.
4. Count the number of complaints in each month.
5. Sort the monthly observations chronologically.
6. Verify that the resulting series contains consecutive monthly observations.

The resulting dataset contained one observation per calendar month.

The monthly complaint count was the target variable.

### 7.1 Treatment of Incomplete Endpoint Months

The original dataset began in May 2017 and ended on 28 August 2023.

The assignment identified the first and last reporting months as partial months and required them to be excluded from the forecasting analysis.

An important detail was observed during the audit: the earliest recorded date was 1 May 2017, and the dataset contained 744 complaints for that month.

Although the available records begin on the first calendar day of May, the assignment identifies the first reporting month as partial.

To remain consistent with the assignment's stated treatment, May 2017 was excluded.

August 2023 was also excluded because the dataset ended on 28 August rather than containing a complete calendar month.

The final modelling dataset therefore covers:

**June 2017 to July 2023.**

This produced 74 complete monthly observations.

### 7.2 Final Modelling Dataset

The original monthly dataset and the modelling dataset were saved separately.

| Dataset | Number of observations | Period |
|---|---:|---|
| Original monthly dataset | 76 | May 2017 – August 2023 |
| Final modelling dataset | 74 | June 2017 – July 2023 |

The final modelling dataset had the following descriptive statistics:

| Statistic | Monthly complaints |
|---|---:|
| Observations | 74 |
| Mean | 825.07 |
| Median | 755.50 |
| Standard deviation | 239.40 |
| Minimum | 356 |
| Maximum | 1,749 |

The maximum value remained 1,749, confirming that the July 2023 observation was retained.

### 7.3 Time-Based Variables

Additional calendar variables were constructed during dataset preparation:

- `year`: Calendar year of the observation.
- `month_number`: Calendar month number.
- `quarter`: Calendar quarter.
- `days_in_month`: Number of calendar days in the month.

These variables provide temporal context and can support exploratory analysis and future extensions of the forecasting workflow.

The final forecasting models primarily used the monthly complaint count series and its historical structure.

The calendar variables were not automatically treated as independent predictors in the selected exponential smoothing models.

### 7.4 Prepared Dataset Files

The following files were generated:

| File | Description |
|---|---|
| `data/processed/monthly_complaints_all.csv` | Complete monthly complaint series containing all 76 observations. |
| `data/processed/monthly_complaints_modeling.csv` | Final modelling series containing 74 complete monthly observations. |

The original raw complaint records were not overwritten.

## 8. Data Quality and Preparation Decisions

The following table summarises the principal preparation decisions.

| Issue | Decision | Reason |
|---|---|---|
| Duplicate complaint IDs | Retained no duplicates | All complaint identifiers were unique. |
| Exact duplicate rows | No removal required | No exact duplicate records were identified. |
| Missing sub-issues | Retained | Not required for monthly volume forecasting. |
| Missing company response fields | Retained | Response information was not required for the forecasting target. |
| Missing timely response values | Not converted to No | Missing values corresponded to complaints still in progress. |
| Date fields | Parsed as datetime | Required for temporal aggregation and auditing. |
| Primary date variable | Used `Date submitted` | Represents the date the CFPB received the complaint. |
| Missing calendar months | No imputation required | All 76 months contained observations. |
| May 2017 | Excluded | Assignment identifies the first reporting month as partial. |
| August 2023 | Excluded | The dataset ends before the month is complete. |
| July 2023 spike | Retained | No evidence established that the observation was erroneous. |
| Monthly aggregation | Complaint count per month | Matches the forecasting objective. |

## 9. Generated Analysis Outputs

The analysis scripts generated supporting tables and visualisations.

### 9.1 Temporal Audit

Location:

`results/temporal_audit/`

Key outputs:

- `monthly_complaint_counts_audit.csv`
- `annual_complaint_counts.csv`

### 9.2 Trend and Seasonality Analysis

Location:

`results/`

Key outputs:

- `monthly_trend_analysis.csv`
- `monthly_seasonality_summary.csv`

Figures:

- `results/figures/monthly_complaint_trend.png`
- `results/figures/monthly_seasonality_boxplot.png`
- `results/figures/annual_complaint_volume.png`

### 9.3 July 2023 Investigation

Location:

`results/july_2023_investigation/`

Key outputs:

- `daily_complaint_counts.csv`
- `monthly_daily_summary.csv`
- `top_complaint_days.csv`
- `weekday_complaint_summary.csv`

Figures:

- `daily_complaint_volume.png`
- `july_2023_daily_distribution.png`

### 9.4 Forecasting Dataset

Location:

`data/processed/`

Key outputs:

- `monthly_complaints_all.csv`
- `monthly_complaints_modeling.csv`

## 10. Conclusion

The initial data understanding and preparation stage established that the complaint dataset was suitable for monthly time series forecasting.

The dataset contained 62,516 unique complaint records covering 76 consecutive calendar months. The temporal audit identified no missing dates or missing calendar months.

Exploratory analysis revealed an overall increase in complaint volume, meaningful monthly variation, and an unusually high complaint count in July 2023.

The July 2023 increase was investigated at daily resolution. Although the increase was concentrated around the middle of the month, the analysis did not establish a definitive underlying cause. The observation was therefore retained.

Following the assignment's treatment of incomplete endpoint months, May 2017 and August 2023 were excluded from modelling.

The final forecasting dataset contains 74 consecutive monthly observations covering June 2017 to July 2023.

This prepared dataset provides the foundation for chronological validation, baseline forecasting, exponential smoothing model development, and subsequent forecast evaluation.