-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- HISTORICAL AND FORECAST COMPARISON
-- ============================================================

DROP VIEW IF EXISTS analytics.vw_historical_forecast_comparison;

CREATE VIEW analytics.vw_historical_forecast_comparison AS

SELECT
    COALESCE(h.complaint_month, f.month) AS month,

    h.complaint_count AS actual_complaints,

    f.predicted_complaints,

    f.predicted_complaints_rounded,

    CASE
        WHEN h.complaint_month IS NOT NULL
         AND f.month IS NOT NULL
            THEN 'Actual + Forecast'

        WHEN h.complaint_month IS NOT NULL
            THEN 'Actual'

        ELSE 'Forecast'
    END AS data_type

FROM analytics.vw_monthly_complaints h

FULL OUTER JOIN forecasting.complaint_forecasts f

    ON h.complaint_month = f.month;


-- ============================================================
-- END OF HISTORICAL AND FORECAST COMPARISON
-- ============================================================