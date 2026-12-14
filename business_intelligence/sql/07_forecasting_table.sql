-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- FORECASTING TABLE
-- ============================================================

DROP TABLE IF EXISTS forecasting.complaint_forecasts;

CREATE TABLE forecasting.complaint_forecasts (

    month DATE PRIMARY KEY,

    predicted_complaints NUMERIC(15, 6),

    predicted_complaints_rounded INTEGER

);


-- Add table comment

COMMENT ON TABLE forecasting.complaint_forecasts IS
'Historical model-generated monthly complaint forecasts from the Holt Damped Trend model.';


-- ============================================================
-- END OF FORECASTING TABLE CREATION
-- ============================================================