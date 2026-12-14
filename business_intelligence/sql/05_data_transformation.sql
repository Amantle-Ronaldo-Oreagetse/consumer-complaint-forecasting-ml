-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- STAGE 09: DATA TRANSFORMATION
-- ============================================================

DROP TABLE IF EXISTS analytics.consumer_complaints_transformed;

CREATE TABLE analytics.consumer_complaints_transformed AS

SELECT
    complaint_id,
    submitted_via,
    date_submitted,
    date_received,
    state,
    product,
    sub_product,
    issue,
    sub_issue,
    company_public_response,
    company_response_to_consumer,
    timely_response,
    forwarding_days,

    -- Date dimensions
    EXTRACT(YEAR FROM date_submitted)::INTEGER
        AS submission_year,

    EXTRACT(MONTH FROM date_submitted)::INTEGER
        AS submission_month_number,

    TO_CHAR(date_submitted, 'Month')
        AS submission_month,

    'Q' || EXTRACT(QUARTER FROM date_submitted)::TEXT
        AS submission_quarter,

    TO_CHAR(date_submitted, 'Day')
        AS submission_day_of_week,

    -- Forwarding time classification
    CASE
        WHEN forwarding_days = 0
            THEN 'Same day'

        WHEN forwarding_days BETWEEN 1 AND 3
            THEN '1-3 days'

        WHEN forwarding_days BETWEEN 4 AND 7
            THEN '4-7 days'

        WHEN forwarding_days BETWEEN 8 AND 30
            THEN '8-30 days'

        WHEN forwarding_days > 30
            THEN 'More than 30 days'

        ELSE 'Unknown'
    END AS forwarding_time_category,

    -- Reporting-friendly timely response classification
    CASE
        WHEN timely_response = 'Yes'
            THEN 'Timely'

        WHEN timely_response = 'No'
            THEN 'Not timely'

        ELSE 'Pending / unavailable'
    END AS timely_response_category

FROM analytics.consumer_complaints_clean;


-- Add primary key
ALTER TABLE analytics.consumer_complaints_transformed
ADD PRIMARY KEY (complaint_id);


-- Add table comment
COMMENT ON TABLE analytics.consumer_complaints_transformed IS
'Transformed consumer complaints dataset containing additional date and reporting dimensions for Power BI analysis.';


-- ============================================================
-- END OF DATA TRANSFORMATION
-- ============================================================