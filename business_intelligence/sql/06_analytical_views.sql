-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- ANALYTICAL SQL VIEWS
-- ============================================================


-- 1. EXECUTIVE OVERVIEW

CREATE OR REPLACE VIEW analytics.vw_complaint_overview AS
SELECT
    COUNT(*) AS total_complaints,

    COUNT(DISTINCT complaint_id) AS unique_complaints,

    COUNT(*) FILTER (
        WHERE timely_response = 'Yes'
    ) AS timely_complaints,

    COUNT(*) FILTER (
        WHERE timely_response = 'No'
    ) AS untimely_complaints,

    COUNT(*) FILTER (
        WHERE timely_response IS NULL
    ) AS pending_complaints,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE timely_response = 'Yes'
        )
        /
        NULLIF(
            COUNT(*) FILTER (
                WHERE timely_response IN ('Yes', 'No')
            ), 0
        ),
        2
    ) AS timely_response_rate,

    ROUND(AVG(forwarding_days)::NUMERIC, 2)
        AS average_forwarding_days

FROM analytics.consumer_complaints_transformed;


-- 2. MONTHLY COMPLAINT TRENDS

CREATE OR REPLACE VIEW analytics.vw_monthly_complaints AS
SELECT
    DATE_TRUNC('month', date_submitted)::DATE
        AS complaint_month,

    submission_year,

    submission_month_number,

    TRIM(submission_month) AS submission_month,

    submission_quarter,

    COUNT(*) AS complaint_count

FROM analytics.consumer_complaints_transformed

GROUP BY
    DATE_TRUNC('month', date_submitted),
    submission_year,
    submission_month_number,
    TRIM(submission_month),
    submission_quarter;


-- 3. PRODUCT ANALYSIS

CREATE OR REPLACE VIEW analytics.vw_product_analysis AS
SELECT
    product,

    COUNT(*) AS complaint_count,

    ROUND(
        100.0 * COUNT(*) /
        NULLIF(SUM(COUNT(*)) OVER (), 0),
        2
    ) AS percentage_of_complaints

FROM analytics.consumer_complaints_transformed

GROUP BY product;


-- 4. RESPONSE PERFORMANCE

CREATE OR REPLACE VIEW analytics.vw_response_performance AS
SELECT
    company_response_to_consumer,

    timely_response_category,

    COUNT(*) AS complaint_count

FROM analytics.consumer_complaints_transformed

GROUP BY
    company_response_to_consumer,
    timely_response_category;


-- 5. GEOGRAPHIC ANALYSIS

CREATE OR REPLACE VIEW analytics.vw_geographic_analysis AS
SELECT
    state,

    COUNT(*) AS complaint_count,

    ROUND(
        100.0 * COUNT(*) /
        NULLIF(SUM(COUNT(*)) OVER (), 0),
        2
    ) AS percentage_of_complaints

FROM analytics.consumer_complaints_transformed
GROUP BY state;


-- ============================================================
-- END OF ANALYTICAL VIEWS
-- ============================================================