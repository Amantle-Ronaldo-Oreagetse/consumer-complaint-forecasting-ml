-- ============================================================
-- ASSESSING COLUMN NAMES AND DATA TYPES
-- ============================================================

SELECT
    column_name,
    data_type,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'staging'
AND table_name = 'consumer_complaints_raw'
ORDER BY ordinal_position;

-- ============================================================
-- INVESTIGATE PRIMARY KEY 
-- ============================================================

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT complaint_id) AS unique_complaints,
    COUNT(*) - COUNT(DISTINCT complaint_id) AS duplicate_complaints
FROM staging.consumer_complaints_raw;

-- ============================================================
-- INVESTIGATE MISSING INFORMATION
-- ============================================================

SELECT

    COUNT(*) FILTER (
        WHERE submitted_via IS NULL
    ) AS missing_submission_channel,

    COUNT(*) FILTER (
        WHERE date_submitted IS NULL
    ) AS missing_submission_date,

    COUNT(*) FILTER (
        WHERE date_received IS NULL
    ) AS missing_receipt_date,

    COUNT(*) FILTER (
        WHERE state IS NULL
    ) AS missing_state,

    COUNT(*) FILTER (
        WHERE product IS NULL
    ) AS missing_product,

    COUNT(*) FILTER (
        WHERE sub_product IS NULL
    ) AS missing_sub_product,

    COUNT(*) FILTER (
        WHERE issue IS NULL
    ) AS missing_issue,

    COUNT(*) FILTER (
        WHERE sub_issue IS NULL
    ) AS missing_sub_issue,

    COUNT(*) FILTER (
        WHERE company_public_response IS NULL
    ) AS missing_public_response,

    COUNT(*) FILTER (
        WHERE company_response_to_consumer IS NULL
    ) AS missing_consumer_response,

    COUNT(*) FILTER (
        WHERE timely_response IS NULL
    ) AS missing_timely_response

FROM staging.consumer_complaints_raw;

-- ============================================================
-- INVESTIGATE FORWARDING INTERVALS
-- ============================================================

SELECT

    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE date_received < date_submitted
    ) AS negative_intervals,

    COUNT(*) FILTER (
        WHERE date_received = date_submitted
    ) AS same_day_intervals,

    COUNT(*) FILTER (
        WHERE date_received > date_submitted
    ) AS positive_intervals,

    MIN(date_submitted) AS earliest_submission,

    MAX(date_submitted) AS latest_submission

FROM staging.consumer_complaints_raw;

-- ============================================================
-- INVESTIGATE CATEGORICAL INFORMATION 
-- ============================================================

SELECT
    submitted_via,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY submitted_via
ORDER BY complaint_count DESC;



SELECT
    product,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY product
ORDER BY complaint_count DESC;



SELECT
    company_response_to_consumer,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY company_response_to_consumer
ORDER BY complaint_count DESC;



SELECT
    timely_response,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY timely_response
ORDER BY complaint_count DESC;