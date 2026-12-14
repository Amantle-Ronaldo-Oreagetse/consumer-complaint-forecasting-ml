-- ============================================================
-- INVESTIGATE MISSING TIMELY RESPONSES
-- ============================================================

SELECT
    company_response_to_consumer,
    timely_response,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY
    company_response_to_consumer,
    timely_response
ORDER BY complaint_count DESC;

-- ============================================================
-- VALIDATE TIMELY RESPONSE CATEGORIES
-- ============================================================

SELECT
    timely_response,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY timely_response
ORDER BY timely_response;

-- ============================================================
-- INVESTIGATE SUBMISSION CHANNELS
-- ============================================================

SELECT
    submitted_via,
    LENGTH(submitted_via) AS character_length,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY submitted_via
ORDER BY submitted_via;

-- ============================================================
-- INVESTIGATE STATE VALUES
-- ============================================================

SELECT
    state,
    COUNT(*) AS complaint_count
FROM staging.consumer_complaints_raw
GROUP BY state
ORDER BY state;

-- ============================================================
-- INVESTIGATE FORWARDING INTERVALS
-- ============================================================

SELECT
    MIN(date_received - date_submitted)
        AS minimum_days,
    MAX(date_received - date_submitted)
        AS maximum_days,
    ROUND(
        AVG(date_received - date_submitted)::NUMERIC,
        2
    ) AS average_days,
    PERCENTILE_CONT(0.5)
        WITHIN GROUP (
            ORDER BY date_received - date_submitted
        ) AS median_days
FROM staging.consumer_complaints_raw;