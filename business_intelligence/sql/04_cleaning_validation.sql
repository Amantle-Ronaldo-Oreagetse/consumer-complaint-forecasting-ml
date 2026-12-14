-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- STAGE 08: CLEANING VALIDATION
-- ============================================================

-- 1. Check missing values after cleaning

SELECT
    COUNT(*) FILTER (WHERE submitted_via IS NULL)
        AS missing_submission_channel,

    COUNT(*) FILTER (WHERE product IS NULL)
        AS missing_product,

    COUNT(*) FILTER (WHERE sub_product IS NULL)
        AS missing_sub_product,

    COUNT(*) FILTER (WHERE issue IS NULL)
        AS missing_issue,

    COUNT(*) FILTER (WHERE sub_issue IS NULL)
        AS missing_sub_issue,

    COUNT(*) FILTER (WHERE company_public_response IS NULL)
        AS missing_public_response,

    COUNT(*) FILTER (WHERE company_response_to_consumer IS NULL)
        AS missing_consumer_response,

    COUNT(*) FILTER (WHERE timely_response IS NULL)
        AS missing_timely_response

FROM analytics.consumer_complaints_clean;


-- 2. Check company response categories

SELECT
    company_response_to_consumer,
    timely_response,
    COUNT(*) AS complaint_count
FROM analytics.consumer_complaints_clean
GROUP BY
    company_response_to_consumer,
    timely_response
ORDER BY complaint_count DESC;


-- 3. Check product categories

SELECT
    product,
    COUNT(*) AS complaint_count
FROM analytics.consumer_complaints_clean
GROUP BY product
ORDER BY complaint_count DESC;


-- 4. Check submission channels

SELECT
    submitted_via,
    COUNT(*) AS complaint_count
FROM analytics.consumer_complaints_clean
GROUP BY submitted_via
ORDER BY complaint_count DESC;


-- 5. Check forwarding interval distribution

SELECT
    COUNT(*) AS total_complaints,

    ROUND(AVG(forwarding_days)::NUMERIC, 2)
        AS average_forwarding_days,

    PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY forwarding_days)
        AS median_forwarding_days,

    MAX(forwarding_days)
        AS maximum_forwarding_days

FROM analytics.consumer_complaints_clean;


-- ============================================================
-- END OF CLEANING VALIDATION
-- ============================================================