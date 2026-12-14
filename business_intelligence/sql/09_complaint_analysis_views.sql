-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
-- COMPLAINT ANALYSIS VIEWS
-- ============================================================


-- 1. COMPLAINT ANALYSIS BY ISSUE

CREATE OR REPLACE VIEW analytics.vw_issue_analysis AS

SELECT
    COALESCE(issue, 'Not specified') AS issue,
    COUNT(*) AS complaint_count,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (),
        2
    ) AS percentage_of_total

FROM analytics.consumer_complaints_transformed

GROUP BY issue;


-- 2. COMPLAINT ANALYSIS BY SUB-PRODUCT

CREATE OR REPLACE VIEW analytics.vw_sub_product_analysis AS

SELECT
    product,
    COALESCE(sub_product, 'Not specified') AS sub_product,
    COUNT(*) AS complaint_count,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (),
        2
    ) AS percentage_of_total

FROM analytics.consumer_complaints_transformed

GROUP BY
    product,
    sub_product;


-- 3. COMPLAINT ANALYSIS BY SUBMISSION CHANNEL

CREATE OR REPLACE VIEW analytics.vw_submission_channel_analysis AS

SELECT
    submitted_via,
    COUNT(*) AS complaint_count,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (),
        2
    ) AS percentage_of_total

FROM analytics.consumer_complaints_transformed

GROUP BY submitted_via;


-- 4. COMPLAINT ANALYSIS BY PRODUCT AND ISSUE

CREATE OR REPLACE VIEW analytics.vw_product_issue_analysis AS

SELECT
    product,
    COALESCE(issue, 'Not specified') AS issue,
    COUNT(*) AS complaint_count

FROM analytics.consumer_complaints_transformed

GROUP BY
    product,
    issue;


-- ============================================================
-- VALIDATION
-- ============================================================

SELECT
    'Issue analysis' AS view_name,
    COUNT(*) AS records
FROM analytics.vw_issue_analysis

UNION ALL

SELECT
    'Sub-product analysis',
    COUNT(*)
FROM analytics.vw_sub_product_analysis

UNION ALL

SELECT
    'Submission channel analysis',
    COUNT(*)
FROM analytics.vw_submission_channel_analysis

UNION ALL

SELECT
    'Product-issue analysis',
    COUNT(*)
FROM analytics.vw_product_issue_analysis;