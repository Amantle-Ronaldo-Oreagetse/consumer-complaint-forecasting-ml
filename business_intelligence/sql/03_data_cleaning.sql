-- ============================================================
-- CONSUMER COMPLAINTS BI PROJECT
--  DATA CLEANING
-- ============================================================

-- Create a cleaned analytical table. 
-- The original staging table remains unchanged.

DROP TABLE IF EXISTS analytics.consumer_complaints_clean;

CREATE TABLE analytics.consumer_complaints_clean AS

SELECT
    complaint_id,

    NULLIF(TRIM(submitted_via), '') AS submitted_via,

    date_submitted,

    date_received,

    UPPER(NULLIF(TRIM(state), '')) AS state,

    NULLIF(TRIM(product), '') AS product,

    NULLIF(TRIM(sub_product), '') AS sub_product,

    NULLIF(TRIM(issue), '') AS issue,

    NULLIF(TRIM(sub_issue), '') AS sub_issue,

    NULLIF(TRIM(company_public_response), '')
        AS company_public_response,

    NULLIF(TRIM(company_response_to_consumer), '')
        AS company_response_to_consumer,

    NULLIF(TRIM(timely_response), '')
        AS timely_response,

    date_received - date_submitted
        AS forwarding_days

FROM staging.consumer_complaints_raw;


-- ============================================================
-- ADD PRIMARY KEY
-- ============================================================

ALTER TABLE analytics.consumer_complaints_clean
ADD PRIMARY KEY (complaint_id);


-- ============================================================
-- ADD TABLE COMMENT
-- ============================================================

COMMENT ON TABLE analytics.consumer_complaints_clean IS
'Cleaned consumer complaints dataset prepared for SQL analysis and Power BI reporting.';


-- ============================================================
-- END OF DATA CLEANING
-- ============================================================