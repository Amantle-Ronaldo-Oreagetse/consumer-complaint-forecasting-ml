CREATE OR REPLACE VIEW analytics.vw_forwarding_time_analysis AS

SELECT
    forwarding_time_category,
    COUNT(*) AS complaint_count,
    ROUND(
        COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage_of_total

FROM analytics.consumer_complaints_transformed

GROUP BY forwarding_time_category

ORDER BY
    CASE forwarding_time_category
        WHEN 'Same day' THEN 1
        WHEN '1–3 days' THEN 2
        WHEN '4–7 days' THEN 3
        WHEN '8–30 days' THEN 4
        WHEN '>30 days' THEN 5
        ELSE 6
    END;