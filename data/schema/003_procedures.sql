-- ==========================================================================
-- Stored Procedures for Trend Aggregation
-- ==========================================================================
-- Pre-compute daily / weekly / monthly trend snapshots from analysis_results
-- and INSERT … ON DUPLICATE KEY UPDATE into the trends table.
--
-- Usage:
--     mysql -u root -p mental_health_db < data/schema/003_procedures.sql
--     -- Then call:
--     CALL sp_aggregate_daily_trends();
--     CALL sp_aggregate_weekly_trends();
--     CALL sp_aggregate_monthly_trends();
-- ==========================================================================

USE mental_health_db;

DELIMITER $$

-- -------------------------------------------------------------------------
-- Daily trend aggregation
-- -------------------------------------------------------------------------
DROP PROCEDURE IF EXISTS sp_aggregate_daily_trends$$
CREATE PROCEDURE sp_aggregate_daily_trends()
BEGIN
    INSERT INTO trends (
        period_start, period_end, period_type,
        total_analyzed,
        neutral_count, depression_count, anxiety_count, stress_count,
        neutral_pct, depression_pct, anxiety_pct, stress_pct,
        avg_confidence
    )
    SELECT
        DATE(analyzed_at)                                      AS period_start,
        DATE(analyzed_at) + INTERVAL 1 DAY                     AS period_end,
        'daily'                                                AS period_type,
        COUNT(*)                                               AS total_analyzed,
        SUM(predicted_label = 'neutral'),
        SUM(predicted_label = 'depression'),
        SUM(predicted_label = 'anxiety'),
        SUM(predicted_label = 'stress'),
        ROUND(SUM(predicted_label = 'neutral')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'depression') / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'anxiety')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'stress')     / COUNT(*) * 100, 2),
        ROUND(AVG(confidence), 4)
    FROM analysis_results
    GROUP BY DATE(analyzed_at)
    ON DUPLICATE KEY UPDATE
        total_analyzed   = VALUES(total_analyzed),
        neutral_count    = VALUES(neutral_count),
        depression_count = VALUES(depression_count),
        anxiety_count    = VALUES(anxiety_count),
        stress_count     = VALUES(stress_count),
        neutral_pct      = VALUES(neutral_pct),
        depression_pct   = VALUES(depression_pct),
        anxiety_pct      = VALUES(anxiety_pct),
        stress_pct       = VALUES(stress_pct),
        avg_confidence   = VALUES(avg_confidence);
END$$

-- -------------------------------------------------------------------------
-- Weekly trend aggregation (ISO weeks, Monday start)
-- -------------------------------------------------------------------------
DROP PROCEDURE IF EXISTS sp_aggregate_weekly_trends$$
CREATE PROCEDURE sp_aggregate_weekly_trends()
BEGIN
    INSERT INTO trends (
        period_start, period_end, period_type,
        total_analyzed,
        neutral_count, depression_count, anxiety_count, stress_count,
        neutral_pct, depression_pct, anxiety_pct, stress_pct,
        avg_confidence
    )
    SELECT
        DATE(analyzed_at) - INTERVAL (WEEKDAY(analyzed_at)) DAY   AS period_start,
        DATE(analyzed_at) - INTERVAL (WEEKDAY(analyzed_at)) DAY
                          + INTERVAL 7 DAY                         AS period_end,
        'weekly'                                                   AS period_type,
        COUNT(*),
        SUM(predicted_label = 'neutral'),
        SUM(predicted_label = 'depression'),
        SUM(predicted_label = 'anxiety'),
        SUM(predicted_label = 'stress'),
        ROUND(SUM(predicted_label = 'neutral')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'depression') / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'anxiety')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'stress')     / COUNT(*) * 100, 2),
        ROUND(AVG(confidence), 4)
    FROM analysis_results
    GROUP BY period_start
    ON DUPLICATE KEY UPDATE
        total_analyzed   = VALUES(total_analyzed),
        neutral_count    = VALUES(neutral_count),
        depression_count = VALUES(depression_count),
        anxiety_count    = VALUES(anxiety_count),
        stress_count     = VALUES(stress_count),
        neutral_pct      = VALUES(neutral_pct),
        depression_pct   = VALUES(depression_pct),
        anxiety_pct      = VALUES(anxiety_pct),
        stress_pct       = VALUES(stress_pct),
        avg_confidence   = VALUES(avg_confidence);
END$$

-- -------------------------------------------------------------------------
-- Monthly trend aggregation
-- -------------------------------------------------------------------------
DROP PROCEDURE IF EXISTS sp_aggregate_monthly_trends$$
CREATE PROCEDURE sp_aggregate_monthly_trends()
BEGIN
    INSERT INTO trends (
        period_start, period_end, period_type,
        total_analyzed,
        neutral_count, depression_count, anxiety_count, stress_count,
        neutral_pct, depression_pct, anxiety_pct, stress_pct,
        avg_confidence
    )
    SELECT
        DATE_FORMAT(analyzed_at, '%Y-%m-01')                         AS period_start,
        DATE_FORMAT(analyzed_at, '%Y-%m-01') + INTERVAL 1 MONTH      AS period_end,
        'monthly'                                                    AS period_type,
        COUNT(*),
        SUM(predicted_label = 'neutral'),
        SUM(predicted_label = 'depression'),
        SUM(predicted_label = 'anxiety'),
        SUM(predicted_label = 'stress'),
        ROUND(SUM(predicted_label = 'neutral')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'depression') / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'anxiety')    / COUNT(*) * 100, 2),
        ROUND(SUM(predicted_label = 'stress')     / COUNT(*) * 100, 2),
        ROUND(AVG(confidence), 4)
    FROM analysis_results
    GROUP BY period_start
    ON DUPLICATE KEY UPDATE
        total_analyzed   = VALUES(total_analyzed),
        neutral_count    = VALUES(neutral_count),
        depression_count = VALUES(depression_count),
        anxiety_count    = VALUES(anxiety_count),
        stress_count     = VALUES(stress_count),
        neutral_pct      = VALUES(neutral_pct),
        depression_pct   = VALUES(depression_pct),
        anxiety_pct      = VALUES(anxiety_pct),
        stress_pct       = VALUES(stress_pct),
        avg_confidence   = VALUES(avg_confidence);
END$$

DELIMITER ;
