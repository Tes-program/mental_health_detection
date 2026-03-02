-- ==========================================================================
-- Indexes & Performance Optimisation
-- ==========================================================================
-- Run after 001_init.sql to add composite indexes for common query patterns.
--
-- Usage:
--     mysql -u root -p mental_health_db < data/schema/002_indexes.sql
-- ==========================================================================

USE mental_health_db;

-- Composite index for trend queries: label + date range
CREATE INDEX IF NOT EXISTS idx_analysis_label_date
    ON analysis_results (predicted_label, analyzed_at);

-- Composite index for user-scoped queries
CREATE INDEX IF NOT EXISTS idx_analysis_user_date
    ON analysis_results (user_id, analyzed_at);

-- Full-text index on anonymised tweet text for search
ALTER TABLE tweets ADD FULLTEXT INDEX ft_tweets_text (text_anonymized);

-- Trends: unique constraint to prevent duplicate period rows
ALTER TABLE trends ADD UNIQUE INDEX uq_trends_period_type
    (period_start, period_end, period_type, region(50));
