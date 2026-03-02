-- ==========================================================================
-- MySQL Schema — Mental Health Detection System
-- ==========================================================================
-- This script creates the database and all tables from scratch.
-- It mirrors the SQLAlchemy ORM models in api/db_models.py and can be
-- used to bootstrap a fresh MySQL instance independently of Python.
--
-- Usage:
--     mysql -u root -p < data/schema/001_init.sql
-- ==========================================================================

-- Create database (idempotent)
CREATE DATABASE IF NOT EXISTS mental_health_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE mental_health_db;

-- -------------------------------------------------------------------------
-- Users
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    username        VARCHAR(100)  NOT NULL,
    email           VARCHAR(255)  NOT NULL,
    hashed_password VARCHAR(255)  NOT NULL,
    is_admin        TINYINT(1)    NOT NULL DEFAULT 0,
    is_active       TINYINT(1)    NOT NULL DEFAULT 1,
    created_at      DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME      DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

    UNIQUE KEY uq_users_username (username),
    UNIQUE KEY uq_users_email    (email),
    INDEX      idx_users_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- -------------------------------------------------------------------------
-- Tweets (stored texts — PII already stripped)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tweets (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    tweet_hash       VARCHAR(64)   DEFAULT NULL,
    text_anonymized  TEXT          NOT NULL,
    source_language  VARCHAR(10)   DEFAULT 'en',
    original_source  VARCHAR(50)   DEFAULT NULL,
    created_at       DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_tweets_hash (tweet_hash),
    INDEX      idx_tweets_hash    (tweet_hash),
    INDEX      idx_tweets_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- -------------------------------------------------------------------------
-- Analysis Results
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS analysis_results (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    tweet_id        INT           NOT NULL,
    user_id         INT           DEFAULT NULL,

    predicted_label ENUM('neutral','depression','anxiety','stress') NOT NULL,
    label_id        INT           NOT NULL COMMENT '0=neutral, 1=depression, 2=anxiety, 3=stress',
    confidence      FLOAT         NOT NULL,
    probabilities   TEXT          DEFAULT NULL COMMENT 'JSON: per-class probabilities',

    model_used      VARCHAR(50)   DEFAULT 'bertweet',
    model_version   VARCHAR(50)   DEFAULT NULL,
    analyzed_at     DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_analysis_tweet FOREIGN KEY (tweet_id) REFERENCES tweets(id) ON DELETE CASCADE,
    CONSTRAINT fk_analysis_user  FOREIGN KEY (user_id)  REFERENCES users(id)  ON DELETE SET NULL,

    INDEX idx_analysis_tweet  (tweet_id),
    INDEX idx_analysis_user   (user_id),
    INDEX idx_analysis_label  (predicted_label),
    INDEX idx_analysis_date   (analyzed_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- -------------------------------------------------------------------------
-- Trends (pre-aggregated periodic snapshots)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS trends (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    period_start     DATETIME      NOT NULL,
    period_end       DATETIME      NOT NULL,
    period_type      VARCHAR(20)   DEFAULT 'daily' COMMENT 'daily | weekly | monthly',

    total_analyzed   INT           DEFAULT 0,
    neutral_count    INT           DEFAULT 0,
    depression_count INT           DEFAULT 0,
    anxiety_count    INT           DEFAULT 0,
    stress_count     INT           DEFAULT 0,

    neutral_pct      FLOAT         DEFAULT 0.0,
    depression_pct   FLOAT         DEFAULT 0.0,
    anxiety_pct      FLOAT         DEFAULT 0.0,
    stress_pct       FLOAT         DEFAULT 0.0,

    avg_confidence   FLOAT         DEFAULT 0.0,
    region           VARCHAR(100)  DEFAULT NULL,
    created_at       DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_trends_period (period_start, period_end),
    INDEX idx_trends_type   (period_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- -------------------------------------------------------------------------
-- Useful views
-- -------------------------------------------------------------------------

-- Daily summary view (virtual — no storage cost)
CREATE OR REPLACE VIEW v_daily_summary AS
SELECT
    DATE(ar.analyzed_at)                                   AS analysis_date,
    COUNT(*)                                               AS total_analyzed,
    SUM(ar.predicted_label = 'neutral')                    AS neutral_count,
    SUM(ar.predicted_label = 'depression')                 AS depression_count,
    SUM(ar.predicted_label = 'anxiety')                    AS anxiety_count,
    SUM(ar.predicted_label = 'stress')                     AS stress_count,
    ROUND(AVG(ar.confidence), 4)                           AS avg_confidence,
    ROUND(SUM(ar.predicted_label = 'neutral')    / COUNT(*) * 100, 2) AS neutral_pct,
    ROUND(SUM(ar.predicted_label = 'depression') / COUNT(*) * 100, 2) AS depression_pct,
    ROUND(SUM(ar.predicted_label = 'anxiety')    / COUNT(*) * 100, 2) AS anxiety_pct,
    ROUND(SUM(ar.predicted_label = 'stress')     / COUNT(*) * 100, 2) AS stress_pct
FROM analysis_results ar
GROUP BY DATE(ar.analyzed_at)
ORDER BY analysis_date DESC;

-- Per-user activity view
CREATE OR REPLACE VIEW v_user_activity AS
SELECT
    u.id                    AS user_id,
    u.username,
    COUNT(ar.id)            AS total_analyses,
    MAX(ar.analyzed_at)     AS last_analysis,
    ROUND(AVG(ar.confidence), 4) AS avg_confidence
FROM users u
LEFT JOIN analysis_results ar ON ar.user_id = u.id
GROUP BY u.id, u.username
ORDER BY total_analyses DESC;

-- Label distribution view (all time)
CREATE OR REPLACE VIEW v_label_distribution AS
SELECT
    predicted_label,
    COUNT(*)                                   AS count,
    ROUND(COUNT(*) / (SELECT COUNT(*) FROM analysis_results) * 100, 2) AS percentage,
    ROUND(AVG(confidence), 4)                  AS avg_confidence,
    MIN(analyzed_at)                           AS first_seen,
    MAX(analyzed_at)                           AS last_seen
FROM analysis_results
GROUP BY predicted_label
ORDER BY count DESC;
