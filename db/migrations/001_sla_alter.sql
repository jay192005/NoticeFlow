-- ============================================================================
-- Urgency-Aware SLA Auto-Publish — idempotent MySQL 8.0 migration
-- Safe to run on both existing databases and fresh init.sql databases.
-- (init.sql already includes these columns; ADD COLUMN IF NOT EXISTS is a no-op)
-- ============================================================================
USE whatsapp_notices;

ALTER TABLE notices
    ADD COLUMN IF NOT EXISTS is_urgent            BOOLEAN       NOT NULL DEFAULT FALSE           AFTER routing_reason,
    ADD COLUMN IF NOT EXISTS review_status        VARCHAR(20)   NOT NULL DEFAULT 'PENDING'       AFTER is_urgent,
    ADD COLUMN IF NOT EXISTS pending_verification BOOLEAN       NOT NULL DEFAULT FALSE           AFTER review_status,
    ADD COLUMN IF NOT EXISTS verification_reason  VARCHAR(500)  NULL                             AFTER pending_verification,
    ADD COLUMN IF NOT EXISTS queued_at            DATETIME      NULL                             AFTER verification_reason,
    ADD COLUMN IF NOT EXISTS auto_published_at    DATETIME      NULL                             AFTER queued_at;

-- Add index only if it does not already exist
SET @idx_exists = (
    SELECT COUNT(*) FROM information_schema.STATISTICS
    WHERE TABLE_SCHEMA = DATABASE()
      AND TABLE_NAME   = 'notices'
      AND INDEX_NAME   = 'idx_notices_sla'
);
SET @sql = IF(@idx_exists = 0,
    'ALTER TABLE notices ADD INDEX idx_notices_sla (review_status, queued_at)',
    'SELECT "idx_notices_sla already exists — skipping"'
);
PREPARE stmt FROM @sql;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- Backfill only rows that need it (safe on both fresh and existing data)
UPDATE notices SET queued_at       = received_at WHERE queued_at IS NULL;
UPDATE notices SET review_status   = 'PENDING'   WHERE status = 'PENDING_REVIEW'  AND review_status = 'PENDING';
UPDATE notices SET review_status   = 'VERIFIED',
                   pending_verification = FALSE
WHERE status IN ('PUBLISHED','REJECTED','ARCHIVED') AND review_status = 'PENDING';

UPDATE notices n
JOIN notice_categories nc ON nc.notice_id = n.id
JOIN categories c          ON c.id = nc.category_id AND c.name = 'URGENT_ACTION'
SET n.is_urgent = TRUE
WHERE n.is_urgent = FALSE;
