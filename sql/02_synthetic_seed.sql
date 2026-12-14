-- Deterministic synthetic e-commerce catalog and behavioral history.
-- Base epoch: 2026-01-01 00:00:00 UTC = 1767225600.

WITH RECURSIVE seq_users(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM seq_users WHERE n < 450
)
INSERT OR IGNORE INTO users (user_id, account_created_ts, country_code, device_type, loyalty_tier)
SELECT
    n AS user_id,
    1767225600 + ((n * 37909) % 1209600) AS account_created_ts,
    CASE (n % 5)
        WHEN 0 THEN 'US'
        WHEN 1 THEN 'PK'
        WHEN 2 THEN 'GB'
        WHEN 3 THEN 'DE'
        ELSE 'AE'
    END AS country_code,
    CASE (n % 3)
        WHEN 0 THEN 'mobile_ios'
        WHEN 1 THEN 'mobile_android'
        ELSE 'desktop_web'
    END AS device_type,
    n % 4 AS loyalty_tier
FROM seq_users;

WITH RECURSIVE seq_items(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM seq_items WHERE n < 260
)
INSERT OR IGNORE INTO items (item_id, category_id, brand_id, price_cents, created_ts, popularity_prior)
SELECT
    n AS item_id,
    ((n * 7) % 18) + 1 AS category_id,
    ((n * 13) % 45) + 1 AS brand_id,
    800 + (((n * 2413) % 24000)) AS price_cents,
    1767225600 + ((n * 19871) % 900000) AS created_ts,
    ROUND(0.05 + (((n * 97) % 90) / 100.0), 4) AS popularity_prior
FROM seq_items;

WITH RECURSIVE seq_sessions(s) AS (
    SELECT 1
    UNION ALL
    SELECT s + 1 FROM seq_sessions WHERE s < 1400
)
INSERT OR IGNORE INTO user_sessions (session_id, user_id, session_start_ts, session_end_ts, entry_channel, device_type)
SELECT
    s AS session_id,
    ((s * 173) % 450) + 1 AS user_id,
    1768435200 + ((s * 2417) % 3456000) AS session_start_ts,
    1768435200 + ((s * 2417) % 3456000) + 120 + ((s * 67) % 1800) AS session_end_ts,
    CASE (s % 4)
        WHEN 0 THEN 'organic_search'
        WHEN 1 THEN 'paid_social'
        WHEN 2 THEN 'email_campaign'
        ELSE 'direct'
    END AS entry_channel,
    CASE (s % 3)
        WHEN 0 THEN 'mobile_ios'
        WHEN 1 THEN 'mobile_android'
        ELSE 'desktop_web'
    END AS device_type
FROM seq_sessions;

WITH RECURSIVE seq_slots(slot) AS (
    SELECT 0
    UNION ALL
    SELECT slot + 1 FROM seq_slots WHERE slot < 5
)
INSERT INTO interaction_events (user_id, item_id, session_id, event_type, event_ts, dwell_seconds, quantity)
SELECT
    us.user_id,
    (
        (
            ((us.user_id * 11) % 18) + 1
            + ((slot * 3 + (us.session_id % 5)) % 4) * 18
            + ((us.session_id * 19 + slot * 7) % 14)
        ) % 260
    ) + 1 AS item_id,
    us.session_id,
    CASE
        WHEN ((us.session_id + slot * 5) % 11) IN (0, 1) THEN 'purchase'
        WHEN ((us.session_id + slot * 5) % 11) IN (2, 3, 4, 5) THEN 'add_to_cart'
        ELSE 'view'
    END AS event_type,
    us.session_start_ts + (slot * 95) + ((us.session_id + slot * 13) % 45) AS event_ts,
    ROUND(8.0 + (((us.session_id * 29 + slot * 41) % 1400) / 10.0), 2) AS dwell_seconds,
    CASE
        WHEN ((us.session_id + slot * 5) % 11) IN (0, 1) THEN 1 + ((us.session_id + slot) % 3)
        ELSE 1
    END AS quantity
FROM user_sessions us
CROSS JOIN seq_slots
WHERE slot < (3 + ((us.session_id + us.user_id) % 3));