SELECT
    ie.event_id,
    ie.user_id,
    ie.item_id,
    ie.session_id,
    ie.event_type,
    ie.event_ts,
    ie.dwell_seconds,
    ie.quantity,
    us.session_start_ts,
    us.session_end_ts,
    us.entry_channel,
    us.device_type AS session_device_type,
    u.account_created_ts,
    u.country_code,
    u.device_type AS user_device_type,
    u.loyalty_tier,
    i.category_id,
    i.brand_id,
    i.price_cents,
    i.created_ts AS item_created_ts,
    i.popularity_prior
FROM interaction_events ie
INNER JOIN user_sessions us
    ON ie.session_id = us.session_id
INNER JOIN users u
    ON ie.user_id = u.user_id
INNER JOIN items i
    ON ie.item_id = i.item_id
ORDER BY ie.event_ts ASC, ie.event_id ASC;