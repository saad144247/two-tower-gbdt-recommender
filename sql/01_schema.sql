CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    account_created_ts INTEGER NOT NULL,
    country_code TEXT NOT NULL,
    device_type TEXT NOT NULL,
    loyalty_tier INTEGER NOT NULL CHECK (loyalty_tier BETWEEN 0 AND 3)
);

CREATE TABLE IF NOT EXISTS items (
    item_id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL,
    brand_id INTEGER NOT NULL,
    price_cents INTEGER NOT NULL CHECK (price_cents > 0),
    created_ts INTEGER NOT NULL,
    popularity_prior REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS user_sessions (
    session_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(user_id),
    session_start_ts INTEGER NOT NULL,
    session_end_ts INTEGER NOT NULL,
    entry_channel TEXT NOT NULL,
    device_type TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interaction_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(user_id),
    item_id INTEGER NOT NULL REFERENCES items(item_id),
    session_id INTEGER NOT NULL REFERENCES user_sessions(session_id),
    event_type TEXT NOT NULL CHECK (event_type IN ('view', 'add_to_cart', 'purchase')),
    event_ts INTEGER NOT NULL,
    dwell_seconds REAL NOT NULL DEFAULT 0.0,
    quantity INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_events_user_ts
    ON interaction_events (user_id, event_ts);

CREATE INDEX IF NOT EXISTS idx_events_item_ts
    ON interaction_events (item_id, event_ts);

CREATE INDEX IF NOT EXISTS idx_events_session_ts
    ON interaction_events (session_id, event_ts);