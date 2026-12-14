from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class InteractionDataset:
    """Container holding raw interaction events and vocabulary mappings."""

    events: pd.DataFrame
    user_to_idx: dict[int, int]
    idx_to_user: dict[int, int]
    item_to_idx: dict[int, int]
    idx_to_item: dict[int, int]
    item_features: pd.DataFrame
    user_features: pd.DataFrame

    @property
    def num_users(self) -> int:
        return len(self.user_to_idx)

    @property
    def num_items(self) -> int:
        return len(self.item_to_idx)


class SQLiteInteractionLoader:
    """Loads e-commerce interaction data from SQLite using SQL scripts."""

    def __init__(
        self,
        sqlite_path: str | Path,
        schema_sql_path: str | Path,
        seed_sql_path: str | Path,
        extract_sql_path: str | Path,
        use_synthetic_if_empty: bool = True,
        event_weights: dict[str, float] | None = None,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.schema_sql_path = Path(schema_sql_path)
        self.seed_sql_path = Path(seed_sql_path)
        self.extract_sql_path = Path(extract_sql_path)
        self.use_synthetic_if_empty = use_synthetic_if_empty
        self.event_weights = event_weights or {
            "view": 1.0,
            "add_to_cart": 3.0,
            "purchase": 5.0,
        }

    def _connect(self) -> sqlite3.Connection:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_and_seed(self) -> None:
        schema_sql = self.schema_sql_path.read_text(encoding="utf-8")
        seed_sql = self.seed_sql_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)
            cur = conn.execute("SELECT COUNT(*) AS cnt FROM interaction_events")
            count = int(cur.fetchone()["cnt"])
            if count == 0 and self.use_synthetic_if_empty:
                conn.executescript(seed_sql)
            conn.commit()

    def load_events(self) -> pd.DataFrame:
        self.initialize_and_seed()
        extract_sql = self.extract_sql_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            df = pd.read_sql_query(extract_sql, conn)

        if df.empty:
            raise RuntimeError("No interaction events found in SQLite database.")

        df["event_ts"] = df["event_ts"].astype(np.int64)
        df["user_id"] = df["user_id"].astype(np.int64)
        df["item_id"] = df["item_id"].astype(np.int64)
        df["session_id"] = df["session_id"].astype(np.int64)
        df["weight"] = df["event_type"].map(self.event_weights).fillna(1.0).astype(np.float32)
        df["is_positive"] = df["event_type"].isin(["add_to_cart", "purchase"]).astype(np.int32)
        df = df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)
        return df

    def build_dataset(self, events_df: pd.DataFrame | None = None) -> InteractionDataset:
        df = self.load_events() if events_df is None else events_df.copy()
        df = df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)

        unique_users = sorted(df["user_id"].unique().tolist())
        unique_items = sorted(df["item_id"].unique().tolist())

        user_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
        idx_to_user = {idx: int(uid) for uid, idx in user_to_idx.items()}
        item_to_idx = {int(iid): idx for idx, iid in enumerate(unique_items)}
        idx_to_item = {idx: int(iid) for iid, idx in item_to_idx.items()}

        df["user_idx"] = df["user_id"].map(user_to_idx).astype(np.int64)
        df["item_idx"] = df["item_id"].map(item_to_idx).astype(np.int64)

        item_cols = [
            "item_id",
            "item_idx",
            "category_id",
            "brand_id",
            "price_cents",
            "item_created_ts",
            "popularity_prior",
        ]
        item_features = (
            df[item_cols]
            .drop_duplicates(subset=["item_id"])
            .sort_values("item_idx")
            .reset_index(drop=True)
        )

        user_cols = [
            "user_id",
            "user_idx",
            "account_created_ts",
            "country_code",
            "user_device_type",
            "loyalty_tier",
        ]
        user_features = (
            df[user_cols]
            .drop_duplicates(subset=["user_id"])
            .sort_values("user_idx")
            .reset_index(drop=True)
        )

        return InteractionDataset(
            events=df,
            user_to_idx=user_to_idx,
            idx_to_user=idx_to_user,
            item_to_idx=item_to_idx,
            idx_to_item=idx_to_item,
            item_features=item_features,
            user_features=user_features,
        )


def generate_programmatic_fallback_dataframe(
    num_users: int = 450,
    num_items: int = 260,
    num_sessions: int = 1400,
    seed: int = 42,
    event_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Generates a deterministic event DataFrame if external SQL seeding is bypassed."""
    rng = np.random.default_rng(seed)
    weights = event_weights or {"view": 1.0, "add_to_cart": 3.0, "purchase": 5.0}
    base_ts = 1_768_435_200
    rows: list[dict[str, Any]] = []
    event_id = 1

    user_prefs = rng.integers(0, 18, size=num_users)
    item_cats = (np.arange(num_items) % 18)
    item_brands = (np.arange(num_items) % 45) + 1
    item_prices = rng.integers(800, 25000, size=num_items)
    item_priors = np.round(rng.uniform(0.05, 0.95, size=num_items), 4)

    for session_id in range(1, num_sessions + 1):
        user_id = int(rng.integers(1, num_users + 1))
        pref_cat = int(user_prefs[user_id - 1])
        s_start = base_ts + int(session_id * 2400 + rng.integers(0, 1200))
        n_events = int(rng.integers(3, 8))
        for step in range(n_events):
            if rng.random() < 0.65:
                cat_candidates = np.where(item_cats == pref_cat)[0]
                item_idx = int(rng.choice(cat_candidates)) if len(cat_candidates) > 0 else int(rng.integers(0, num_items))
            else:
                item_idx = int(rng.integers(0, num_items))
            item_id = item_idx + 1
            r = rng.random()
            if r < 0.18:
                etype = "purchase"
            elif r < 0.52:
                etype = "add_to_cart"
            else:
                etype = "view"
            rows.append(
                {
                    "event_id": event_id,
                    "user_id": user_id,
                    "item_id": item_id,
                    "session_id": session_id,
                    "event_type": etype,
                    "event_ts": s_start + step * 90,
                    "dwell_seconds": float(np.round(rng.uniform(5.0, 150.0), 2)),
                    "quantity": int(rng.integers(1, 4)) if etype == "purchase" else 1,
                    "session_start_ts": s_start,
                    "session_end_ts": s_start + n_events * 90 + 60,
                    "entry_channel": "organic_search",
                    "session_device_type": "mobile_ios",
                    "account_created_ts": base_ts - 86400 * 14,
                    "country_code": "US",
                    "user_device_type": "mobile_ios",
                    "loyalty_tier": int(user_id % 4),
                    "category_id": int(item_cats[item_idx]) + 1,
                    "brand_id": int(item_brands[item_idx]),
                    "price_cents": int(item_prices[item_idx]),
                    "item_created_ts": base_ts - 86400 * 10,
                    "popularity_prior": float(item_priors[item_idx]),
                }
            )
            event_id += 1

    df = pd.DataFrame(rows)
    df["weight"] = df["event_type"].map(weights).fillna(1.0).astype(np.float32)
    df["is_positive"] = df["event_type"].isin(["add_to_cart", "purchase"]).astype(np.int32)
    return df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)