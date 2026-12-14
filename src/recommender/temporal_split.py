from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class TemporalSplitResult:
    """Strict time-ordered train, validation, and test event splits."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_cutoff_ts: int
    val_cutoff_ts: int

    def verify_no_future_leakage(self) -> None:
        if not self.train_df.empty and not self.val_df.empty:
            max_train_ts = int(self.train_df["event_ts"].max())
            min_val_ts = int(self.val_df["event_ts"].min())
            if max_train_ts > min_val_ts:
                raise AssertionError(
                    f"Temporal leakage detected: max train ts ({max_train_ts}) > min val ts ({min_val_ts})."
                )
        if not self.val_df.empty and not self.test_df.empty:
            max_val_ts = int(self.val_df["event_ts"].max())
            min_test_ts = int(self.test_df["event_ts"].min())
            if max_val_ts > min_test_ts:
                raise AssertionError(
                    f"Temporal leakage detected: max val ts ({max_val_ts}) > min test ts ({min_test_ts})."
                )


class TemporalSplitter:
    """Splits interaction events strictly by timestamp without future leakage."""

    def __init__(
        self,
        train_ratio: float = 0.65,
        val_ratio: float = 0.15,
        test_ratio: float = 0.20,
        gap_seconds: int = 0,
        min_interactions_per_user: int = 2,
    ) -> None:
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
        if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
            raise ValueError("All split ratios must be strictly positive.")

        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.gap_seconds = int(gap_seconds)
        self.min_interactions_per_user = int(min_interactions_per_user)

    def split(self, events_df: pd.DataFrame) -> TemporalSplitResult:
        if events_df.empty:
            raise ValueError("Cannot split an empty events DataFrame.")

        df = events_df.sort_values(["event_ts", "event_id"]).reset_index(drop=True).copy()

        user_counts = df.groupby("user_id")["event_id"].count()
        eligible_users = user_counts[user_counts >= self.min_interactions_per_user].index
        df = df[df["user_id"].isin(eligible_users)].sort_values(["event_ts", "event_id"]).reset_index(drop=True)

        if len(df) < 10:
            raise ValueError("Insufficient events after filtering for minimum interactions per user.")

        timestamps = df["event_ts"].to_numpy(dtype=np.int64)
        n_rows = len(timestamps)

        train_end_idx = min(max(int(n_rows * self.train_ratio), 1), n_rows - 2)
        val_end_idx = min(max(int(n_rows * (self.train_ratio + self.val_ratio)), train_end_idx + 1), n_rows - 1)

        train_cutoff_ts = int(timestamps[train_end_idx - 1])
        val_cutoff_ts = int(timestamps[val_end_idx - 1])

        train_df = df[df["event_ts"] <= train_cutoff_ts].copy()
        val_df = df[
            (df["event_ts"] > train_cutoff_ts + self.gap_seconds)
            & (df["event_ts"] <= val_cutoff_ts)
        ].copy()
        test_df = df[df["event_ts"] > val_cutoff_ts + self.gap_seconds].copy()

        # Re-map item_idx and user_idx consistently across the full dataset's known vocabulary
        result = TemporalSplitResult(
            train_df=train_df.reset_index(drop=True),
            val_df=val_df.reset_index(drop=True),
            test_df=test_df.reset_index(drop=True),
            train_cutoff_ts=train_cutoff_ts,
            val_cutoff_ts=val_cutoff_ts,
        )
        result.verify_no_future_leakage()
        return result