from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catboost import CatBoostRanker, Pool
import lightgbm as lgb
import numpy as np
import pandas as pd

from recommender.sparse_mf import SparseMatrixFactorizationBaseline
from recommender.two_tower import TwoTowerRetriever

FEATURE_COLUMNS: list[str] = [
    "tt_sim_score",
    "mf_score",
    "user_hist_count",
    "user_hist_weight_sum",
    "user_avg_dwell",
    "user_category_affinity",
    "user_brand_affinity",
    "item_hist_count",
    "item_hist_weight_sum",
    "item_popularity_prior",
    "item_price_norm",
    "session_events_so_far",
    "session_mean_price_norm",
    "price_diff_from_session_mean",
    "time_since_last_user_event_hrs",
    "item_rank_in_retriever",
]


@dataclass
class GBDTRankerBundle:
    """Trained LightGBM and optional CatBoost ranking models with feature metadata."""

    primary_model_name: str
    lgb_ranker: lgb.LGBMRanker
    catboost_ranker: CatBoostRanker | None
    feature_columns: list[str]

    def predict_scores(self, features_df: pd.DataFrame, model_name: str | None = None) -> np.ndarray:
        target = (model_name or self.primary_model_name).lower()
        x = features_df[self.feature_columns].astype(np.float32)
        if target == "catboost" and self.catboost_ranker is not None:
            pool = Pool(data=x)
            return np.asarray(self.catboost_ranker.predict(pool), dtype=np.float32)
        return np.asarray(self.lgb_ranker.predict(x), dtype=np.float32)


class SessionFeatureBuilder:
    """Constructs leakage-free user-session and candidate interaction features from past events."""

    def __init__(
        self,
        history_df: pd.DataFrame,
        item_features_df: pd.DataFrame,
        retriever: TwoTowerRetriever,
        mf_baseline: SparseMatrixFactorizationBaseline,
        num_items: int,
    ) -> None:
        self.history_df = history_df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)
        self.item_features_df = item_features_df
        self.retriever = retriever
        self.mf_baseline = mf_baseline
        self.num_items = int(num_items)

        self.item_meta: dict[int, dict[str, float | int]] = {}
        max_price = max(float(item_features_df["price_cents"].max()), 1.0)
        for _, row in item_features_df.iterrows():
            i_idx = int(row["item_idx"])
            self.item_meta[i_idx] = {
                "category_id": int(row["category_id"]),
                "brand_id": int(row["brand_id"]),
                "price_norm": float(row["price_cents"]) / max_price,
                "popularity_prior": float(row.get("popularity_prior", 0.5)),
            }

        # Precompute item historical statistics from history_df only
        item_grp = self.history_df.groupby("item_idx").agg(
            item_hist_count=("event_id", "count"),
            item_hist_weight_sum=("weight", "sum"),
        )
        self.item_hist_stats: dict[int, tuple[float, float]] = {
            int(idx): (float(r["item_hist_count"]), float(r["item_hist_weight_sum"]))
            for idx, r in item_grp.iterrows()
        }

        # Precompute user historical statistics and category/brand affinities from history_df only
        self.user_events_map: dict[int, pd.DataFrame] = {
            int(uid): grp for uid, grp in self.history_df.groupby("user_idx")
        }

    def _user_profile_before_ts(self, user_idx: int, cutoff_ts: int) -> dict[str, Any]:
        u_df = self.user_events_map.get(user_idx)
        if u_df is None or u_df.empty:
            return {
                "hist_count": 0.0,
                "weight_sum": 0.0,
                "avg_dwell": 0.0,
                "last_ts": cutoff_ts,
                "cat_counts": {},
                "brand_counts": {},
            }
        past = u_df[u_df["event_ts"] <= cutoff_ts]
        if past.empty:
            return {
                "hist_count": 0.0,
                "weight_sum": 0.0,
                "avg_dwell": 0.0,
                "last_ts": cutoff_ts,
                "cat_counts": {},
                "brand_counts": {},
            }
        cnt = float(len(past))
        w_sum = float(past["weight"].sum())
        avg_dwell = float(past["dwell_seconds"].mean())
        last_ts = int(past["event_ts"].max())
        cat_counts = past.groupby("category_id")["weight"].sum().to_dict()
        brand_counts = past.groupby("brand_id")["weight"].sum().to_dict()
        return {
            "hist_count": cnt,
            "weight_sum": w_sum,
            "avg_dwell": avg_dwell,
            "last_ts": last_ts,
            "cat_counts": cat_counts,
            "brand_counts": brand_counts,
        }

    def build_candidate_feature_rows(
        self,
        query_id: str,
        user_idx: int,
        session_id: int,
        query_ts: int,
        session_events_df: pd.DataFrame,
        candidate_items_with_scores: list[tuple[int, float]],
        positive_items: set[int] | None = None,
        relevance_map: dict[int, float] | None = None,
    ) -> pd.DataFrame:
        if not candidate_items_with_scores:
            return pd.DataFrame(columns=FEATURE_COLUMNS + ["query_id", "user_idx", "session_id", "item_idx", "label", "relevance"])

        u_prof = self._user_profile_before_ts(user_idx, query_ts)
        cand_indices = np.array([c[0] for c in candidate_items_with_scores], dtype=np.int64)
        tt_scores = np.array([c[1] for c in candidate_items_with_scores], dtype=np.float32)
        mf_scores = self.mf_baseline.score_user_items(user_idx, cand_indices)

        sess_count = float(len(session_events_df))
        sess_prices = [
            float(self.item_meta.get(int(i), {}).get("price_norm", 0.5))
            for i in session_events_df["item_idx"].tolist()
        ]
        sess_mean_price = float(np.mean(sess_prices)) if sess_prices else 0.5
        hours_since_last = max((query_ts - int(u_prof["last_ts"])) / 3600.0, 0.0)

        rows: list[dict[str, Any]] = []
        pos_set = positive_items or set()
        rel_map = relevance_map or {}

        for rank_pos, (item_idx, tt_sim) in enumerate(candidate_items_with_scores):
            meta = self.item_meta.get(
                item_idx,
                {"category_id": 0, "brand_id": 0, "price_norm": 0.5, "popularity_prior": 0.1},
            )
            cat_id = int(meta["category_id"])
            brand_id = int(meta["brand_id"])
            price_norm = float(meta["price_norm"])
            pop_prior = float(meta["popularity_prior"])

            i_cnt, i_wsum = self.item_hist_stats.get(item_idx, (0.0, 0.0))
            denom = max(u_prof["weight_sum"], 1.0)
            cat_aff = float(u_prof["cat_counts"].get(cat_id, 0.0)) / denom
            brand_aff = float(u_prof["brand_counts"].get(brand_id, 0.0)) / denom

            label = 1 if item_idx in pos_set else 0
            relevance = float(rel_map.get(item_idx, 1.0 if label == 1 else 0.0))

            rows.append(
                {
                    "query_id": query_id,
                    "user_idx": int(user_idx),
                    "session_id": int(session_id),
                    "item_idx": int(item_idx),
                    "label": label,
                    "relevance": relevance,
                    "tt_sim_score": float(tt_sim),
                    "mf_score": float(mf_scores[rank_pos]),
                    "user_hist_count": float(u_prof["hist_count"]),
                    "user_hist_weight_sum": float(u_prof["weight_sum"]),
                    "user_avg_dwell": float(u_prof["avg_dwell"]),
                    "user_category_affinity": cat_aff,
                    "user_brand_affinity": brand_aff,
                    "item_hist_count": i_cnt,
                    "item_hist_weight_sum": i_wsum,
                    "item_popularity_prior": pop_prior,
                    "item_price_norm": price_norm,
                    "session_events_so_far": sess_count,
                    "session_mean_price_norm": sess_mean_price,
                    "price_diff_from_session_mean": abs(price_norm - sess_mean_price),
                    "time_since_last_user_event_hrs": float(hours_since_last),
                    "item_rank_in_retriever": float(rank_pos + 1),
                }
            )

        return pd.DataFrame(rows)

    def build_training_ranking_dataset(
        self,
        target_events_df: pd.DataFrame,
        top_k_retrieve: int = 50,
        hard_negatives: int = 8,
        random_negatives: int = 4,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Constructs grouped ranking rows per (user_idx, session_id) strictly from target_events_df."""
        rng = np.random.default_rng(seed)
        if target_events_df.empty:
            return pd.DataFrame(columns=FEATURE_COLUMNS + ["query_id", "user_idx", "session_id", "item_idx", "label", "relevance"])

        all_items_arr = np.arange(self.num_items, dtype=np.int64)
        chunks: list[pd.DataFrame] = []

        grouped = target_events_df.sort_values(["event_ts", "event_id"]).groupby(["user_idx", "session_id"], sort=False)
        for (u_idx, s_id), grp in grouped:
            u_int = int(u_idx)
            s_int = int(s_id)
            query_id = f"{u_int}_{s_int}"
            query_ts = int(grp["event_ts"].max())

            pos_items = set(int(x) for x in grp["item_idx"].unique().tolist())
            rel_map: dict[int, float] = {}
            for _, ev in grp.iterrows():
                iid = int(ev["item_idx"])
                rel_map[iid] = max(rel_map.get(iid, 0.0), float(ev["weight"]))

            retrieved = self.retriever.retrieve_candidates(u_int, top_k=top_k_retrieve, exclude_items=None)
            retrieved_ids = [item_i for item_i, _ in retrieved]
            retrieved_score_map = {item_i: sc for item_i, sc in retrieved}

            hard_negs = [item_i for item_i in retrieved_ids if item_i not in pos_items][:hard_negatives]
            excluded_for_rand = pos_items | set(hard_negs)
            avail_rand = np.array([x for x in all_items_arr if int(x) not in excluded_for_rand], dtype=np.int64)
            n_rand = min(random_negatives, len(avail_rand))
            rand_negs = [int(x) for x in rng.choice(avail_rand, size=n_rand, replace=False)] if n_rand > 0 else []

            selected_items = sorted(pos_items) + hard_negs + rand_negs
            seen_local: set[int] = set()
            final_cands: list[tuple[int, float]] = []
            for item_i in selected_items:
                if item_i not in seen_local:
                    seen_local.add(item_i)
                    if item_i in retrieved_score_map:
                        sc = float(retrieved_score_map[item_i])
                    else:
                        sc = float(self.retriever.score_user_items(u_int, np.array([item_i], dtype=np.int64))[0])
                    final_cands.append((item_i, sc))

            q_df = self.build_candidate_feature_rows(
                query_id=query_id,
                user_idx=u_int,
                session_id=s_int,
                query_ts=query_ts,
                session_events_df=grp,
                candidate_items_with_scores=final_cands,
                positive_items=pos_items,
                relevance_map=rel_map,
            )
            if not q_df.empty:
                chunks.append(q_df)

        if not chunks:
            return pd.DataFrame(columns=FEATURE_COLUMNS + ["query_id", "user_idx", "session_id", "item_idx", "label", "relevance"])
        return pd.concat(chunks, ignore_index=True)


def train_gbdt_rankers(
    train_rank_df: pd.DataFrame,
    val_rank_df: pd.DataFrame,
    primary_model: str = "lightgbm",
    also_train_catboost: bool = True,
    lgb_params: dict[str, Any] | None = None,
    catboost_params: dict[str, Any] | None = None,
) -> GBDTRankerBundle:
    """Trains LightGBM LambdaRank (and optionally CatBoost YetiRank) on grouped ranking data."""
    if train_rank_df.empty:
        raise ValueError("Training ranking DataFrame is empty.")

    x_train = train_rank_df[FEATURE_COLUMNS].astype(np.float32)
    y_train_rel = np.clip(np.rint(train_rank_df["relevance"].to_numpy(dtype=np.float32)), 0, 10).astype(np.int32)
    train_groups = train_rank_df.groupby("query_id", sort=False)["item_idx"].count().to_numpy(dtype=np.int32)

    default_lgb: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10, 20],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 15,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "n_estimators": 220,
        "random_state": 42,
        "verbose": -1,
    }
    if lgb_params:
        default_lgb.update(lgb_params)
    default_lgb["verbose"] = -1

    lgb_ranker = lgb.LGBMRanker(**default_lgb)

    fit_kwargs: dict[str, Any] = {
        "X": x_train,
        "y": y_train_rel,
        "group": train_groups,
    }
    if not val_rank_df.empty:
        x_val = val_rank_df[FEATURE_COLUMNS].astype(np.float32)
        y_val_rel = np.clip(np.rint(val_rank_df["relevance"].to_numpy(dtype=np.float32)), 0, 10).astype(np.int32)
        val_groups = val_rank_df.groupby("query_id", sort=False)["item_idx"].count().to_numpy(dtype=np.int32)
        fit_kwargs["eval_set"] = [(x_val, y_val_rel)]
        fit_kwargs["eval_group"] = [val_groups]
        fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=25, verbose=False)]

    lgb_ranker.fit(**fit_kwargs)

    cb_ranker: CatBoostRanker | None = None
    if also_train_catboost:
        cb_cfg: dict[str, Any] = {
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10",
            "iterations": 240,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_seed": 42,
            "verbose": False,
        }
        if catboost_params:
            cb_cfg.update(catboost_params)
        cb_cfg["verbose"] = False

        cb_ranker = CatBoostRanker(**cb_cfg)
        train_pool = Pool(
            data=x_train,
            label=train_rank_df["relevance"].to_numpy(dtype=np.float32),
            group_id=train_rank_df["query_id"].astype(str).to_numpy(),
        )
        if not val_rank_df.empty:
            val_pool = Pool(
                data=val_rank_df[FEATURE_COLUMNS].astype(np.float32),
                label=val_rank_df["relevance"].to_numpy(dtype=np.float32),
                group_id=val_rank_df["query_id"].astype(str).to_numpy(),
            )
            cb_ranker.fit(train_pool, eval_set=val_pool, early_stopping_rounds=25, verbose=False)
        else:
            cb_ranker.fit(train_pool, verbose=False)

    return GBDTRankerBundle(
        primary_model_name=primary_model.lower(),
        lgb_ranker=lgb_ranker,
        catboost_ranker=cb_ranker,
        feature_columns=list(FEATURE_COLUMNS),
    )