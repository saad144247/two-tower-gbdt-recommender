from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml

import numpy as np
import pandas as pd

from recommender.data_loader import InteractionDataset, SQLiteInteractionLoader
from recommender.gbdt_ranker import GBDTRankerBundle, SessionFeatureBuilder, train_gbdt_rankers
from recommender.metrics import evaluate_ranking_queries
from recommender.mlflow_tracker import MLflowExperimentTracker
from recommender.sparse_mf import SparseMatrixFactorizationBaseline
from recommender.temporal_split import TemporalSplitter, TemporalSplitResult
from recommender.two_tower import TwoTowerRetriever


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class PipelineResult:
    """Outputs produced by executing the full two-stage training and evaluation pipeline."""

    dataset: InteractionDataset
    split: TemporalSplitResult
    mf_baseline: SparseMatrixFactorizationBaseline
    two_tower: TwoTowerRetriever
    gbdt_bundle: GBDTRankerBundle
    metrics: dict[str, float]


class RecommenderPipeline:
    """Orchestrates SQLite loading, strict temporal splitting, retrieval, GBDT re-ranking, and MLflow logging."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def _collect_eval_queries(
        self,
        eval_df: pd.DataFrame,
        history_df: pd.DataFrame,
        retriever: TwoTowerRetriever,
        mf_baseline: SparseMatrixFactorizationBaseline,
        gbdt_bundle: GBDTRankerBundle,
        feature_builder: SessionFeatureBuilder,
        candidate_pool_size: int,
        max_eval_queries: int,
        k_values: list[int],
    ) -> dict[str, dict[str, float]]:
        if eval_df.empty:
            out: dict[str, dict[str, float]] = {"mf": {}, "two_tower": {}, "lightgbm": {}, "catboost": {}}
            for m_key in out:
                out[m_key] = evaluate_ranking_queries([], k_values=k_values, prefix=m_key)
            return out

        # Map each user's known historical items from strictly earlier events only
        hist_user_items: dict[int, set[int]] = {}
        for uid, grp in history_df.groupby("user_idx"):
            hist_user_items[int(uid)] = set(int(x) for x in grp["item_idx"].unique().tolist())

        mf_queries: list[tuple[list[int], set[int], dict[int, float]]] = []
        tt_queries: list[tuple[list[int], set[int], dict[int, float]]] = []
        lgb_queries: list[tuple[list[int], set[int], dict[int, float]]] = []
        cb_queries: list[tuple[list[int], set[int], dict[int, float]]] = []

        grouped = eval_df.sort_values(["event_ts", "event_id"]).groupby(["user_idx", "session_id"], sort=False)
        for query_idx, ((u_idx, s_id), grp) in enumerate(grouped):
            if query_idx >= max_eval_queries:
                break
            u_int = int(u_idx)
            s_int = int(s_id)
            query_id = f"{u_int}_{s_int}"
            query_ts = int(grp["event_ts"].max())

            pos_set = set(int(x) for x in grp["item_idx"].unique().tolist())
            if not pos_set:
                continue

            gains: dict[int, float] = {}
            for _, ev in grp.iterrows():
                iid = int(ev["item_idx"])
                gains[iid] = max(gains.get(iid, 0.0), float(ev["weight"]))

            seen_hist = hist_user_items.get(u_int, set())

            # 1. Sparse MF baseline recommendations
            mf_recs = mf_baseline.recommend_for_user(u_int, top_k=max(k_values), exclude_items=seen_hist)
            mf_rec_ids = [item_id for item_id, _ in mf_recs]
            mf_queries.append((mf_rec_ids, pos_set, gains))

            # 2. Two-Tower candidate retrieval via inner product
            tt_cands = retriever.retrieve_candidates(u_int, top_k=candidate_pool_size, exclude_items=seen_hist)
            tt_rec_ids = [item_id for item_id, _ in tt_cands]
            tt_queries.append((tt_rec_ids, pos_set, gains))

            # 3. GBDT re-ranking over the retrieved candidate pool
            cand_feat_df = feature_builder.build_candidate_feature_rows(
                query_id=query_id,
                user_idx=u_int,
                session_id=s_int,
                query_ts=query_ts,
                session_events_df=grp,
                candidate_items_with_scores=tt_cands,
                positive_items=pos_set,
                relevance_map=gains,
            )
            if not cand_feat_df.empty:
                lgb_scores = gbdt_bundle.predict_scores(cand_feat_df, model_name="lightgbm")
                lgb_order = np.argsort(-lgb_scores)
                lgb_ranked_ids = [int(cand_feat_df.iloc[i]["item_idx"]) for i in lgb_order]
                lgb_queries.append((lgb_ranked_ids, pos_set, gains))

                if gbdt_bundle.catboost_ranker is not None:
                    cb_scores = gbdt_bundle.predict_scores(cand_feat_df, model_name="catboost")
                    cb_order = np.argsort(-cb_scores)
                    cb_ranked_ids = [int(cand_feat_df.iloc[i]["item_idx"]) for i in cb_order]
                    cb_queries.append((cb_ranked_ids, pos_set, gains))

        results: dict[str, dict[str, float]] = {
            "sparse_mf": evaluate_ranking_queries(mf_queries, k_values=k_values, prefix="sparse_mf"),
            "two_tower": evaluate_ranking_queries(tt_queries, k_values=k_values, prefix="two_tower"),
            "lightgbm": evaluate_ranking_queries(lgb_queries, k_values=k_values, prefix="lightgbm"),
        }
        if gbdt_bundle.catboost_ranker is not None:
            results["catboost"] = evaluate_ranking_queries(cb_queries, k_values=k_values, prefix="catboost")
        return results

    def run(self) -> PipelineResult:
        seed = int(self.cfg.get("seed", 42))
        db_cfg = self.cfg["database"]
        split_cfg = self.cfg["temporal_split"]
        mf_cfg = self.cfg["sparse_mf"]
        tt_cfg = self.cfg["two_tower"]
        gbdt_cfg = self.cfg["gbdt_ranker"]
        eval_cfg = self.cfg["evaluation"]
        mlf_cfg = self.cfg["mlflow"]

        loader = SQLiteInteractionLoader(
            sqlite_path=db_cfg["sqlite_path"],
            schema_sql_path=db_cfg["schema_sql_path"],
            seed_sql_path=db_cfg["seed_sql_path"],
            extract_sql_path=db_cfg["extract_sql_path"],
            use_synthetic_if_empty=bool(db_cfg.get("use_synthetic_if_empty", True)),
            event_weights=split_cfg.get("event_weights"),
        )
        dataset = loader.build_dataset()

        splitter = TemporalSplitter(
            train_ratio=float(split_cfg.get("train_ratio", 0.65)),
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
            test_ratio=float(split_cfg.get("test_ratio", 0.20)),
            gap_seconds=int(split_cfg.get("gap_seconds", 0)),
            min_interactions_per_user=int(split_cfg.get("min_interactions_per_user", 2)),
        )
        split = splitter.split(dataset.events)

        # Stage 0: Sparse Matrix Factorization baseline trained strictly on train_df
        mf_baseline = SparseMatrixFactorizationBaseline(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            factors=int(mf_cfg.get("factors", 48)),
            regularization=float(mf_cfg.get("regularization", 0.08)),
            iterations=int(mf_cfg.get("iterations", 20)),
            alpha=float(mf_cfg.get("alpha", 15.0)),
            seed=seed,
        ).fit(split.train_df)

        # Stage 1: PyTorch Two-Tower model trained strictly on train_df
        two_tower, tt_losses = TwoTowerRetriever.train_from_data(
            train_df=split.train_df,
            user_features_df=dataset.user_features,
            item_features_df=dataset.item_features,
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embedding_dim=int(tt_cfg.get("embedding_dim", 64)),
            hidden_dim=int(tt_cfg.get("hidden_dim", 128)),
            dropout=float(tt_cfg.get("dropout", 0.15)),
            learning_rate=float(tt_cfg.get("learning_rate", 2e-3)),
            weight_decay=float(tt_cfg.get("weight_decay", 1e-4)),
            batch_size=int(tt_cfg.get("batch_size", 256)),
            epochs=int(tt_cfg.get("epochs", 12)),
            num_negatives=int(tt_cfg.get("num_negatives", 6)),
            temperature=float(tt_cfg.get("temperature", 0.1)),
            seed=seed,
            device_pref=str(self.cfg.get("device", "auto")),
        )

        # Feature builder for GBDT uses only train_df for historical user/item aggregations
        train_feat_builder = SessionFeatureBuilder(
            history_df=split.train_df,
            item_features_df=dataset.item_features,
            retriever=two_tower,
            mf_baseline=mf_baseline,
            num_items=dataset.num_items,
        )

        train_rank_df = train_feat_builder.build_training_ranking_dataset(
            target_events_df=split.train_df,
            top_k_retrieve=int(tt_cfg.get("top_k_retrieve", 50)),
            hard_negatives=int(gbdt_cfg.get("hard_negatives_per_positive", 8)),
            random_negatives=int(gbdt_cfg.get("random_negatives_per_positive", 4)),
            seed=seed,
        )
        val_rank_df = train_feat_builder.build_training_ranking_dataset(
            target_events_df=split.val_df,
            top_k_retrieve=int(tt_cfg.get("top_k_retrieve", 50)),
            hard_negatives=int(gbdt_cfg.get("hard_negatives_per_positive", 8)),
            random_negatives=int(gbdt_cfg.get("random_negatives_per_positive", 4)),
            seed=seed + 1,
        )

        # Stage 2: GBDT re-rankers (LightGBM + optional CatBoost)
        gbdt_bundle = train_gbdt_rankers(
            train_rank_df=train_rank_df,
            val_rank_df=val_rank_df,
            primary_model=str(gbdt_cfg.get("primary_model", "lightgbm")),
            also_train_catboost=bool(gbdt_cfg.get("also_train_catboost", True)),
            lgb_params=gbdt_cfg.get("lightgbm"),
            catboost_params=gbdt_cfg.get("catboost"),
        )

        k_values = [int(k) for k in eval_cfg.get("k_values", [5, 10, 20])]
        pool_size = int(eval_cfg.get("candidate_pool_size", tt_cfg.get("top_k_retrieve", 50)))
        max_queries = int(eval_cfg.get("max_eval_queries", 500))

        # Evaluate on validation split (history = train_df)
        val_eval = self._collect_eval_queries(
            eval_df=split.val_df,
            history_df=split.train_df,
            retriever=two_tower,
            mf_baseline=mf_baseline,
            gbdt_bundle=gbdt_bundle,
            feature_builder=train_feat_builder,
            candidate_pool_size=pool_size,
            max_eval_queries=max_queries,
            k_values=k_values,
        )

        # Evaluate on test split with history strictly prior to test_df (train_df + val_df)
        prior_to_test_df = pd.concat([split.train_df, split.val_df], ignore_index=True)
        test_feat_builder = SessionFeatureBuilder(
            history_df=prior_to_test_df,
            item_features_df=dataset.item_features,
            retriever=two_tower,
            mf_baseline=mf_baseline,
            num_items=dataset.num_items,
        )
        test_eval = self._collect_eval_queries(
            eval_df=split.test_df,
            history_df=prior_to_test_df,
            retriever=two_tower,
            mf_baseline=mf_baseline,
            gbdt_bundle=gbdt_bundle,
            feature_builder=test_feat_builder,
            candidate_pool_size=pool_size,
            max_eval_queries=max_queries,
            k_values=k_values,
        )

        flat_metrics: dict[str, float] = {
            "split/train_events": float(len(split.train_df)),
            "split/val_events": float(len(split.val_df)),
            "split/test_events": float(len(split.test_df)),
            "two_tower/final_train_loss": float(tt_losses[-1]) if tt_losses else 0.0,
        }
        for model_key, m_dict in val_eval.items():
            for metric_name, val in m_dict.items():
                flat_metrics[f"val/{metric_name}"] = float(val)
        for model_key, m_dict in test_eval.items():
            for metric_name, val in m_dict.items():
                flat_metrics[f"test/{metric_name}"] = float(val)

        tracker = MLflowExperimentTracker(
            tracking_uri=str(mlf_cfg.get("tracking_uri", "file:./mlruns")),
            experiment_name=str(mlf_cfg.get("experiment_name", "two_tower_gbdt_ecommerce_recommender")),
            run_name=str(mlf_cfg.get("run_name", "full_two_stage_pipeline")),
            log_models=bool(mlf_cfg.get("log_models", True)),
        )
        with tracker.start_run(tags={"stage": "two_stage_recommender", "split": "temporal"}):
            tracker.log_config_dict(self.cfg)
            tracker.log_epoch_losses(tt_losses, metric_name="two_tower/train_loss")
            tracker.log_metrics_dict(flat_metrics)
            tracker.log_model_artifacts(gbdt_bundle.lgb_ranker, gbdt_bundle.catboost_ranker)

        return PipelineResult(
            dataset=dataset,
            split=split,
            mf_baseline=mf_baseline,
            two_tower=two_tower,
            gbdt_bundle=gbdt_bundle,
            metrics=flat_metrics,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Two-Tower + GBDT E-Commerce Recommender Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    pipeline = RecommenderPipeline(cfg)
    result = pipeline.run()

    print("=== Evaluation Summary ===")
    for k in sorted(result.metrics.keys()):
        print(f"{k}: {result.metrics[k]:.4f}")


if __name__ == "__main__":
    main()