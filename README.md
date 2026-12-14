# Two-Tower & GBDT Recommender with Time-Split Validation

An end-to-end two-stage e-commerce recommendation system built with **Python**, **PyTorch**, **LightGBM**, **CatBoost**, **MLflow**, and **SQL**. The system retrieves candidate items via inner-product similarity in a learned Two-Tower embedding space, re-ranks candidates with gradient-boosted decision trees using session and historical interaction features, and evaluates all models under strict temporal cross-validation with full MLflow experiment tracking.

## Architecture Overview

Modern e-commerce catalogs scale to tens or hundreds of thousands of SKUs, making exact scoring with heavy cross-feature models too slow for low-latency serving. This project separates recommendation into two stages:

1. **Stage 1 — Candidate Retrieval (PyTorch Two-Tower Network):**
   - A **User Tower** maps user IDs, loyalty tiers, and normalized historical activity/spend features into a 64-dimensional L2-normalized vector.
   - An **Item Tower** maps item IDs, categories, brands, normalized prices, and popularity priors into a matching 64-dimensional L2-normalized vector.
   - Because item vectors depend only on item features, item representations are precomputed into an index matrix, and top-$K$ candidates are retrieved via inner-product similarity (`item_embeddings @ user_embedding`).
   - A **Sparse Matrix Factorization (ALS)** baseline trained on a CSR implicit interaction matrix serves as a benchmark against neural retrieval.

2. **Stage 2 — Candidate Re-Ranking (LightGBM & CatBoost):**
   - For each `(user, session)` query, the top-$K$ candidates from the Two-Tower retriever are enriched with session context, user-item category/brand affinities, price alignment relative to the active session, recency since the last interaction, and retriever rank features.
   - **LightGBM (`LGBMRanker` with `lambdarank`)** and **CatBoost (`CatBoostRanker` with `YetiRank`)** score and re-order the candidate set to maximize top-$K$ ranking quality.

3. **Evaluation & Experiment Tracking (MLflow):**
   - Every stage is evaluated across configurable cutoffs (`K = 5, 10, 20`) using **NDCG@K** and **Recall@K**.
   - Hyperparameters, resolved configuration YAML, epoch losses, NDCG@K/Recall@K metrics, and trained GBDT model artifacts are logged to MLflow.

## Tech Stack

- **Language & Numerics:** Python 3.10+, NumPy, Pandas, SciPy
- **Neural Retrieval:** PyTorch (`nn.Module`, `Embedding`, `LayerNorm`, `AdamW`, `CrossEntropyLoss`)
- **GBDT Re-Rankers:** LightGBM (`LGBMRanker`), CatBoost (`CatBoostRanker`)
- **Data Layer:** SQLite + SQL DDL/DML/Query scripts (`sql/01_schema.sql`, `sql/02_synthetic_seed.sql`, `sql/03_extract_interactions.sql`)
- **Experiment Tracking:** MLflow
- **Configuration:** YAML (`config/config.yaml`)

## Strict Temporal Split & Leakage Prevention

Random train/test splits leak future catalog popularity and subsequent user behavior into training. This pipeline enforces strict chronological ordering:

- Events are sorted by `(event_ts, event_id)` and partitioned by timestamp cutoffs into **Train** (`65%`), **Validation** (`15%`), and **Test** (`20%`) splits, with an optional `gap_seconds` buffer.
- `TemporalSplitResult.verify_no_future_leakage()` asserts that timestamps do not cross split boundaries out of order.
- When building features for validation or test queries, historical user counts, dwell averages, and category/brand affinities are computed strictly from events occurring up to or before `query_ts` and strictly within the preceding history window (`train_df` when evaluating `val_df`, and `train_df + val_df` when evaluating `test_df`).
- Previously interacted items from prior history are excluded during candidate retrieval evaluation so metrics reflect discovery of new relevant items.

## Evaluation Metrics (`NDCG@K` and `Recall@K`)

- **Recall@K:** Measures the fraction of a session's positive/relevant items that appear inside the top-$K$ recommended items.
- **NDCG@K (Normalized Discounted Cumulative Gain):** Weights higher-ranked relevant items logarithmically (`1 / log2(rank + 2)`) using graded event weights (`view = 1.0`, `add_to_cart = 3.0`, `purchase = 5.0`) and normalizes against the ideal ranking (`IDCG@K`).

## Project Structure

```text
two_tower_gbdt_recommender/
├── config/
│   └── config.yaml
├── sql/
│   ├── 01_schema.sql
│   ├── 02_synthetic_seed.sql
│   └── 03_extract_interactions.sql
├── src/
│   └── recommender/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── gbdt_ranker.py
│       ├── metrics.py
│       ├── mlflow_tracker.py
│       ├── pipeline.py
│       ├── sparse_mf.py
│       ├── temporal_split.py
│       └── two_tower.py
├── pyproject.toml
└── README.md
```

Setup Instructions
Linux / macOS

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .

Windows (Command Prompt)

python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .

Running the Pipeline
Linux / macOS

PYTHONPATH=src python -m recommender.pipeline --config config/config.yaml

Windows (Command Prompt)

set PYTHONPATH=src&& python -m recommender.pipeline --config config/config.yaml

Sample Benchmark Results
On the default synthetic dataset (3,640 train events, 840 validation events across 210 queries, 1,120 test events across 280 queries; Two-Tower final train loss 0.6178):
```
Model	       Test Recall@1 	Test Recall@20	               Test NDCG@10	          Test NDCG@20
Sparse MF	    0.2357	         0.3857	                      0.1390	                0.1827
Two-Tower	    0.2089	         0.4598	                      0.0998	                0.1828
LightGBM	       0.1670	         0.4241	                      0.0825	                0.1681
CatBoost        0.0661           0.1812                         0.0521                  0.0894
```
