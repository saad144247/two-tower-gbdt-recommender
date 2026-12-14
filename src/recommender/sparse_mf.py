from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class SparseMatrixFactorizationBaseline:
    """Alternating least squares (ALS) implicit matrix factorization baseline on sparse CSR matrices."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        factors: int = 48,
        regularization: float = 0.08,
        iterations: int = 20,
        alpha: float = 15.0,
        seed: int = 42,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.iterations = int(iterations)
        self.alpha = float(alpha)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        scale = 0.1 / np.sqrt(max(self.factors, 1))
        self.user_factors = rng.normal(0.0, scale, size=(self.num_users, self.factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, scale, size=(self.num_items, self.factors)).astype(np.float32)
        self.item_bias = np.zeros(self.num_items, dtype=np.float32)

    def build_interaction_matrix(self, df: pd.DataFrame) -> csr_matrix:
        if df.empty:
            return csr_matrix((self.num_users, self.num_items), dtype=np.float32)

        agg = (
            df.groupby(["user_idx", "item_idx"], as_index=False)["weight"]
            .sum()
        )
        rows = agg["user_idx"].to_numpy(dtype=np.int32)
        cols = agg["item_idx"].to_numpy(dtype=np.int32)
        vals = agg["weight"].to_numpy(dtype=np.float32)
        mat = csr_matrix((vals, (rows, cols)), shape=(self.num_users, self.num_items), dtype=np.float32)
        mat.sum_duplicates()
        return mat

    def fit(self, train_df: pd.DataFrame) -> "SparseMatrixFactorizationBaseline":
        r_mat = self.build_interaction_matrix(train_df)
        c_ui = r_mat.multiply(self.alpha).tocsr()
        c_iu = c_ui.T.tocsr()

        # Item bias from normalized interaction strength
        item_sums = np.asarray(r_mat.sum(axis=0)).ravel()
        max_sum = max(float(item_sums.max()), 1.0)
        self.item_bias = (item_sums / max_sum).astype(np.float32)

        eye_f = np.eye(self.factors, dtype=np.float32)
        reg_eye = self.regularization * eye_f

        for _ in range(self.iterations):
            # Update user factors given item factors
            yty = self.item_factors.T @ self.item_factors + reg_eye
            for u in range(self.num_users):
                start, end = c_ui.indptr[u], c_ui.indptr[u + 1]
                if start == end:
                    continue
                idx = c_ui.indices[start:end]
                conf = c_ui.data[start:end]
                y_u = self.item_factors[idx]
                # (Y^T (I + diag(c)) Y + reg*I) x_u = Y^T (1 + c)
                a_u = yty + (y_u.T * conf) @ y_u
                b_u = y_u.T @ (1.0 + conf)
                self.user_factors[u] = np.linalg.solve(a_u, b_u).astype(np.float32)

            # Update item factors given user factors
            xtx = self.user_factors.T @ self.user_factors + reg_eye
            for i in range(self.num_items):
                start, end = c_iu.indptr[i], c_iu.indptr[i + 1]
                if start == end:
                    continue
                idx = c_iu.indices[start:end]
                conf = c_iu.data[start:end]
                x_i = self.user_factors[idx]
                a_i = xtx + (x_i.T * conf) @ x_i
                b_i = x_i.T @ (1.0 + conf)
                self.item_factors[i] = np.linalg.solve(a_i, b_i).astype(np.float32)

        return self

    def score_user_items(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        u_vec = self.user_factors[user_idx]
        v_mat = self.item_factors[item_indices]
        scores = v_mat @ u_vec + self.item_bias[item_indices]
        return scores.astype(np.float32)

    def recommend_for_user(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        scores = self.item_factors @ self.user_factors[user_idx] + self.item_bias
        if exclude_items:
            for item_idx in exclude_items:
                if 0 <= item_idx < self.num_items:
                    scores[item_idx] = -np.inf
        k_eff = min(top_k, self.num_items)
        top_indices = np.argpartition(-scores, kth=max(k_eff - 1, 0))[:k_eff]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(int(idx), float(scores[idx])) for idx in top_indices if np.isfinite(scores[idx])]