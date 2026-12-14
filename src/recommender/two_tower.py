from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def resolve_torch_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


class _PairwiseInteractionDataset(Dataset):
    """Generates (user_idx, pos_item_idx, neg_item_indices) samples from historical interactions."""

    def __init__(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        weights: np.ndarray,
        num_items: int,
        num_negatives: int = 6,
        seed: int = 42,
    ) -> None:
        self.user_indices = user_indices.astype(np.int64)
        self.item_indices = item_indices.astype(np.int64)
        self.weights = weights.astype(np.float32)
        self.num_items = int(num_items)
        self.num_negatives = int(num_negatives)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.user_indices)

    def __getitem__(self, idx: int) -> tuple[int, int, np.ndarray, float]:
        u = int(self.user_indices[idx])
        pos_i = int(self.item_indices[idx])
        w = float(self.weights[idx])

        neg_items = self.rng.integers(0, self.num_items, size=self.num_negatives, endpoint=False)
        for j in range(self.num_negatives):
            if int(neg_items[j]) == pos_i:
                neg_items[j] = (pos_i + 1 + j) % self.num_items
        return u, pos_i, neg_items.astype(np.int64), w


class UserTower(nn.Module):
    """Neural user tower encoding user ID, loyalty tier, and normalized activity features."""

    def __init__(
        self,
        num_users: int,
        num_loyalty_tiers: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.loyalty_emb = nn.Embedding(num_loyalty_tiers, 16)
        self.cont_proj = nn.Linear(2, 16)
        in_dim = embed_dim + 16 + 16
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, user_idx: torch.Tensor, loyalty_idx: torch.Tensor, cont_feats: torch.Tensor) -> torch.Tensor:
        u_vec = self.user_emb(user_idx)
        l_vec = self.loyalty_emb(loyalty_idx)
        c_vec = self.cont_proj(cont_feats)
        x = torch.cat([u_vec, l_vec, c_vec], dim=-1)
        out = self.mlp(x)
        return nn.functional.normalize(out, p=2, dim=-1)


class ItemTower(nn.Module):
    """Neural item tower encoding item ID, category, brand, price, and popularity prior."""

    def __init__(
        self,
        num_items: int,
        num_categories: int,
        num_brands: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(num_items, embed_dim)
        self.cat_emb = nn.Embedding(num_categories, 16)
        self.brand_emb = nn.Embedding(num_brands, 16)
        self.cont_proj = nn.Linear(2, 16)
        in_dim = embed_dim + 16 + 16 + 16
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        item_idx: torch.Tensor,
        cat_idx: torch.Tensor,
        brand_idx: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> torch.Tensor:
        i_vec = self.item_emb(item_idx)
        c_vec = self.cat_emb(cat_idx)
        b_vec = self.brand_emb(brand_idx)
        p_vec = self.cont_proj(cont_feats)
        x = torch.cat([i_vec, c_vec, b_vec, p_vec], dim=-1)
        out = self.mlp(x)
        return nn.functional.normalize(out, p=2, dim=-1)


class TwoTowerNetwork(nn.Module):
    """Joint Two-Tower model producing L2-normalized user and item embeddings for inner-product retrieval."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_categories: int,
        num_brands: int,
        num_loyalty_tiers: int = 4,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.user_tower = UserTower(
            num_users=num_users,
            num_loyalty_tiers=num_loyalty_tiers,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.item_tower = ItemTower(
            num_items=num_items,
            num_categories=num_categories,
            num_brands=num_brands,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode_users(
        self,
        user_idx: torch.Tensor,
        loyalty_idx: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> torch.Tensor:
        return self.user_tower(user_idx, loyalty_idx, cont_feats)

    def encode_items(
        self,
        item_idx: torch.Tensor,
        cat_idx: torch.Tensor,
        brand_idx: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> torch.Tensor:
        return self.item_tower(item_idx, cat_idx, brand_idx, cont_feats)

    def forward(
        self,
        user_idx: torch.Tensor,
        user_loyalty: torch.Tensor,
        user_cont: torch.Tensor,
        pos_item_idx: torch.Tensor,
        pos_cat_idx: torch.Tensor,
        pos_brand_idx: torch.Tensor,
        pos_item_cont: torch.Tensor,
        neg_item_idx: torch.Tensor,
        neg_cat_idx: torch.Tensor,
        neg_brand_idx: torch.Tensor,
        neg_item_cont: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # user_emb: [B, D]
        user_emb = self.encode_users(user_idx, user_loyalty, user_cont)
        # pos_emb: [B, D]
        pos_emb = self.encode_items(pos_item_idx, pos_cat_idx, pos_brand_idx, pos_item_cont)
        # neg_emb: [B, N, D]
        bsz, n_neg = neg_item_idx.shape
        neg_emb = self.encode_items(
            neg_item_idx.reshape(-1),
            neg_cat_idx.reshape(-1),
            neg_brand_idx.reshape(-1),
            neg_item_cont.reshape(-1, neg_item_cont.shape[-1]),
        ).reshape(bsz, n_neg, -1)

        pos_logits = torch.sum(user_emb * pos_emb, dim=-1, keepdim=True) / self.temperature
        neg_logits = torch.bmm(neg_emb, user_emb.unsqueeze(-1)).squeeze(-1) / self.temperature
        logits = torch.cat([pos_logits, neg_logits], dim=-1)
        targets = torch.zeros(bsz, dtype=torch.long, device=logits.device)
        return logits, targets


@dataclass
class TwoTowerRetriever:
    """Trained Two-Tower retriever with precomputed item embedding index and inner-product search."""

    model: TwoTowerNetwork
    device: torch.device
    user_loyalty_arr: np.ndarray
    user_cont_arr: np.ndarray
    item_cat_arr: np.ndarray
    item_brand_arr: np.ndarray
    item_cont_arr: np.ndarray
    item_embeddings: np.ndarray

    @classmethod
    def train_from_data(
        cls,
        train_df: pd.DataFrame,
        user_features_df: pd.DataFrame,
        item_features_df: pd.DataFrame,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 12,
        num_negatives: int = 6,
        temperature: float = 0.1,
        seed: int = 42,
        device_pref: str = "auto",
    ) -> tuple["TwoTowerRetriever", list[float]]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        device = resolve_torch_device(device_pref)

        # Build aligned user attribute arrays
        user_loyalty_arr = np.zeros(num_users, dtype=np.int64)
        user_cont_arr = np.zeros((num_users, 2), dtype=np.float32)
        u_counts = train_df.groupby("user_idx")["event_id"].count().to_dict()
        u_spend = train_df.groupby("user_idx")["price_cents"].mean().to_dict()
        max_u_cnt = max(float(max(u_counts.values(), default=1.0)), 1.0)
        max_u_spend = max(float(max(u_spend.values(), default=1.0)), 1.0)

        for _, row in user_features_df.iterrows():
            u_idx = int(row["user_idx"])
            if 0 <= u_idx < num_users:
                user_loyalty_arr[u_idx] = int(np.clip(row.get("loyalty_tier", 0), 0, 3))
                user_cont_arr[u_idx, 0] = float(u_counts.get(u_idx, 0)) / max_u_cnt
                user_cont_arr[u_idx, 1] = float(u_spend.get(u_idx, 0.0)) / max_u_spend

        # Build aligned item attribute arrays
        cat_vals = sorted(item_features_df["category_id"].unique().tolist())
        brand_vals = sorted(item_features_df["brand_id"].unique().tolist())
        cat_map = {int(c): i for i, c in enumerate(cat_vals)}
        brand_map = {int(b): i for i, b in enumerate(brand_vals)}

        item_cat_arr = np.zeros(num_items, dtype=np.int64)
        item_brand_arr = np.zeros(num_items, dtype=np.int64)
        item_cont_arr = np.zeros((num_items, 2), dtype=np.float32)

        max_price = max(float(item_features_df["price_cents"].max()), 1.0)
        for _, row in item_features_df.iterrows():
            i_idx = int(row["item_idx"])
            if 0 <= i_idx < num_items:
                item_cat_arr[i_idx] = cat_map.get(int(row["category_id"]), 0)
                item_brand_arr[i_idx] = brand_map.get(int(row["brand_id"]), 0)
                item_cont_arr[i_idx, 0] = float(row["price_cents"]) / max_price
                item_cont_arr[i_idx, 1] = float(np.clip(row.get("popularity_prior", 0.5), 0.0, 1.0))

        model = TwoTowerNetwork(
            num_users=num_users,
            num_items=num_items,
            num_categories=max(len(cat_map), 1),
            num_brands=max(len(brand_map), 1),
            num_loyalty_tiers=4,
            embed_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            temperature=temperature,
        ).to(device)

        dataset = _PairwiseInteractionDataset(
            user_indices=train_df["user_idx"].to_numpy(),
            item_indices=train_df["item_idx"].to_numpy(),
            weights=train_df["weight"].to_numpy(),
            num_items=num_items,
            num_negatives=num_negatives,
            seed=seed,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss(reduction="none")

        t_user_loyalty = torch.from_numpy(user_loyalty_arr).to(device)
        t_user_cont = torch.from_numpy(user_cont_arr).to(device)
        t_item_cat = torch.from_numpy(item_cat_arr).to(device)
        t_item_brand = torch.from_numpy(item_brand_arr).to(device)
        t_item_cont = torch.from_numpy(item_cont_arr).to(device)

        epoch_losses: list[float] = []
        for _ in range(epochs):
            model.train()
            running_loss = 0.0
            total_samples = 0
            for b_u, b_pos, b_neg, b_w in loader:
                b_u = b_u.to(device)
                b_pos = b_pos.to(device)
                b_neg = b_neg.to(device)
                b_w = b_w.to(device)

                logits, targets = model(
                    user_idx=b_u,
                    user_loyalty=t_user_loyalty[b_u],
                    user_cont=t_user_cont[b_u],
                    pos_item_idx=b_pos,
                    pos_cat_idx=t_item_cat[b_pos],
                    pos_brand_idx=t_item_brand[b_pos],
                    pos_item_cont=t_item_cont[b_pos],
                    neg_item_idx=b_neg,
                    neg_cat_idx=t_item_cat[b_neg],
                    neg_brand_idx=t_item_brand[b_neg],
                    neg_item_cont=t_item_cont[b_neg],
                )
                per_sample_loss = criterion(logits, targets)
                norm_weights = b_w / torch.clamp(b_w.mean(), min=1e-6)
                loss = (per_sample_loss * norm_weights).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * len(b_u)
                total_samples += len(b_u)

            epoch_losses.append(running_loss / max(total_samples, 1))

        retriever = cls(
            model=model,
            device=device,
            user_loyalty_arr=user_loyalty_arr,
            user_cont_arr=user_cont_arr,
            item_cat_arr=item_cat_arr,
            item_brand_arr=item_brand_arr,
            item_cont_arr=item_cont_arr,
            item_embeddings=np.zeros((num_items, embedding_dim), dtype=np.float32),
        )
        retriever.refresh_item_index()
        return retriever, epoch_losses

    @torch.no_grad()
    def refresh_item_index(self) -> np.ndarray:
        self.model.eval()
        num_items = len(self.item_cat_arr)
        all_idx = torch.arange(num_items, dtype=torch.long, device=self.device)
        t_cat = torch.from_numpy(self.item_cat_arr).to(self.device)
        t_brand = torch.from_numpy(self.item_brand_arr).to(self.device)
        t_cont = torch.from_numpy(self.item_cont_arr).to(self.device)

        emb = self.model.encode_items(all_idx, t_cat, t_brand, t_cont)
        self.item_embeddings = emb.cpu().numpy().astype(np.float32)
        return self.item_embeddings

    @torch.no_grad()
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        self.model.eval()
        u_t = torch.tensor([user_idx], dtype=torch.long, device=self.device)
        l_t = torch.tensor([self.user_loyalty_arr[user_idx]], dtype=torch.long, device=self.device)
        c_t = torch.from_numpy(self.user_cont_arr[user_idx : user_idx + 1]).to(self.device)
        vec = self.model.encode_users(u_t, l_t, c_t).squeeze(0)
        return vec.cpu().numpy().astype(np.float32)

    def retrieve_candidates(
        self,
        user_idx: int,
        top_k: int = 50,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        u_vec = self.get_user_embedding(user_idx)
        # Inner-product similarity over normalized embeddings equals cosine similarity
        scores = self.item_embeddings @ u_vec
        if exclude_items:
            for item_idx in exclude_items:
                if 0 <= item_idx < len(scores):
                    scores[item_idx] = -np.inf
        k_eff = min(top_k, len(scores))
        top_indices = np.argpartition(-scores, kth=max(k_eff - 1, 0))[:k_eff]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(int(idx), float(scores[idx])) for idx in top_indices if np.isfinite(scores[idx])]

    def score_user_items(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        u_vec = self.get_user_embedding(user_idx)
        candidate_embs = self.item_embeddings[item_indices]
        return (candidate_embs @ u_vec).astype(np.float32)