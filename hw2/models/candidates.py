from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import implicit
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from models.data_utils import load_processed_data, resolve_hw2_dir


@dataclass
class CandidateConfig:
    seed: int = 42
    als_factors: int = 64
    als_regularization: float = 0.05
    als_iterations: int = 20
    als_alpha: float = 15.0
    lgcn_emb_dim: int = 64
    lgcn_layers: int = 3
    lgcn_epochs: int = 30
    lgcn_batch_size: int = 16_384
    lgcn_lr: float = 1e-2
    lgcn_reg: float = 1e-4
    tfidf_max_features: int = 50_000
    tfidf_content_chars: int = 1500
    top_k_als: int = 50
    top_k_lgcn: int = 50
    top_k_tfidf: int = 30


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (mat / norms).astype(np.float32)


def _topk_cosine_dense(
    emb_norm: np.ndarray,
    top_k: int,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Точный батчевый поиск top-K ближайших соседей по косинусному сходству."""
    n = emb_norm.shape[0]
    top_idx = np.empty((n, top_k), dtype=np.int32)
    top_scores = np.empty((n, top_k), dtype=np.float32)

    emb_t = emb_norm.T
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = emb_norm[start:end] @ emb_t  # (B, N)
        rows = np.arange(end - start)
        sims[rows, start + rows] = -np.inf

        part_idx = np.argpartition(-sims, top_k, axis=1)[:, :top_k]
        part_scores = np.take_along_axis(sims, part_idx, axis=1)
        order = np.argsort(-part_scores, axis=1)

        top_idx[start:end] = np.take_along_axis(part_idx, order, axis=1)
        top_scores[start:end] = np.take_along_axis(part_scores, order, axis=1)

    return top_idx, top_scores


def _topk_cosine_sparse(
    mat_norm: sp.csr_matrix,
    top_k: int,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Батчевый top-K косинусный поиск для L2-нормированной разреженной TF-IDF матрицы."""
    n = mat_norm.shape[0]
    top_idx = np.empty((n, top_k), dtype=np.int32)
    top_scores = np.empty((n, top_k), dtype=np.float32)

    mat_t = mat_norm.T.tocsc()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = (mat_norm[start:end] @ mat_t).toarray().astype(np.float32)
        rows = np.arange(end - start)
        sims[rows, start + rows] = -np.inf

        part_idx = np.argpartition(-sims, top_k, axis=1)[:, :top_k]
        part_scores = np.take_along_axis(sims, part_idx, axis=1)
        order = np.argsort(-part_scores, axis=1)

        top_idx[start:end] = np.take_along_axis(part_idx, order, axis=1)
        top_scores[start:end] = np.take_along_axis(part_scores, order, axis=1)

    return top_idx, top_scores


def train_als(
    user_item_csr: sp.csr_matrix,
    cfg: CandidateConfig,
) -> np.ndarray:
    """Обучает implicit ALS на положительных взаимодействиях history и возвращает нормированные item-эмбеддинги."""
    t0 = time.time()
    conf_matrix = (user_item_csr.astype(np.float32) * cfg.als_alpha).tocsr()
    model = implicit.als.AlternatingLeastSquares(
        factors=cfg.als_factors,
        regularization=cfg.als_regularization,
        iterations=cfg.als_iterations,
        random_state=cfg.seed,
    )
    model.fit(conf_matrix, show_progress=True)
    item_factors = np.asarray(model.item_factors, dtype=np.float32)
    assert item_factors.shape[0] == user_item_csr.shape[1], (
        f"Ожидалось {user_item_csr.shape[1]} item_factors, получено {item_factors.shape[0]}"
    )
    print(f"[ALS] Обучен за {time.time() - t0:.1f}s | shape={item_factors.shape}")
    return _l2_normalize(item_factors)


def _build_lightgcn_adj(
    u_pos: np.ndarray,
    i_pos: np.ndarray,
    n_users: int,
    n_items: int,
) -> torch.Tensor:
    """Строит симметрично нормированную матрицу смежности D^{-1/2} A D^{-1/2} для двудольного графа."""
    n_nodes = n_users + n_items
    rows = np.concatenate([u_pos, i_pos + n_users])
    cols = np.concatenate([i_pos + n_users, u_pos])

    deg = np.bincount(rows, minlength=n_nodes).astype(np.float32)
    deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    vals = deg_inv_sqrt[rows] * deg_inv_sqrt[cols]

    indices = torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))
    values = torch.from_numpy(vals)
    return torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()


class LightGCN(nn.Module):
    """Классическая архитектура LightGCN (He et al., SIGIR 2020) без нелинейностей и матриц весов."""

    def __init__(self, n_users: int, n_items: int, emb_dim: int, n_layers: int):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def propagate(self, norm_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        layers = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(norm_adj, x)
            layers.append(x)
        out = torch.stack(layers, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]


def train_lightgcn(
    u_pos: np.ndarray,
    i_pos: np.ndarray,
    n_users: int,
    n_items: int,
    cfg: CandidateConfig,
) -> Tuple[np.ndarray, List[float]]:
    """Обучает LightGCN с BPR-лоссом на положительных взаимодействиях history (CPU)."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    norm_adj = _build_lightgcn_adj(u_pos, i_pos, n_users, n_items)
    model = LightGCN(n_users, n_items, cfg.lgcn_emb_dim, cfg.lgcn_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lgcn_lr)

    n_edges = len(u_pos)
    epoch_losses: List[float] = []

    pbar = tqdm(range(1, cfg.lgcn_epochs + 1), desc="LightGCN epochs")
    for epoch in pbar:
        model.train()
        perm = rng.permutation(n_edges)
        neg_all = rng.integers(0, n_items, size=n_edges, dtype=np.int64)

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_edges, cfg.lgcn_batch_size):
            end = min(start + cfg.lgcn_batch_size, n_edges)
            idx = perm[start:end]

            bu = torch.from_numpy(u_pos[idx].astype(np.int64))
            bp = torch.from_numpy(i_pos[idx].astype(np.int64))
            bn = torch.from_numpy(neg_all[start:end])

            u_final, i_final = model.propagate(norm_adj)
            u_e = u_final[bu]
            pos_e = i_final[bp]
            neg_e = i_final[bn]

            pos_scores = (u_e * pos_e).sum(dim=1)
            neg_scores = (u_e * neg_e).sum(dim=1)
            bpr_loss = F.softplus(neg_scores - pos_scores).mean()

            reg_loss = (
                model.user_emb.weight[bu].pow(2).sum()
                + model.item_emb.weight[bp].pow(2).sum()
                + model.item_emb.weight[bn].pow(2).sum()
            ) / (2.0 * len(idx))

            loss = bpr_loss + cfg.lgcn_reg * reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        epoch_losses.append(round(avg_loss, 5))
        pbar.set_postfix(loss=f"{avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        _, i_final = model.propagate(norm_adj)
        item_emb = i_final.cpu().numpy().astype(np.float32)

    print(
        f"[LightGCN] Обучен за {time.time() - t0:.1f}s | "
        f"loss: {epoch_losses[0]:.4f} -> {epoch_losses[-1]:.4f} | shape={item_emb.shape}"
    )
    return _l2_normalize(item_emb), epoch_losses


def build_tfidf_matrix(
    df_catalog: pd.DataFrame,
    cfg: CandidateConfig,
) -> sp.csr_matrix:
    """Строит L2-нормированную TF-IDF матрицу по заголовкам (усиленный вес) и тексту статей."""
    t0 = time.time()
    texts = (
        df_catalog["title"].fillna("")
        + " "
        + df_catalog["title"].fillna("")
        + " "
        + df_catalog["content"].fillna("").str.slice(0, cfg.tfidf_content_chars)
    ).tolist()

    vectorizer = TfidfVectorizer(
        max_features=cfg.tfidf_max_features,
        min_df=2,
        max_df=0.5,
        sublinear_tf=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[а-яА-ЯёЁa-zA-Z]{2,}\b",
        dtype=np.float32,
    )
    tfidf_mat = vectorizer.fit_transform(texts).tocsr()
    print(f"[TF-IDF] Построена матрица за {time.time() - t0:.1f}s | shape={tfidf_mat.shape}, nnz={tfidf_mat.nnz:,}")
    return tfidf_mat


def _flatten_topk(
    topk_idx: np.ndarray,
    topk_scores: np.ndarray,
    n_cat: int,
    min_score: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Преобразует матрицу (N, K) в плоские int64-ключи пар и 1-based ранги."""
    n, k = topk_idx.shape
    anchors = np.repeat(np.arange(n, dtype=np.int64), k)
    cands = topk_idx.ravel().astype(np.int64)
    ranks = np.tile(np.arange(1, k + 1, dtype=np.int16), n)

    mask = anchors != cands
    if min_score is not None:
        mask &= topk_scores.ravel() > min_score

    keys = anchors[mask] * np.int64(n_cat) + cands[mask]
    return keys, ranks[mask]


def build_candidates(
    cfg: CandidateConfig = CandidateConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Обучает ALS, LightGCN и TF-IDF на сплите history, строит объединённые i2i-списки
    и сохраняет кандидатов + эмбеддинги в hw2/data/processed/.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    stats_path = proc_dir / "candidates_stats.json"

    if stats_path.exists() and (proc_dir / "candidates.parquet").exists() and not force:
        print(f"Найдены готовые i2i-кандидаты в {proc_dir}. Используйте force=True для пересборки.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_all = time.time()
    data = load_processed_data(hw2_path)
    df_users = data["users"]
    df_items = data["items"]
    df_history = data["history"]

    df_catalog = df_items[df_items["in_catalog"]].sort_values("item_idx").reset_index(drop=True)
    cat_item_ids = df_catalog["item_idx"].to_numpy(dtype=np.int32)
    n_cat = len(cat_item_ids)
    n_users = int(df_users["user_idx"].max()) + 1

    item_to_cat = np.full(len(df_items), -1, dtype=np.int32)
    item_to_cat[cat_item_ids] = np.arange(n_cat, dtype=np.int32)

    hist_pos = df_history[df_history["rating"] == 1]
    u_all = hist_pos["user_idx"].to_numpy(dtype=np.int32)
    i_cat_all = item_to_cat[hist_pos["item_idx"].to_numpy(dtype=np.int32)]
    valid = i_cat_all >= 0
    u_pos = u_all[valid]
    i_pos = i_cat_all[valid]

    user_item_csr = sp.csr_matrix(
        (np.ones(len(u_pos), dtype=np.float32), (u_pos, i_pos)),
        shape=(n_users, n_cat),
    )
    user_item_csr.sum_duplicates()
    user_item_csr.data[:] = 1.0
    print(f"[Data] Положительных рёбер в history внутри каталога: {user_item_csr.nnz:,} ({n_users:,} users x {n_cat:,} items)")

    als_emb = train_als(user_item_csr, cfg)
    als_idx, als_scores = _topk_cosine_dense(als_emb, cfg.top_k_als)

    coo = user_item_csr.tocoo()
    lgcn_emb, lgcn_losses = train_lightgcn(coo.row, coo.col, n_users, n_cat, cfg)
    lgcn_idx, lgcn_scores = _topk_cosine_dense(lgcn_emb, cfg.top_k_lgcn)

    tfidf_mat = build_tfidf_matrix(df_catalog, cfg)
    tfidf_idx, tfidf_scores = _topk_cosine_sparse(tfidf_mat, cfg.top_k_tfidf)

    print("[Merge] Объединение i2i-списков ALS + LightGCN + TF-IDF...")
    k_als, r_als = _flatten_topk(als_idx, als_scores, n_cat)
    k_lgcn, r_lgcn = _flatten_topk(lgcn_idx, lgcn_scores, n_cat)
    k_tfidf, r_tfidf = _flatten_topk(tfidf_idx, tfidf_scores, n_cat, min_score=1e-6)

    all_keys = np.unique(np.concatenate([k_als, k_lgcn, k_tfidf]))
    n_pairs = len(all_keys)

    als_rank = np.full(n_pairs, 999, dtype=np.int16)
    lgcn_rank = np.full(n_pairs, 999, dtype=np.int16)
    tfidf_rank = np.full(n_pairs, 999, dtype=np.int16)

    als_rank[np.searchsorted(all_keys, k_als)] = r_als
    lgcn_rank[np.searchsorted(all_keys, k_lgcn)] = r_lgcn
    tfidf_rank[np.searchsorted(all_keys, k_tfidf)] = r_tfidf

    from_als = (als_rank < 999).astype(np.int8)
    from_lgcn = (lgcn_rank < 999).astype(np.int8)
    from_tfidf = (tfidf_rank < 999).astype(np.int8)
    n_sources = (from_als + from_lgcn + from_tfidf).astype(np.int8)

    anchor_cat = (all_keys // np.int64(n_cat)).astype(np.int32)
    cand_cat = (all_keys % np.int64(n_cat)).astype(np.int32)

    df_cands = pd.DataFrame(
        {
            "anchor_idx": cat_item_ids[anchor_cat],
            "cand_idx": cat_item_ids[cand_cat],
            "anchor_cat": anchor_cat,
            "cand_cat": cand_cat,
            "als_rank": als_rank,
            "lgcn_rank": lgcn_rank,
            "tfidf_rank": tfidf_rank,
            "from_als": from_als,
            "from_lgcn": from_lgcn,
            "from_tfidf": from_tfidf,
            "n_sources": n_sources,
        }
    )

    np.save(proc_dir / "catalog_item_ids.npy", cat_item_ids)
    np.save(proc_dir / "als_item_emb.npy", als_emb)
    np.save(proc_dir / "lgcn_item_emb.npy", lgcn_emb)
    sp.save_npz(proc_dir / "tfidf_matrix.npz", tfidf_mat)
    df_cands.to_parquet(proc_dir / "candidates.parquet", index=False)

    list_lens = df_cands.groupby("anchor_idx").size()
    stats = {
        "config": asdict(cfg),
        "n_catalog_items": n_cat,
        "n_history_pos_edges": int(user_item_csr.nnz),
        "total_candidate_pairs": int(n_pairs),
        "avg_list_length": round(float(list_lens.mean()), 2),
        "min_list_length": int(list_lens.min()),
        "max_list_length": int(list_lens.max()),
        "source_counts": {
            "from_als": int(from_als.sum()),
            "from_lgcn": int(from_lgcn.sum()),
            "from_tfidf": int(from_tfidf.sum()),
            "overlap_als_lgcn": int(((from_als == 1) & (from_lgcn == 1)).sum()),
            "overlap_all_three": int((n_sources == 3).sum()),
        },
        "lgcn_loss_start": lgcn_losses[0],
        "lgcn_loss_end": lgcn_losses[-1],
        "lgcn_losses": lgcn_losses,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Done] Собрано {n_pairs:,} уникальных i2i-пар "
        f"(средняя длина списка: {stats['avg_list_length']}) за {stats['elapsed_sec']}s."
    )
    return stats


if __name__ == "__main__":
    import sys

    hw2_root = Path(__file__).resolve().parents[1]
    if str(hw2_root) not in sys.path:
        sys.path.insert(0, str(hw2_root))
    summary = build_candidates(force=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "lgcn_losses"}, ensure_ascii=False, indent=2))
