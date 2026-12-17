from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

_HW2_ROOT = Path(__file__).resolve().parents[1]
if str(_HW2_ROOT) not in sys.path:
    sys.path.insert(0, str(_HW2_ROOT))

from models.data_utils import load_processed_data, resolve_hw2_dir


@dataclass
class RankingConfig:
    seed: int = 42
    top_k_eval: int = 10
    user_cand_pool_size: int = 100
    batch_size: int = 1000
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 30


USER_RANKER_FEATURES: List[str] = [
    "norm_sum_attr",
    "norm_sum_rel",
    "norm_sum_base",
    "anchor_share",
    "mean_attr",
    "mean_rel",
    "rms_attr",
    "attr_ratio_to_max",
    "rel_ratio_to_max",
    "rank_by_attr_norm",
    "rank_by_rel_norm",
    "user_als_sim",
    "user_lgcn_sim",
    "user_rubert_sim",
    "cand_log_pos",
    "cand_log_tot",
    "cand_ctr",
    "cand_title_len",
    "cand_content_loglen",
    "user_ctr",
]


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _build_user_history_matrices(
    df_known: pd.DataFrame,
    item_to_cat: np.ndarray,
    n_users: int,
    n_cat: int,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Строит по известной истории:
      - u_pos_csr: бинарная матрица положительных опорных объектов внутри каталога
      - u_seen_csr: бинарная матрица всех просмотренных (0 и 1) объектов каталога
      - user_pos_cnt: число положительных опорных объектов у пользователя
      - user_ctr: сглаженная доля положительных оценок пользователя
    """
    u_all = df_known["user_idx"].to_numpy(dtype=np.int32)
    i_cat = item_to_cat[df_known["item_idx"].to_numpy(dtype=np.int32)]
    r_all = df_known["rating"].to_numpy(dtype=np.int8)

    tot_all_u = np.bincount(u_all, minlength=n_users).astype(np.float32)
    pos_all_u = np.bincount(u_all[r_all == 1], minlength=n_users).astype(np.float32)
    global_u_ctr = float(pos_all_u.sum() / max(1.0, tot_all_u.sum()))
    user_ctr = ((pos_all_u + 10.0 * global_u_ctr) / (tot_all_u + 10.0)).astype(np.float32)

    valid = i_cat >= 0
    u_v = u_all[valid]
    i_v = i_cat[valid]
    r_v = r_all[valid]

    u_seen_csr = sp.csr_matrix(
        (np.ones(len(u_v), dtype=np.float32), (u_v, i_v)),
        shape=(n_users, n_cat),
    )
    u_seen_csr.sum_duplicates()
    u_seen_csr.data[:] = 1.0

    pos_mask = r_v == 1
    u_pos_csr = sp.csr_matrix(
        (np.ones(int(pos_mask.sum()), dtype=np.float32), (u_v[pos_mask], i_v[pos_mask])),
        shape=(n_users, n_cat),
    )
    u_pos_csr.sum_duplicates()
    u_pos_csr.data[:] = 1.0

    user_pos_cnt = np.diff(u_pos_csr.indptr).astype(np.float32)
    return u_pos_csr, u_seen_csr, user_pos_cnt, user_ctr


def _build_targets_dict(
    df_split: pd.DataFrame,
    item_to_cat: np.ndarray,
) -> Tuple[Dict[int, set], np.ndarray, int]:
    """Собирает словарь допустимых целевых объектов (rating=1 и в каталоге) по пользователям."""
    pos = df_split[df_split["rating"] == 1]
    u_arr = pos["user_idx"].to_numpy(dtype=np.int32)
    i_cat = item_to_cat[pos["item_idx"].to_numpy(dtype=np.int32)]
    valid = i_cat >= 0

    targets: Dict[int, set] = {}
    for u, ic in zip(u_arr[valid].tolist(), i_cat[valid].tolist()):
        targets.setdefault(u, set()).add(ic)

    eval_users = np.array(sorted(targets.keys()), dtype=np.int32)
    total_targets = int(valid.sum())
    return targets, eval_users, total_targets


def compute_ranking_metrics(
    recs: Dict[int, List[int]],
    targets: Dict[int, set],
    eval_users: np.ndarray,
    n_cat: int,
    k: int = 10,
) -> Dict[str, float]:
    """
    Считает NDCG@K, Recall@K, HitRate@K и Coverage@K на едином множестве пользователей
    и всех допустимых целевых объектах (включая пропущенные при кандидатогенерации).
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    idcg_cache = np.cumsum(discounts)

    ndcg_sum = 0.0
    recall_sum = 0.0
    hr_sum = 0.0
    recommended_items = set()

    for u in eval_users.tolist():
        t_set = targets[u]
        n_t = len(t_set)
        pred = recs.get(u, [])[:k]
        if not pred:
            continue

        recommended_items.update(pred)
        dcg = 0.0
        hits = 0
        for rank_idx, item in enumerate(pred):
            if item in t_set:
                dcg += discounts[rank_idx]
                hits += 1

        if hits > 0:
            idcg = idcg_cache[min(n_t, k) - 1]
            ndcg_sum += dcg / idcg
            recall_sum += hits / n_t
            hr_sum += 1.0

    n_eval = max(1, len(eval_users))
    return {
        f"ndcg@{k}": round(ndcg_sum / n_eval, 5),
        f"recall@{k}": round(recall_sum / n_eval, 5),
        f"hit_rate@{k}": round(hr_sum / n_eval, 5),
        f"coverage@{k}": round(len(recommended_items) / max(1, n_cat), 5),
        "unique_rec_items": int(len(recommended_items)),
        "eval_users": int(len(eval_users)),
    }


def recommend_popularity_topk(
    u_seen_csr: sp.csr_matrix,
    item_pop: np.ndarray,
    eval_users: np.ndarray,
    k: int = 10,
) -> Dict[int, List[int]]:
    """Бейзлайн по популярности в history: top-K непросмотренных объектов каталога."""
    pop_order = np.argsort(-item_pop, kind="mergesort").tolist()
    recs: Dict[int, List[int]] = {}
    indptr = u_seen_csr.indptr
    indices = u_seen_csr.indices

    for u in eval_users.tolist():
        seen = set(indices[indptr[u] : indptr[u + 1]].tolist())
        top_u = []
        for item in pop_order:
            if item not in seen:
                top_u.append(item)
                if len(top_u) == k:
                    break
        recs[u] = top_u
    return recs


def recommend_i2i_aggregated_topk(
    u_pos_csr: sp.csr_matrix,
    u_seen_csr: sp.csr_matrix,
    i2i_mat: sp.csr_matrix,
    eval_users: np.ndarray,
    k: int = 10,
    batch_size: int = 1000,
) -> Tuple[Dict[int, List[int]], float]:
    """
    Собирает персональные top-K рекомендации из готовой i2i-матрицы весов по известной истории
    (агрегация суммой весов по положительным опорным объектам, исключая просмотренное).
    """
    recs: Dict[int, List[int]] = {}
    full_k_users = 0

    for start in range(0, len(eval_users), batch_size):
        batch_u = eval_users[start : start + batch_size]
        scores = (u_pos_csr[batch_u] @ i2i_mat).toarray()

        seen_sub = u_seen_csr[batch_u].tocoo()
        scores[seen_sub.row, seen_sub.col] = -1.0

        for row_idx, u in enumerate(batch_u.tolist()):
            row_s = scores[row_idx]
            pos_mask = row_s > 0
            n_pos = int(pos_mask.sum())
            if n_pos == 0:
                recs[u] = []
                continue
            if n_pos >= k:
                full_k_users += 1
            if n_pos <= k:
                cands = np.flatnonzero(pos_mask)
                order = np.argsort(-row_s[cands], kind="mergesort")
                recs[u] = cands[order].tolist()
            else:
                part = np.argpartition(-row_s, k)[:k]
                order = np.argsort(-row_s[part], kind="mergesort")
                recs[u] = part[order].tolist()

    full_k_share = round(full_k_users / max(1, len(eval_users)), 5)
    return recs, full_k_share


def _extract_user_candidate_dataset(
    u_pos_csr: sp.csr_matrix,
    u_seen_csr: sp.csr_matrix,
    user_pos_cnt: np.ndarray,
    user_ctr: np.ndarray,
    eval_users: np.ndarray,
    targets: Dict[int, set],
    i2i_mats: Dict[str, sp.csr_matrix],
    item_embs: Dict[str, np.ndarray],
    item_static: Dict[str, np.ndarray],
    pool_size: int = 100,
    batch_size: int = 1000,
    keep_only_pos_groups: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Для каждого пользователя собирает пул до pool_size непросмотренных кандидатов
    из отфильтрованных i2i-списков (по sum_attr) и строит матрицу признаков (user, cand)
    для финального GBDT-ранжировщика.
    """
    m_attr = i2i_mats["attr"]
    m_attr2 = i2i_mats["attr2"]
    m_rel = i2i_mats["rel"]
    m_base = i2i_mats["base"]
    m_ones = i2i_mats["ones"]

    als_emb = item_embs["als"]
    lgcn_emb = item_embs["lgcn"]
    rubert_emb = item_embs["rubert"]

    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    u_chunks: List[np.ndarray] = []
    c_chunks: List[np.ndarray] = []
    group_sizes: List[int] = []
    group_users: List[int] = []

    pool_recall_sum = 0.0
    n_total_eval = len(eval_users)

    for start in range(0, n_total_eval, batch_size):
        batch_u = eval_users[start : start + batch_size]
        u_pos_b = u_pos_csr[batch_u]

        s_attr = (u_pos_b @ m_attr).toarray()
        s_attr2 = (u_pos_b @ m_attr2).toarray()
        s_rel = (u_pos_b @ m_rel).toarray()
        s_base = (u_pos_b @ m_base).toarray()
        s_cnt = (u_pos_b @ m_ones).toarray()

        seen_sub = u_seen_csr[batch_u].tocoo()
        s_attr[seen_sub.row, seen_sub.col] = -1.0

        u_als = _l2_normalize_rows(u_pos_b @ als_emb)
        u_lgcn = _l2_normalize_rows(u_pos_b @ lgcn_emb)
        u_rubert = _l2_normalize_rows(u_pos_b @ rubert_emb)

        for row_idx, u in enumerate(batch_u.tolist()):
            row_attr = s_attr[row_idx]
            pos_mask = row_attr > 0
            n_pos = int(pos_mask.sum())
            if n_pos == 0:
                continue

            if n_pos <= pool_size:
                cands = np.flatnonzero(pos_mask)
                order = np.argsort(-row_attr[cands], kind="mergesort")
                cands = cands[order]
            else:
                part = np.argpartition(-row_attr, pool_size)[:pool_size]
                order = np.argsort(-row_attr[part], kind="mergesort")
                cands = part[order]

            t_set = targets[u]
            y_u = np.fromiter((1 if int(c) in t_set else 0 for c in cands), dtype=np.int8, count=len(cands))
            n_hits_pool = int(y_u.sum())
            pool_recall_sum += n_hits_pool / len(t_set)

            if keep_only_pos_groups and (n_hits_pool == 0 or n_hits_pool == len(cands)):
                continue

            v_attr = row_attr[cands].astype(np.float32)
            v_attr2 = s_attr2[row_idx, cands].astype(np.float32)
            v_rel = s_rel[row_idx, cands].astype(np.float32)
            v_base = s_base[row_idx, cands].astype(np.float32)
            v_cnt = np.maximum(s_cnt[row_idx, cands].astype(np.float32), 1.0)

            u_p = max(float(user_pos_cnt[u]), 1.0)
            max_a = max(float(v_attr.max()), 1e-6)
            max_r = max(float(v_rel.max()), 1e-6)

            n_c = len(cands)
            rank_attr = (np.arange(1, n_c + 1, dtype=np.float32)) / float(pool_size)
            rel_ord = np.argsort(-v_rel, kind="mergesort")
            rank_rel = np.empty(n_c, dtype=np.float32)
            rank_rel[rel_ord] = np.arange(1, n_c + 1, dtype=np.float32) / float(pool_size)

            sim_als = (als_emb[cands] @ u_als[row_idx]).astype(np.float32)
            sim_lgcn = (lgcn_emb[cands] @ u_lgcn[row_idx]).astype(np.float32)
            sim_rubert = (rubert_emb[cands] @ u_rubert[row_idx]).astype(np.float32)

            feats = np.column_stack(
                [
                    v_attr / u_p,
                    v_rel / u_p,
                    v_base / u_p,
                    v_cnt / u_p,
                    v_attr / v_cnt,
                    v_rel / v_cnt,
                    np.sqrt(np.maximum(v_attr2 / v_cnt, 0.0)),
                    v_attr / max_a,
                    v_rel / max_r,
                    rank_attr,
                    rank_rel,
                    sim_als,
                    sim_lgcn,
                    sim_rubert,
                    item_static["log_pos"][cands],
                    item_static["log_tot"][cands],
                    item_static["ctr"][cands],
                    item_static["title_len"][cands],
                    item_static["content_loglen"][cands],
                    np.full(n_c, user_ctr[u], dtype=np.float32),
                ]
            ).astype(np.float32)

            X_chunks.append(feats)
            y_chunks.append(y_u)
            u_chunks.append(np.full(n_c, u, dtype=np.int32))
            c_chunks.append(cands.astype(np.int32))
            group_sizes.append(n_c)
            group_users.append(u)

    return {
        "X": np.vstack(X_chunks) if X_chunks else np.empty((0, len(USER_RANKER_FEATURES)), dtype=np.float32),
        "y": np.concatenate(y_chunks) if y_chunks else np.empty(0, dtype=np.int8),
        "users": np.concatenate(u_chunks) if u_chunks else np.empty(0, dtype=np.int32),
        "cands": np.concatenate(c_chunks) if c_chunks else np.empty(0, dtype=np.int32),
        "group_sizes": np.array(group_sizes, dtype=np.int32),
        "group_users": np.array(group_users, dtype=np.int32),
        "pool_recall": round(pool_recall_sum / max(1, n_total_eval), 5),
    }


def _scores_to_topk_dict(
    cands: np.ndarray,
    scores: np.ndarray,
    group_sizes: np.ndarray,
    group_users: np.ndarray,
    k: int = 10,
) -> Dict[int, List[int]]:
    """Преобразует плоский массив скоров по группам пользователей в словарь {user_idx: top_K_cands}."""
    recs: Dict[int, List[int]] = {}
    offset = 0
    for u, gs in zip(group_users.tolist(), group_sizes.tolist()):
        end = offset + gs
        c_u = cands[offset:end]
        s_u = scores[offset:end]
        top_n = min(gs, k)
        order = np.argsort(-s_u, kind="mergesort")[:top_n]
        recs[u] = c_u[order].tolist()
        offset = end
    return recs


def run_final_evaluation(
    cfg: RankingConfig = RankingConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Выполняет финальное ранжирование пользовательских кандидатов из готовых i2i-списков
    и рассчитывает итоговую сравнительную таблицу метрик (NDCG@10, Recall@10) на testRatings.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    stats_path = proc_dir / "final_eval_stats.json"

    if stats_path.exists() and not force:
        print(f"Найдены готовые итоговые метрики в {stats_path}. Используйте force=True для пересчёта.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_all = time.time()
    data = load_processed_data(hw2_path)
    df_users = data["users"]
    df_items = data["items"]
    df_history = data["history"]
    df_attr_train = data["attr_train"]
    df_val = data["val"]
    df_test = data["test"]

    cat_item_ids = np.load(proc_dir / "catalog_item_ids.npy")
    n_cat = len(cat_item_ids)
    n_users = int(df_users["user_idx"].max()) + 1
    item_to_cat = np.full(len(df_items), -1, dtype=np.int32)
    item_to_cat[cat_item_ids] = np.arange(n_cat, dtype=np.int32)

    df_catalog = df_items.set_index("item_idx").loc[cat_item_ids].reset_index()
    pos_cnt = df_catalog["history_pos"].to_numpy(dtype=np.float32)
    tot_cnt = df_catalog["history_total"].to_numpy(dtype=np.float32)
    global_ctr = float(pos_cnt.sum() / max(1.0, tot_cnt.sum()))

    item_static = {
        "pop": pos_cnt,
        "log_pos": np.log1p(pos_cnt).astype(np.float32),
        "log_tot": np.log1p(tot_cnt).astype(np.float32),
        "ctr": ((pos_cnt + 20.0 * global_ctr) / (tot_cnt + 20.0)).astype(np.float32),
        "title_len": df_catalog["title"].fillna("").str.len().to_numpy(dtype=np.float32),
        "content_loglen": np.log1p(df_catalog["content"].fillna("").str.len().to_numpy(dtype=np.float32)),
    }
    item_embs = {
        "als": np.load(proc_dir / "als_item_emb.npy").astype(np.float32),
        "lgcn": np.load(proc_dir / "lgcn_item_emb.npy").astype(np.float32),
        "rubert": np.load(proc_dir / "rubert_item_emb.npy").astype(np.float32),
    }

    df_rel_all = pd.read_parquet(proc_dir / "pair_relevance.parquet")
    df_scored = pd.read_parquet(proc_dir / "scored_pairs.parquet")

    i2i_unfiltered_rel = sp.csr_matrix(
        (
            df_rel_all["rel_score"].to_numpy(dtype=np.float32),
            (df_rel_all["anchor_cat"].to_numpy(dtype=np.int32), df_rel_all["cand_cat"].to_numpy(dtype=np.int32)),
        ),
        shape=(n_cat, n_cat),
    )

    f_anc = df_scored["anchor_cat"].to_numpy(dtype=np.int32)
    f_cnd = df_scored["cand_cat"].to_numpy(dtype=np.int32)
    f_rel = df_scored["rel_score"].to_numpy(dtype=np.float32)
    f_attr = df_scored["attr_score"].to_numpy(dtype=np.float32)
    f_base = df_scored["base_weight"].to_numpy(dtype=np.float32)

    i2i_mats = {
        "rel": sp.csr_matrix((f_rel, (f_anc, f_cnd)), shape=(n_cat, n_cat)),
        "attr": sp.csr_matrix((f_attr, (f_anc, f_cnd)), shape=(n_cat, n_cat)),
        "attr2": sp.csr_matrix((f_attr * f_attr, (f_anc, f_cnd)), shape=(n_cat, n_cat)),
        "base": sp.csr_matrix((f_base, (f_anc, f_cnd)), shape=(n_cat, n_cat)),
        "ones": sp.csr_matrix((np.ones(len(f_anc), dtype=np.float32), (f_anc, f_cnd)), shape=(n_cat, n_cat)),
    }

    print("[1/4] Подготовка тестового протокола (единое множество пользователей и допустимых целей)...")
    test_targets, test_eval_users, total_test_targets = _build_targets_dict(df_test, item_to_cat)
    df_train_all = pd.concat([df_history, df_attr_train, df_val], ignore_index=True)
    u_pos_test, u_seen_test, u_pos_cnt_test, u_ctr_test = _build_user_history_matrices(
        df_train_all, item_to_cat, n_users, n_cat
    )
    print(
        f"    Тестовых пользователей: {len(test_eval_users):,} | "
        f"допустимых целевых объектов (rating=1 в каталоге): {total_test_targets:,}"
    )

    print("[2/4] Оценка Popularity и персональных i2i-списков на testRatings...")
    recs_pop = recommend_popularity_topk(u_seen_test, item_static["pop"], test_eval_users, k=cfg.top_k_eval)
    m_pop = compute_ranking_metrics(recs_pop, test_targets, test_eval_users, n_cat, k=cfg.top_k_eval)

    recs_unfilt_rel, _ = recommend_i2i_aggregated_topk(
        u_pos_test, u_seen_test, i2i_unfiltered_rel, test_eval_users, k=cfg.top_k_eval, batch_size=cfg.batch_size
    )
    m_unfilt_rel = compute_ranking_metrics(recs_unfilt_rel, test_targets, test_eval_users, n_cat, k=cfg.top_k_eval)

    recs_filt_rel, share_rel = recommend_i2i_aggregated_topk(
        u_pos_test, u_seen_test, i2i_mats["rel"], test_eval_users, k=cfg.top_k_eval, batch_size=cfg.batch_size
    )
    m_filt_rel = compute_ranking_metrics(recs_filt_rel, test_targets, test_eval_users, n_cat, k=cfg.top_k_eval)

    recs_filt_attr, share_attr = recommend_i2i_aggregated_topk(
        u_pos_test, u_seen_test, i2i_mats["attr"], test_eval_users, k=cfg.top_k_eval, batch_size=cfg.batch_size
    )
    m_filt_attr = compute_ranking_metrics(recs_filt_attr, test_targets, test_eval_users, n_cat, k=cfg.top_k_eval)

    print(f"[3/4] Обучение финального пользовательского LGBMRanker на пуле Top-{cfg.user_cand_pool_size} кандидатов...")
    t_rk = time.time()

    tr_targets, tr_users, _ = _build_targets_dict(df_attr_train, item_to_cat)
    u_pos_tr, u_seen_tr, u_pos_cnt_tr, u_ctr_tr = _build_user_history_matrices(
        df_history, item_to_cat, n_users, n_cat
    )
    ds_tr = _extract_user_candidate_dataset(
        u_pos_tr, u_seen_tr, u_pos_cnt_tr, u_ctr_tr, tr_users, tr_targets,
        i2i_mats, item_embs, item_static,
        pool_size=cfg.user_cand_pool_size, batch_size=cfg.batch_size, keep_only_pos_groups=True,
    )

    va_targets, va_users, _ = _build_targets_dict(df_val, item_to_cat)
    df_hist_attr = pd.concat([df_history, df_attr_train], ignore_index=True)
    u_pos_va, u_seen_va, u_pos_cnt_va, u_ctr_va = _build_user_history_matrices(
        df_hist_attr, item_to_cat, n_users, n_cat
    )
    ds_va = _extract_user_candidate_dataset(
        u_pos_va, u_seen_va, u_pos_cnt_va, u_ctr_va, va_users, va_targets,
        i2i_mats, item_embs, item_static,
        pool_size=cfg.user_cand_pool_size, batch_size=cfg.batch_size, keep_only_pos_groups=True,
    )

    ds_te = _extract_user_candidate_dataset(
        u_pos_test, u_seen_test, u_pos_cnt_test, u_ctr_test, test_eval_users, test_targets,
        i2i_mats, item_embs, item_static,
        pool_size=cfg.user_cand_pool_size, batch_size=cfg.batch_size, keep_only_pos_groups=False,
    )

    print(
        f"    User-ranker train: {len(ds_tr['group_sizes']):,} пользователей ({len(ds_tr['y']):,} пар) | "
        f"val: {len(ds_va['group_sizes']):,} пользователей ({len(ds_va['y']):,} пар) | "
        f"test Pool Recall@{cfg.user_cand_pool_size}={ds_te['pool_recall']:.4f}"
    )

    user_ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[cfg.top_k_eval],
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.colsample_bytree,
        random_state=cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )
    user_ranker.fit(
        ds_tr["X"],
        ds_tr["y"],
        group=ds_tr["group_sizes"],
        eval_set=[(ds_va["X"], ds_va["y"])],
        eval_group=[ds_va["group_sizes"]],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    te_scores = user_ranker.predict(ds_te["X"]).astype(np.float32)
    recs_gbdt = _scores_to_topk_dict(
        ds_te["cands"], te_scores, ds_te["group_sizes"], ds_te["group_users"], k=cfg.top_k_eval
    )
    m_gbdt = compute_ranking_metrics(recs_gbdt, test_targets, test_eval_users, n_cat, k=cfg.top_k_eval)
    print(f"    Финальный LGBMRanker готов за {time.time() - t_rk:.1f}s (best_iter={user_ranker.best_iteration_})")

    print("\n[4/4] Итоговая таблица на testRatings (NDCG@10 и Recall@10 по всем допустимым целям):")
    benchmark_rows = [
        {"method": "Популярность (Popularity)", **m_pop},
        {"method": "i2i (до фильтра, сортировка по релевантности)", **m_unfilt_rel},
        {"method": "i2i (после фильтра, сортировка по релевантности)", **m_filt_rel},
        {"method": "i2i (после фильтра, сортировка по аттрактивности)", **m_filt_attr},
        {"method": "i2i (после фильтра) + финальный GBDT-ранжировщик (LightGBM)", **m_gbdt},
    ]
    for r in benchmark_rows:
        print(
            f"  {r['method']:62s} | NDCG@10={r['ndcg@10']:.4f} | "
            f"Recall@10={r['recall@10']:.4f} | HR@10={r['hit_rate@10']:.4f} | Cov@10={r['coverage@10']:.4f}"
        )

    fi_df = (
        pd.DataFrame(
            {
                "feature": USER_RANKER_FEATURES,
                "gain_importance": user_ranker.booster_.feature_importance(importance_type="gain"),
            }
        )
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )

    cat_titles = df_catalog["title"].fillna("").tolist()
    examples = []
    for u in test_eval_users.tolist():
        t_set = test_targets[u]
        if not (5 <= len(t_set) <= 15):
            continue
        r_rel = recs_filt_rel.get(u, [])
        r_att = recs_filt_attr.get(u, [])
        r_gbd = recs_gbdt.get(u, [])
        h_rel = sum(1 for c in r_rel if c in t_set)
        h_att = sum(1 for c in r_att if c in t_set)
        h_gbd = sum(1 for c in r_gbd if c in t_set)
        if h_gbd >= h_att > h_rel and h_gbd >= 3:
            u_hist_cands = u_pos_test[u].indices.tolist()[:5]
            examples.append(
                {
                    "user_idx": int(u),
                    "n_test_targets": len(t_set),
                    "hits_rel": h_rel,
                    "hits_attr": h_att,
                    "hits_gbdt": h_gbd,
                    "sample_history_titles": [cat_titles[c] for c in u_hist_cands],
                    "top5_rel": [{"title": cat_titles[c], "hit": int(c in t_set)} for c in r_rel[:5]],
                    "top5_attr": [{"title": cat_titles[c], "hit": int(c in t_set)} for c in r_att[:5]],
                    "top5_gbdt": [{"title": cat_titles[c], "hit": int(c in t_set)} for c in r_gbd[:5]],
                }
            )
            if len(examples) >= 3:
                break

    stats = {
        "config": asdict(cfg),
        "test_protocol": {
            "eval_users": int(len(test_eval_users)),
            "eligible_test_targets": int(total_test_targets),
            "full_top10_user_share_rel": share_rel,
            "full_top10_user_share_attr": share_attr,
            f"test_pool_recall_at_{cfg.user_cand_pool_size}": ds_te["pool_recall"],
        },
        "user_ranker_info": {
            "train_users": int(len(ds_tr["group_sizes"])),
            "train_rows": int(len(ds_tr["y"])),
            "val_users": int(len(ds_va["group_sizes"])),
            "val_rows": int(len(ds_va["y"])),
            "best_iteration": int(user_ranker.best_iteration_),
            "top_features": fi_df.head(15).to_dict(orient="records"),
        },
        "benchmark_table": benchmark_rows,
        "user_examples": examples,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Итоговая оценка завершена за {stats['elapsed_sec']}s -> {stats_path}")
    return stats


if __name__ == "__main__":
    summary = run_final_evaluation(force=True)
    print("\n=== Top-10 признаков финального пользовательского LGBMRanker ===")
    for r in summary["user_ranker_info"]["top_features"][:10]:
        print(f"  {r['feature']:22s} | gain={r['gain_importance']:10.1f}")
