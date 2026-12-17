from __future__ import annotations

import json
import sys
import time
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_HW2_ROOT = Path(__file__).resolve().parents[1]
if str(_HW2_ROOT) not in sys.path:
    sys.path.insert(0, str(_HW2_ROOT))

from models.data_utils import load_processed_data, resolve_hw2_dir


@dataclass
class AttractivenessConfig:
    seed: int = 42
    clf_n_estimators: int = 400
    clf_learning_rate: float = 0.05
    clf_num_leaves: int = 63
    clf_min_child_samples: int = 100
    ranker_n_estimators: int = 400
    ranker_learning_rate: float = 0.05
    ranker_num_leaves: int = 63
    ranker_min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 30
    eval_k: int = 10


ATTRACTIVENESS_FEATURES: List[str] = [
    "rel_score",
    "als_cos",
    "lgcn_cos",
    "als_rr",
    "lgcn_rr",
    "tfidf_rr",
    "from_als",
    "from_lgcn",
    "from_tfidf",
    "n_sources",
    "cooc_log",
    "cooc_jaccard",
    "cooc_cosine",
    "cooc_ppmi",
    "cond_c_given_a",
    "cond_a_given_c",
    "tfidf_cos",
    "rubert_cos",
    "title_jaccard",
    "anchor_log_pos",
    "cand_log_pos",
    "cand_log_tot",
    "log_pos_diff",
    "anchor_ctr",
    "cand_ctr",
    "ctr_diff",
    "anchor_title_len",
    "cand_title_len",
    "anchor_content_loglen",
    "cand_content_loglen",
]


def _build_user_anchor_lists(
    df_history: pd.DataFrame,
    item_to_cat: np.ndarray,
    n_users: int,
) -> List[List[int]]:
    """Для каждого пользователя возвращает список положительных опорных объектов из history (в каталоге)."""
    h_pos = df_history[df_history["rating"] == 1]
    u_arr = h_pos["user_idx"].to_numpy(dtype=np.int32)
    i_cat = item_to_cat[h_pos["item_idx"].to_numpy(dtype=np.int32)]
    mask = i_cat >= 0
    u_arr = u_arr[mask]
    i_cat = i_cat[mask]

    order = np.lexsort((i_cat, u_arr))
    u_arr = u_arr[order]
    i_cat = i_cat[order]

    user_anchors: List[List[int]] = [[] for _ in range(n_users)]
    if len(u_arr) == 0:
        return user_anchors

    u_list = u_arr.tolist()
    i_list = i_cat.tolist()
    prev_u = -1
    prev_i = -1
    for u, ic in zip(u_list, i_list):
        if u != prev_u or ic != prev_i:
            user_anchors[u].append(ic)
            prev_u = u
            prev_i = ic
    return user_anchors


def _build_user_rating_maps(
    df_split: pd.DataFrame,
    item_to_cat: np.ndarray,
    n_users: int,
) -> List[Dict[int, int]]:
    """Для каждого пользователя строит словарь {cand_cat: rating (0/1)} по сплиту (attr_train или val)."""
    u_arr = df_split["user_idx"].to_numpy(dtype=np.int32)
    i_cat = item_to_cat[df_split["item_idx"].to_numpy(dtype=np.int32)]
    r_arr = df_split["rating"].to_numpy(dtype=np.int8)

    mask = i_cat >= 0
    maps: List[Dict[int, int]] = [{} for _ in range(n_users)]
    for u, ic, r in zip(u_arr[mask].tolist(), i_cat[mask].tolist(), r_arr[mask].tolist()):
        maps[u][ic] = r
    return maps


def _build_anchor_candidate_index(
    df_filtered: pd.DataFrame,
    n_cat: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Индексирует отфильтрованные i2i-списки: anchor_cat -> (список cand_cat, список row_idx)."""
    anc_list = df_filtered["anchor_cat"].to_numpy(dtype=np.int32).tolist()
    cand_list = df_filtered["cand_cat"].to_numpy(dtype=np.int32).tolist()

    anchor_cands: List[List[int]] = [[] for _ in range(n_cat)]
    anchor_rows: List[List[int]] = [[] for _ in range(n_cat)]
    for row_idx, (a, c) in enumerate(zip(anc_list, cand_list)):
        anchor_cands[a].append(c)
        anchor_rows[a].append(row_idx)
    return anchor_cands, anchor_rows


def build_group_interactions(
    user_anchors: List[List[int]],
    user_rating_maps: List[Dict[int, int]],
    anchor_cands: List[List[int]],
    anchor_rows: List[List[int]],
) -> Dict[str, np.ndarray]:
    """
    Собирает все отложенные оценки (0/1) для отфильтрованных i2i-кандидатов,
    сгруппированные подряд по парам (user_idx, anchor_cat).
    """
    pair_indices = array("i")
    labels = array("b")
    group_sizes = array("i")
    group_users = array("i")
    group_anchors = array("i")
    group_pos_counts = array("i")

    for u, rmap in enumerate(user_rating_maps):
        if not rmap:
            continue
        anchors = user_anchors[u]
        if not anchors:
            continue
        rmap_get = rmap.get
        for a in anchors:
            cands = anchor_cands[a]
            if not cands:
                continue
            rows = anchor_rows[a]
            g_size = 0
            g_pos = 0
            for c, ridx in zip(cands, rows):
                rating = rmap_get(c)
                if rating is not None:
                    pair_indices.append(ridx)
                    labels.append(rating)
                    g_size += 1
                    g_pos += rating
            if g_size > 0:
                group_sizes.append(g_size)
                group_users.append(u)
                group_anchors.append(a)
                group_pos_counts.append(g_pos)

    return {
        "pair_idx": np.frombuffer(pair_indices, dtype=np.int32).copy(),
        "label": np.frombuffer(labels, dtype=np.int8).copy(),
        "group_sizes": np.frombuffer(group_sizes, dtype=np.int32).copy(),
        "group_users": np.frombuffer(group_users, dtype=np.int32).copy(),
        "group_anchors": np.frombuffer(group_anchors, dtype=np.int32).copy(),
        "group_pos_counts": np.frombuffer(group_pos_counts, dtype=np.int32).copy(),
    }


def _filter_nontrivial_groups(
    data: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Оставляет только группы (user, anchor), где есть хотя бы один 1 и хотя бы один 0."""
    gs = data["group_sizes"]
    gp = data["group_pos_counts"]
    keep_g = (gp > 0) & (gp < gs)

    row_mask = np.repeat(keep_g, gs)
    return (
        data["pair_idx"][row_mask],
        data["label"][row_mask],
        gs[keep_g],
    )


def evaluate_per_anchor_ndcg(
    data: Dict[str, np.ndarray],
    pair_scores: np.ndarray,
    k: int = 10,
) -> Dict[str, float]:
    """
    Считает NDCG@K внутри групп 'пользователь — опорный объект' на отложенных оценках val.
    Возвращает метрику по:
      - nontrivial_groups: группы с >=1 позитивом и >=1 негативом (порядок реально влияет на NDCG)
      - all_pos_groups_ge2: все группы с >=1 позитивом и >=2 оценёнными объектами
      - roc_auc и pr_auc на всех оценённых примерах val
    """
    scores_all = pair_scores[data["pair_idx"]]
    labels_all = data["label"]
    gs = data["group_sizes"]
    gp = data["group_pos_counts"]

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    max_g = int(gs.max()) if len(gs) > 0 else 1
    idcg_table = np.zeros(max_g + 1, dtype=np.float64)
    for n_pos in range(1, max_g + 1):
        idcg_table[n_pos] = discounts[: min(n_pos, k)].sum()

    nontrivial_sum = 0.0
    nontrivial_cnt = 0
    ge2_sum = 0.0
    ge2_cnt = 0

    offset = 0
    for g_size, g_pos in zip(gs.tolist(), gp.tolist()):
        end = offset + g_size
        if g_pos > 0 and g_size >= 2:
            if g_pos == g_size:
                ndcg = 1.0
            else:
                s_g = scores_all[offset:end]
                y_g = labels_all[offset:end]
                top_len = min(g_size, k)
                order = np.argsort(-s_g, kind="mergesort")[:top_len]
                dcg = float((y_g[order] * discounts[:top_len]).sum())
                ndcg = dcg / idcg_table[g_pos]
                nontrivial_sum += ndcg
                nontrivial_cnt += 1
            ge2_sum += ndcg
            ge2_cnt += 1
        offset = end

    return {
        f"ndcg@{k}_nontrivial": round(nontrivial_sum / max(1, nontrivial_cnt), 5),
        "n_nontrivial_groups": int(nontrivial_cnt),
        f"ndcg@{k}_all_pos_ge2": round(ge2_sum / max(1, ge2_cnt), 5),
        "n_all_pos_ge2_groups": int(ge2_cnt),
        "val_roc_auc": round(float(roc_auc_score(labels_all, scores_all)), 5),
        "val_pr_auc": round(float(average_precision_score(labels_all, scores_all)), 5),
    }


def run_attractiveness_pipeline(
    cfg: AttractivenessConfig = AttractivenessConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Обучает модели аттрактивности (LGBMClassifier и LGBMRanker LambdaRank) на оценках
    attr_train, сравнивает порядок по релевантности vs аттрактивности на val (NDCG@10
    внутри групп 'пользователь — опорный объект') и сохраняет ранжированные i2i-списки.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    stats_path = proc_dir / "attractiveness_stats.json"
    out_pairs_path = proc_dir / "scored_pairs.parquet"

    if stats_path.exists() and out_pairs_path.exists() and not force:
        print(f"Найдены готовые скоры аттрактивности в {proc_dir}. Используйте force=True для пересборки.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_all = time.time()
    data = load_processed_data(hw2_path)
    df_users = data["users"]
    df_items = data["items"]
    df_history = data["history"]
    df_attr_train = data["attr_train"]
    df_val = data["val"]

    df_filt = pd.read_parquet(proc_dir / "filtered_pairs.parquet")
    cat_item_ids = np.load(proc_dir / "catalog_item_ids.npy")
    n_cat = len(cat_item_ids)
    n_users = int(df_users["user_idx"].max()) + 1

    item_to_cat = np.full(len(df_items), -1, dtype=np.int32)
    item_to_cat[cat_item_ids] = np.arange(n_cat, dtype=np.int32)

    print("[1/4] Сборка примеров (user, anchor, cand) по отфильтрованным i2i-спискам...")
    t0 = time.time()
    user_anchors = _build_user_anchor_lists(df_history, item_to_cat, n_users)
    attr_maps = _build_user_rating_maps(df_attr_train, item_to_cat, n_users)
    val_maps = _build_user_rating_maps(df_val, item_to_cat, n_users)
    anchor_cands, anchor_rows = _build_anchor_candidate_index(df_filt, n_cat)

    tr_data = build_group_interactions(user_anchors, attr_maps, anchor_cands, anchor_rows)
    va_data = build_group_interactions(user_anchors, val_maps, anchor_cands, anchor_rows)

    print(
        f"    attr_train: {len(tr_data['label']):,} примеров "
        f"(pos={int(tr_data['label'].sum()):,}, {100*tr_data['label'].mean():.2f}%) "
        f"в {len(tr_data['group_sizes']):,} группах"
    )
    print(
        f"    val:        {len(va_data['label']):,} примеров "
        f"(pos={int(va_data['label'].sum()):,}, {100*va_data['label'].mean():.2f}%) "
        f"в {len(va_data['group_sizes']):,} группах ({time.time() - t0:.1f}s)"
    )

    pair_X = df_filt[ATTRACTIVENESS_FEATURES].to_numpy(dtype=np.float32)

    print("[2/4] Обучение LGBMClassifier (binary logloss) на attr_train...")
    t1 = time.time()
    X_tr_clf = pair_X[tr_data["pair_idx"]]
    y_tr_clf = tr_data["label"]
    X_va_clf = pair_X[va_data["pair_idx"]]
    y_va_clf = va_data["label"]

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=cfg.clf_n_estimators,
        learning_rate=cfg.clf_learning_rate,
        num_leaves=cfg.clf_num_leaves,
        min_child_samples=cfg.clf_min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.colsample_bytree,
        random_state=cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        X_tr_clf,
        y_tr_clf,
        eval_set=[(X_va_clf, y_va_clf)],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    attr_score_clf = clf.predict_proba(pair_X)[:, 1].astype(np.float32)
    print(f"    LGBMClassifier готов: best_iter={clf.best_iteration_} ({time.time() - t1:.1f}s)")

    print("[3/4] Обучение LGBMRanker (LambdaRank) на нетривиальных группах attr_train...")
    t2 = time.time()
    tr_rk_pidx, tr_rk_y, tr_rk_groups = _filter_nontrivial_groups(tr_data)
    va_rk_pidx, va_rk_y, va_rk_groups = _filter_nontrivial_groups(va_data)
    print(
        f"    Нетривиальных групп для LambdaRank: "
        f"train={len(tr_rk_groups):,} ({len(tr_rk_y):,} строк), "
        f"val={len(va_rk_groups):,} ({len(va_rk_y):,} строк)"
    )

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[cfg.eval_k],
        n_estimators=cfg.ranker_n_estimators,
        learning_rate=cfg.ranker_learning_rate,
        num_leaves=cfg.ranker_num_leaves,
        min_child_samples=cfg.ranker_min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.colsample_bytree,
        random_state=cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        pair_X[tr_rk_pidx],
        tr_rk_y,
        group=tr_rk_groups,
        eval_set=[(pair_X[va_rk_pidx], va_rk_y)],
        eval_group=[va_rk_groups],
        eval_at=[cfg.eval_k],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    attr_score_ranker = ranker.predict(pair_X).astype(np.float32)
    print(f"    LGBMRanker готов: best_iter={ranker.best_iteration_} ({time.time() - t2:.1f}s)")

    print("[4/4] Оценка NDCG@10 внутри групп 'пользователь — опорный объект' на val...")
    rel_scores = df_filt["rel_score"].to_numpy(dtype=np.float32)
    pop_scores = df_filt["cand_log_pos"].to_numpy(dtype=np.float32)

    m_rel = evaluate_per_anchor_ndcg(va_data, rel_scores, k=cfg.eval_k)
    m_pop = evaluate_per_anchor_ndcg(va_data, pop_scores, k=cfg.eval_k)
    m_clf = evaluate_per_anchor_ndcg(va_data, attr_score_clf, k=cfg.eval_k)
    m_rnk = evaluate_per_anchor_ndcg(va_data, attr_score_ranker, k=cfg.eval_k)

    for name, m in [
        ("Релевантность (rel_score)", m_rel),
        ("Популярность кандидата", m_pop),
        ("Аттрактивность (LGBMClassifier)", m_clf),
        ("Аттрактивность (LGBMRanker)", m_rnk),
    ]:
        print(
            f"  {name:34s} | NDCG@10 (nontrivial)={m['ndcg@10_nontrivial']:.4f} | "
            f"NDCG@10 (all>=2)={m['ndcg@10_all_pos_ge2']:.4f} | "
            f"ROC-AUC={m['val_roc_auc']:.4f} | PR-AUC={m['val_pr_auc']:.4f}"
        )

    if m_rnk[f"ndcg@{cfg.eval_k}_nontrivial"] > m_clf[f"ndcg@{cfg.eval_k}_nontrivial"] + 0.005:
        selected_model = "lgbm_ranker"
        primary_attr_score = (1.0 / (1.0 + np.exp(-np.clip(attr_score_ranker, -20.0, 20.0)))).astype(np.float32)
        chosen_booster = ranker.booster_
    else:
        selected_model = "lgbm_classifier"
        primary_attr_score = attr_score_clf
        chosen_booster = clf.booster_

    fi_df = (
        pd.DataFrame(
            {
                "feature": ATTRACTIVENESS_FEATURES,
                "gain_importance": chosen_booster.feature_importance(importance_type="gain"),
            }
        )
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )

    df_out = pd.DataFrame(
        {
            "anchor_idx": df_filt["anchor_idx"].to_numpy(dtype=np.int32),
            "cand_idx": df_filt["cand_idx"].to_numpy(dtype=np.int32),
            "anchor_cat": df_filt["anchor_cat"].to_numpy(dtype=np.int32),
            "cand_cat": df_filt["cand_cat"].to_numpy(dtype=np.int32),
            "rel_label": df_filt["rel_label"].to_numpy(dtype=np.int8),
            "rel_score": rel_scores,
            "base_weight": df_filt["base_weight"].to_numpy(dtype=np.float32),
            "attr_score_clf": attr_score_clf,
            "attr_score_ranker": attr_score_ranker,
            "attr_score": primary_attr_score,
        }
    )
    df_out.to_parquet(out_pairs_path, index=False)

    stats = {
        "config": asdict(cfg),
        "dataset_sizes": {
            "attr_train_rows": int(len(tr_data["label"])),
            "attr_train_pos": int(tr_data["label"].sum()),
            "attr_train_pos_rate": round(float(tr_data["label"].mean()), 5),
            "attr_train_groups": int(len(tr_data["group_sizes"])),
            "attr_train_nontrivial_groups": int(len(tr_rk_groups)),
            "val_rows": int(len(va_data["label"])),
            "val_pos": int(va_data["label"].sum()),
            "val_pos_rate": round(float(va_data["label"].mean()), 5),
            "val_groups": int(len(va_data["group_sizes"])),
            "val_nontrivial_groups": int(len(va_rk_groups)),
        },
        "best_iterations": {
            "lgbm_classifier": int(clf.best_iteration_),
            "lgbm_ranker": int(ranker.best_iteration_),
        },
        "val_metrics": {
            "relevance_order": m_rel,
            "popularity_order": m_pop,
            "attractiveness_lgbm_classifier": m_clf,
            "attractiveness_lgbm_ranker": m_rnk,
        },
        "selected_model": selected_model,
        "top_features": fi_df.head(15).to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Done] Выбрана модель: {selected_model} | "
        f"Сохранено {len(df_out):,} пар -> {out_pairs_path} за {stats['elapsed_sec']}s."
    )
    return stats


if __name__ == "__main__":
    summary = run_attractiveness_pipeline(force=True)
    print("\n=== Top-10 признаков модели аттрактивности ===")
    for r in summary["top_features"][:10]:
        print(f"  {r['feature']:22s} | gain={r['gain_importance']:10.1f}")
