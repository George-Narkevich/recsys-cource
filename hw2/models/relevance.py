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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

_HW2_ROOT = Path(__file__).resolve().parents[1]
if str(_HW2_ROOT) not in sys.path:
    sys.path.insert(0, str(_HW2_ROOT))

from models.data_utils import load_processed_data, resolve_hw2_dir


@dataclass
class RelevanceConfig:
    seed: int = 42
    n_folds: int = 5
    rubert_pos_thr: float = 0.67
    tfidf_pos_thr: float = 0.040
    tfidf_strong_thr: float = 0.085
    rubert_strong_thr: float = 0.74
    tfidf_min_for_strong_rubert: float = 0.025
    title_jacc_thr: float = 0.08
    rubert_min_for_title: float = 0.64
    n_estimators: int = 250
    learning_rate: float = 0.08
    num_leaves: int = 63
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    # Оценка фильтра
    eval_m_primary: int = 100
    eval_m_secondary: int = 200
    filter_threshold: float = 0.35
    threshold_grid: Tuple[float, ...] = (0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)


RELEVANCE_FEATURES: List[str] = [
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


def build_auto_relevance_labels(df_pairs: pd.DataFrame, cfg: RelevanceConfig) -> np.ndarray:
    """
    Автоматическая разметка релевантности пар 'объект — кандидат' на основе
    лексического сходства (TF-IDF, Jaccard заголовков) и близости эмбеддингов rubert-tiny2.
    """
    rubert = df_pairs["rubert_cos"].to_numpy()
    tfidf = df_pairs["tfidf_cos"].to_numpy()
    title_j = df_pairs["title_jaccard"].to_numpy()

    is_rel = (
        ((rubert >= cfg.rubert_pos_thr) & (tfidf >= cfg.tfidf_pos_thr))
        | (tfidf >= cfg.tfidf_strong_thr)
        | ((rubert >= cfg.rubert_strong_thr) & (tfidf >= cfg.tfidf_min_for_strong_rubert))
        | ((title_j >= cfg.title_jacc_thr) & (rubert >= cfg.rubert_min_for_title))
    )
    return is_rel.astype(np.int8)


def train_oof_relevance_model(
    df_pairs: pd.DataFrame,
    labels: np.ndarray,
    cfg: RelevanceConfig,
) -> Tuple[np.ndarray, Dict[str, float], pd.DataFrame]:
    """
    Обучает LightGBM-классификатор релевантности в режиме 5-fold GroupKFold по anchor_idx,
    возвращая честные out-of-fold вероятности rel_score для всех пар.
    """
    X = df_pairs[RELEVANCE_FEATURES].to_numpy(dtype=np.float32)
    y = labels.astype(np.int8)
    groups = df_pairs["anchor_cat"].to_numpy(dtype=np.int32)

    gkf = GroupKFold(n_splits=cfg.n_folds)
    oof_preds = np.zeros(len(df_pairs), dtype=np.float32)
    fold_aucs: List[float] = []
    fold_aps: List[float] = []
    importances = np.zeros(len(RELEVANCE_FEATURES), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
        t0 = time.time()
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            min_child_samples=cfg.min_child_samples,
            subsample=cfg.subsample,
            subsample_freq=1,
            colsample_bytree=cfg.colsample_bytree,
            random_state=cfg.seed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X[tr_idx],
            y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        preds = model.predict_proba(X[va_idx])[:, 1].astype(np.float32)
        oof_preds[va_idx] = preds

        f_auc = float(roc_auc_score(y[va_idx], preds))
        f_ap = float(average_precision_score(y[va_idx], preds))
        fold_aucs.append(f_auc)
        fold_aps.append(f_ap)
        importances += model.booster_.feature_importance(importance_type="gain") / cfg.n_folds

        print(
            f"  [Fold {fold}/{cfg.n_folds}] best_iter={model.best_iteration_} | "
            f"ROC-AUC={f_auc:.4f} | PR-AUC={f_ap:.4f} | {time.time() - t0:.1f}s"
        )

    metrics = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_preds)), 5),
        "oof_pr_auc": round(float(average_precision_score(y, oof_preds)), 5),
        "mean_fold_roc_auc": round(float(np.mean(fold_aucs)), 5),
        "mean_fold_pr_auc": round(float(np.mean(fold_aps)), 5),
        "positive_label_rate": round(float(y.mean()), 5),
    }

    fi_df = (
        pd.DataFrame({"feature": RELEVANCE_FEATURES, "gain_importance": importances})
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )
    return oof_preds, metrics, fi_df


def _prepare_val_eval_structures(
    df_history: pd.DataFrame,
    df_val: pd.DataFrame,
    cat_item_ids: np.ndarray,
    n_users: int,
    n_all_items: int,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, Dict[int, set], np.ndarray]:
    """Готовит разреженные матрицы истории, маску просмотренного и допустимые цели val."""
    n_cat = len(cat_item_ids)
    item_to_cat = np.full(n_all_items, -1, dtype=np.int32)
    item_to_cat[cat_item_ids] = np.arange(n_cat, dtype=np.int32)

    h_pos = df_history[df_history["rating"] == 1]
    u_hp = h_pos["user_idx"].to_numpy(dtype=np.int32)
    i_hp = item_to_cat[h_pos["item_idx"].to_numpy(dtype=np.int32)]
    m_hp = i_hp >= 0
    u_hist_pos = sp.csr_matrix(
        (np.ones(m_hp.sum(), dtype=np.float32), (u_hp[m_hp], i_hp[m_hp])),
        shape=(n_users, n_cat),
    )
    u_hist_pos.sum_duplicates()
    u_hist_pos.data[:] = 1.0

    u_ha = df_history["user_idx"].to_numpy(dtype=np.int32)
    i_ha = item_to_cat[df_history["item_idx"].to_numpy(dtype=np.int32)]
    m_ha = i_ha >= 0
    u_hist_seen = sp.csr_matrix(
        (np.ones(m_ha.sum(), dtype=np.float32), (u_ha[m_ha], i_ha[m_ha])),
        shape=(n_users, n_cat),
    )
    u_hist_seen.sum_duplicates()
    u_hist_seen.data[:] = 1.0

    val_pos = df_val[df_val["rating"] == 1]
    u_vp = val_pos["user_idx"].to_numpy(dtype=np.int32)
    i_vp = item_to_cat[val_pos["item_idx"].to_numpy(dtype=np.int32)]
    m_vp = i_vp >= 0

    val_targets: Dict[int, set] = {}
    for u, ic in zip(u_vp[m_vp], i_vp[m_vp]):
        val_targets.setdefault(int(u), set()).add(int(ic))

    hist_deg = np.diff(u_hist_pos.indptr)
    eval_users = np.array(
        sorted(u for u in val_targets.keys() if hist_deg[u] > 0),
        dtype=np.int32,
    )
    return u_hist_pos, u_hist_seen, val_targets, eval_users


def evaluate_user_recall_at_m(
    u_hist_pos: sp.csr_matrix,
    u_hist_seen: sp.csr_matrix,
    val_targets: Dict[int, set],
    eval_users: np.ndarray,
    anchor_cat: np.ndarray,
    cand_cat: np.ndarray,
    pair_weights: np.ndarray,
    n_cat: int,
    m_list: Tuple[int, ...] = (100, 200),
    batch_size: int = 1000,
) -> Dict[int, float]:
    """
    Собирает пользовательских кандидатов из i2i-списков (агрегация суммой весов по истории),
    исключает уже просмотренные в history и считает Recall@M при фиксированном лимите M.
    """
    max_m = max(m_list)
    i2i_mat = sp.csr_matrix(
        (pair_weights.astype(np.float32), (anchor_cat, cand_cat)),
        shape=(n_cat, n_cat),
    )

    recall_sums = {m: 0.0 for m in m_list}
    n_eval = len(eval_users)

    for start in range(0, n_eval, batch_size):
        batch_u = eval_users[start : start + batch_size]
        scores = (u_hist_pos[batch_u] @ i2i_mat).toarray()

        seen_sub = u_hist_seen[batch_u].tocoo()
        scores[seen_sub.row, seen_sub.col] = -1.0

        for row_idx, u in enumerate(batch_u):
            row_scores = scores[row_idx]
            pos_mask = row_scores > 0
            n_pos_cands = int(pos_mask.sum())
            if n_pos_cands == 0:
                continue

            if n_pos_cands <= max_m:
                cand_ids = np.flatnonzero(pos_mask)
                order = np.argsort(-row_scores[cand_ids])
                top_items = cand_ids[order]
            else:
                part = np.argpartition(-row_scores, max_m)[:max_m]
                order = np.argsort(-row_scores[part])
                top_items = part[order]

            targets = val_targets[int(u)]
            n_t = len(targets)
            for m in m_list:
                top_m = top_items[:m]
                hits = sum(1 for item in top_m if int(item) in targets)
                recall_sums[m] += hits / n_t

    return {m: round(recall_sums[m] / max(1, n_eval), 5) for m in m_list}


def run_relevance_pipeline(
    cfg: RelevanceConfig = RelevanceConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Обучает модель релевантности, оценивает влияние фильтра по сетке порогов
    и сохраняет отфильтрованные i2i-списки для этапа аттрактивности.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    stats_path = proc_dir / "relevance_stats.json"
    out_all_path = proc_dir / "pair_relevance.parquet"
    out_filt_path = proc_dir / "filtered_pairs.parquet"

    if stats_path.exists() and out_filt_path.exists() and not force:
        print(f"Найдены готовые результаты релевантности в {proc_dir}. Используйте force=True для пересборки.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_all = time.time()
    data = load_processed_data(hw2_path)
    df_users = data["users"]
    df_items = data["items"]
    df_history = data["history"]
    df_val = data["val"]

    df_pairs = pd.read_parquet(proc_dir / "pair_features.parquet")
    cat_item_ids = np.load(proc_dir / "catalog_item_ids.npy")
    n_cat = len(cat_item_ids)
    n_users = int(df_users["user_idx"].max()) + 1

    print("[1/4] Автоматическая разметка пар по TF-IDF, title_jaccard и rubert-tiny2...")
    rel_label = build_auto_relevance_labels(df_pairs, cfg)
    print(f"    Связанных пар (rel_label=1): {int(rel_label.sum()):,} / {len(rel_label):,} ({100*rel_label.mean():.2f}%)")

    print("[2/4] Обучение LightGBM-модели релевантности (5-fold GroupKFold)...")
    rel_score, model_metrics, fi_df = train_oof_relevance_model(df_pairs, rel_label, cfg)
    print(f"    OOF ROC-AUC={model_metrics['oof_roc_auc']:.4f} | OOF PR-AUC={model_metrics['oof_pr_auc']:.4f}")

    print("[3/4] Оценка фильтра по сетке порогов (доля связанных, длина списков, Recall@M)...")
    u_hist_pos, u_hist_seen, val_targets, eval_users = _prepare_val_eval_structures(
        df_history, df_val, cat_item_ids, n_users, len(df_items)
    )
    print(f"    Пользователей для валидации Recall@M: {len(eval_users):,}")

    base_weight = (
        df_pairs["als_rr"].to_numpy(dtype=np.float32)
        + df_pairs["lgcn_rr"].to_numpy(dtype=np.float32)
        + 0.5 * df_pairs["tfidf_rr"].to_numpy(dtype=np.float32)
        + 0.1 * np.maximum(df_pairs["als_cos"].to_numpy(dtype=np.float32), 0.0)
        + 0.1 * np.maximum(df_pairs["lgcn_cos"].to_numpy(dtype=np.float32), 0.0)
    )
    anchor_cat = df_pairs["anchor_cat"].to_numpy(dtype=np.int32)
    cand_cat = df_pairs["cand_cat"].to_numpy(dtype=np.int32)
    total_pos_pairs = int(rel_label.sum())

    grid_rows = []
    for thr in cfg.threshold_grid:
        mask = rel_score >= thr
        n_kept = int(mask.sum())
        kept_pos = int(rel_label[mask].sum())
        rel_share = kept_pos / max(1, n_kept)
        rel_pair_recall = kept_pos / max(1, total_pos_pairs)
        avg_list_len = n_kept / n_cat
        nonempty_anchors = int(np.unique(anchor_cat[mask]).size)

        recalls = evaluate_user_recall_at_m(
            u_hist_pos=u_hist_pos,
            u_hist_seen=u_hist_seen,
            val_targets=val_targets,
            eval_users=eval_users,
            anchor_cat=anchor_cat[mask],
            cand_cat=cand_cat[mask],
            pair_weights=base_weight[mask],
            n_cat=n_cat,
            m_list=(cfg.eval_m_primary, cfg.eval_m_secondary),
        )
        row = {
            "threshold": float(thr),
            "kept_pairs": n_kept,
            "kept_pairs_share": round(n_kept / len(df_pairs), 4),
            "avg_list_len": round(avg_list_len, 2),
            "nonempty_anchors": nonempty_anchors,
            "nonempty_anchors_share": round(nonempty_anchors / n_cat, 4),
            "relevant_share": round(rel_share, 4),
            "relevant_pair_recall": round(rel_pair_recall, 4),
            f"val_recall_at_{cfg.eval_m_primary}": recalls[cfg.eval_m_primary],
            f"val_recall_at_{cfg.eval_m_secondary}": recalls[cfg.eval_m_secondary],
        }
        grid_rows.append(row)
        print(
            f"  thr={thr:.2f} | avg_len={avg_list_len:6.2f} | rel_share={rel_share:.4f} | "
            f"Recall@{cfg.eval_m_primary}={recalls[cfg.eval_m_primary]:.4f} | "
            f"Recall@{cfg.eval_m_secondary}={recalls[cfg.eval_m_secondary]:.4f} | "
            f"anchors={nonempty_anchors:,}/{n_cat:,}"
        )

    print(f"[4/4] Сохранение результатов (выбранный порог filter_threshold={cfg.filter_threshold})...")
    df_rel_out = pd.DataFrame(
        {
            "anchor_idx": df_pairs["anchor_idx"].to_numpy(dtype=np.int32),
            "cand_idx": df_pairs["cand_idx"].to_numpy(dtype=np.int32),
            "anchor_cat": anchor_cat,
            "cand_cat": cand_cat,
            "rel_label": rel_label,
            "rel_score": rel_score,
            "base_weight": base_weight,
        }
    )
    df_rel_out.to_parquet(out_all_path, index=False)

    keep_mask = rel_score >= cfg.filter_threshold
    df_filtered = df_pairs.loc[keep_mask].copy()
    df_filtered["rel_label"] = rel_label[keep_mask]
    df_filtered["rel_score"] = rel_score[keep_mask]
    df_filtered["base_weight"] = base_weight[keep_mask]
    df_filtered.to_parquet(out_filt_path, index=False)

    stats = {
        "config": asdict(cfg),
        "model_metrics": model_metrics,
        "val_eval_users": int(len(eval_users)),
        "threshold_grid_results": grid_rows,
        "top_features": fi_df.head(15).to_dict(orient="records"),
        "selected_threshold": cfg.filter_threshold,
        "filtered_pairs_count": int(len(df_filtered)),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Этап релевантности завершён за {stats['elapsed_sec']}s. Сохранено {len(df_filtered):,} пар -> {out_filt_path}")
    return stats


if __name__ == "__main__":
    summary = run_relevance_pipeline(force=True)
    print("\n=== Top-10 признаков модели релевантности ===")
    for r in summary["top_features"][:10]:
        print(f"  {r['feature']:22s} | gain={r['gain_importance']:10.1f}")
