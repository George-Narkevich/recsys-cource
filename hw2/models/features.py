from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

_HW2_ROOT = Path(__file__).resolve().parents[1]
if str(_HW2_ROOT) not in sys.path:
    sys.path.insert(0, str(_HW2_ROOT))

from models.data_utils import load_processed_data, resolve_hw2_dir


@dataclass
class FeatureConfig:
    seed: int = 42
    encoder_name: str = "cointegrated/rubert-tiny2"
    encoder_max_length: int = 128
    encoder_batch_size: int = 128
    encoder_content_chars: int = 300
    ctr_smoothing_alpha: float = 20.0
    sparse_block_size: int = 512


_WORD_RE = re.compile(r"[а-яёa-z0-9]{2,}")


def compute_text_embeddings(
    df_catalog: pd.DataFrame,
    cfg: FeatureConfig,
    save_path: Path,
    force: bool = False,
) -> np.ndarray:
    """Считает L2-нормированные CLS-эмбеддинги cointegrated/rubert-tiny2 для объектов каталога."""
    if save_path.exists() and not force:
        emb = np.load(save_path)
        if emb.shape[0] == len(df_catalog):
            print(f"[Encoder] Загружены готовые эмбеддинги из {save_path} | shape={emb.shape}")
            return emb.astype(np.float32)

    t0 = time.time()
    torch.manual_seed(cfg.seed)
    print(f"[Encoder] Загрузка {cfg.encoder_name} и расчёт эмбеддингов для {len(df_catalog):,} статей...")

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder_name)
    model = AutoModel.from_pretrained(cfg.encoder_name)
    model.eval()

    texts = (
        df_catalog["title"].fillna("")
        + ". "
        + df_catalog["content"].fillna("").str.slice(0, cfg.encoder_content_chars)
    ).tolist()

    chunks = []
    with torch.inference_mode():
        for start in tqdm(
            range(0, len(texts), cfg.encoder_batch_size),
            desc="rubert-tiny2 encoding",
        ):
            batch_texts = texts[start : start + cfg.encoder_batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=cfg.encoder_max_length,
                return_tensors="pt",
            )
            out = model(**encoded)
            cls_emb = out.last_hidden_state[:, 0, :]
            cls_emb = F.normalize(cls_emb, p=2, dim=1)
            chunks.append(cls_emb.cpu().numpy().astype(np.float32))

    embeddings = np.vstack(chunks)
    np.save(save_path, embeddings)
    print(f"[Encoder] Готово за {time.time() - t0:.1f}s | shape={embeddings.shape}")
    return embeddings


def _batched_dot(
    emb: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Экономный по памяти косинусный dot-product для L2-нормированных эмбеддингов."""
    n = len(idx_a)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = np.einsum(
            "ij,ij->i",
            emb[idx_a[start:end]],
            emb[idx_b[start:end]],
            optimize=True,
        )
    return out


def _compute_title_jaccard(
    titles: list[str],
    anchor_cat: np.ndarray,
    cand_cat: np.ndarray,
) -> np.ndarray:
    """Лексический Jaccard по токенам заголовков для всех пар."""
    token_sets = [set(_WORD_RE.findall((t or "").lower())) for t in titles]
    out = np.empty(len(anchor_cat), dtype=np.float32)
    for i, (a, c) in enumerate(zip(anchor_cat, cand_cat)):
        sa = token_sets[a]
        sc = token_sets[c]
        if not sa or not sc:
            out[i] = 0.0
        else:
            inter = len(sa & sc)
            out[i] = inter / (len(sa) + len(sc) - inter)
    return out


def build_pair_features(
    cfg: FeatureConfig = FeatureConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Рассчитывает признаки пар 'объект — кандидат' для всех i2i-кандидатов
    и сохраняет таблицу в hw2/data/processed/pair_features.parquet.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    out_path = proc_dir / "pair_features.parquet"
    stats_path = proc_dir / "features_stats.json"

    if out_path.exists() and stats_path.exists() and not force:
        print(f"Найдены готовые признаки пар в {out_path}. Используйте force=True для пересборки.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_all = time.time()
    data = load_processed_data(hw2_path)
    df_users = data["users"]
    df_items = data["items"]
    df_history = data["history"]

    df_cands = pd.read_parquet(proc_dir / "candidates.parquet")
    df_cands = df_cands.sort_values(["anchor_cat", "cand_cat"]).reset_index(drop=True)

    cat_item_ids = np.load(proc_dir / "catalog_item_ids.npy")
    als_emb = np.load(proc_dir / "als_item_emb.npy").astype(np.float32)
    lgcn_emb = np.load(proc_dir / "lgcn_item_emb.npy").astype(np.float32)
    tfidf_mat = sp.load_npz(proc_dir / "tfidf_matrix.npz").tocsr()

    df_catalog = (
        df_items.set_index("item_idx")
        .loc[cat_item_ids]
        .reset_index()
    )
    n_cat = len(df_catalog)
    n_users = int(df_users["user_idx"].max()) + 1
    n_pairs = len(df_cands)

    anchor_cat = df_cands["anchor_cat"].to_numpy(dtype=np.int32)
    cand_cat = df_cands["cand_cat"].to_numpy(dtype=np.int32)

    rubert_emb = compute_text_embeddings(
        df_catalog=df_catalog,
        cfg=cfg,
        save_path=proc_dir / "rubert_item_emb.npy",
        force=force,
    )

    print("[Features] Расчёт косинусных сходств ALS, LightGCN, RuBERT...")
    als_cos = _batched_dot(als_emb, anchor_cat, cand_cat)
    lgcn_cos = _batched_dot(lgcn_emb, anchor_cat, cand_cat)
    rubert_cos = _batched_dot(rubert_emb, anchor_cat, cand_cat)

    print("[Features] Расчёт точных co-occurrence и TF-IDF сходств...")
    item_to_cat = np.full(len(df_items), -1, dtype=np.int32)
    item_to_cat[cat_item_ids] = np.arange(n_cat, dtype=np.int32)

    hist_pos = df_history[df_history["rating"] == 1]
    u_all = hist_pos["user_idx"].to_numpy(dtype=np.int32)
    i_cat_all = item_to_cat[hist_pos["item_idx"].to_numpy(dtype=np.int32)]
    valid = i_cat_all >= 0

    item_user_csr = sp.csr_matrix(
        (np.ones(valid.sum(), dtype=np.float32), (i_cat_all[valid], u_all[valid])),
        shape=(n_cat, n_users),
    )
    item_user_csr.sum_duplicates()
    item_user_csr.data[:] = 1.0
    item_user_t_csc = item_user_csr.T.tocsc()
    tfidf_t_csc = tfidf_mat.T.tocsc()

    cooc_count = np.empty(n_pairs, dtype=np.float32)
    tfidf_cos = np.empty(n_pairs, dtype=np.float32)

    block = cfg.sparse_block_size
    for start in tqdm(range(0, n_cat, block), desc="Cooc & TF-IDF blocks"):
        end = min(start + block, n_cat)
        p_start = int(np.searchsorted(anchor_cat, start, side="left"))
        p_end = int(np.searchsorted(anchor_cat, end, side="left"))
        if p_start == p_end:
            continue
        local_a = anchor_cat[p_start:p_end] - start
        c_idx = cand_cat[p_start:p_end]

        cooc_blk = (item_user_csr[start:end] @ item_user_t_csc).toarray()
        cooc_count[p_start:p_end] = cooc_blk[local_a, c_idx]

        tfidf_blk = (tfidf_mat[start:end] @ tfidf_t_csc).toarray()
        tfidf_cos[p_start:p_end] = tfidf_blk[local_a, c_idx]

    print("[Features] Расчёт статистик объектов, PPMI и title Jaccard...")
    pos_cnt = df_catalog["history_pos"].to_numpy(dtype=np.float32)
    tot_cnt = df_catalog["history_total"].to_numpy(dtype=np.float32)
    global_ctr = float(pos_cnt.sum() / max(1.0, tot_cnt.sum()))
    item_ctr = (pos_cnt + cfg.ctr_smoothing_alpha * global_ctr) / (tot_cnt + cfg.ctr_smoothing_alpha)
    item_log_pos = np.log1p(pos_cnt).astype(np.float32)
    item_log_tot = np.log1p(tot_cnt).astype(np.float32)

    title_lens = df_catalog["title"].fillna("").str.len().to_numpy(dtype=np.float32)
    content_lens = np.log1p(df_catalog["content"].fillna("").str.len().to_numpy(dtype=np.float32))

    pos_a = pos_cnt[anchor_cat]
    pos_c = pos_cnt[cand_cat]
    denom_jacc = np.maximum(pos_a + pos_c - cooc_count, 1.0)
    cooc_jaccard = (cooc_count / denom_jacc).astype(np.float32)
    cooc_cosine = (cooc_count / np.sqrt(np.maximum(pos_a * pos_c, 1.0))).astype(np.float32)
    cond_c_given_a = (cooc_count / np.maximum(pos_a, 1.0)).astype(np.float32)
    cond_a_given_c = (cooc_count / np.maximum(pos_c, 1.0)).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        pmi_raw = np.where(
            cooc_count > 0,
            np.log2((cooc_count * float(n_users)) / np.maximum(pos_a * pos_c, 1.0)),
            0.0,
        )
    cooc_ppmi = np.maximum(pmi_raw, 0.0).astype(np.float32)

    title_jaccard = _compute_title_jaccard(
        df_catalog["title"].fillna("").tolist(),
        anchor_cat,
        cand_cat,
    )

    als_rr = np.where(df_cands["from_als"].to_numpy() == 1, 1.0 / df_cands["als_rank"].to_numpy(), 0.0).astype(np.float32)
    lgcn_rr = np.where(df_cands["from_lgcn"].to_numpy() == 1, 1.0 / df_cands["lgcn_rank"].to_numpy(), 0.0).astype(np.float32)
    tfidf_rr = np.where(df_cands["from_tfidf"].to_numpy() == 1, 1.0 / df_cands["tfidf_rank"].to_numpy(), 0.0).astype(np.float32)

    df_feat = df_cands.copy()
    df_feat["als_cos"] = als_cos
    df_feat["lgcn_cos"] = lgcn_cos
    df_feat["als_rr"] = als_rr
    df_feat["lgcn_rr"] = lgcn_rr
    df_feat["tfidf_rr"] = tfidf_rr

    df_feat["cooc_log"] = np.log1p(cooc_count).astype(np.float32)
    df_feat["cooc_jaccard"] = cooc_jaccard
    df_feat["cooc_cosine"] = cooc_cosine
    df_feat["cooc_ppmi"] = cooc_ppmi
    df_feat["cond_c_given_a"] = cond_c_given_a
    df_feat["cond_a_given_c"] = cond_a_given_c

    df_feat["tfidf_cos"] = tfidf_cos
    df_feat["rubert_cos"] = rubert_cos
    df_feat["title_jaccard"] = title_jaccard

    df_feat["anchor_log_pos"] = item_log_pos[anchor_cat]
    df_feat["cand_log_pos"] = item_log_pos[cand_cat]
    df_feat["cand_log_tot"] = item_log_tot[cand_cat]
    df_feat["log_pos_diff"] = (item_log_pos[cand_cat] - item_log_pos[anchor_cat]).astype(np.float32)
    df_feat["anchor_ctr"] = item_ctr[anchor_cat].astype(np.float32)
    df_feat["cand_ctr"] = item_ctr[cand_cat].astype(np.float32)
    df_feat["ctr_diff"] = (item_ctr[cand_cat] - item_ctr[anchor_cat]).astype(np.float32)

    df_feat["anchor_title_len"] = title_lens[anchor_cat]
    df_feat["cand_title_len"] = title_lens[cand_cat]
    df_feat["anchor_content_loglen"] = content_lens[anchor_cat]
    df_feat["cand_content_loglen"] = content_lens[cand_cat]

    df_feat.to_parquet(out_path, index=False)

    summary_cols = ["als_cos", "lgcn_cos", "cooc_cosine", "cooc_ppmi", "tfidf_cos", "rubert_cos", "title_jaccard"]
    quantiles = {}
    for col in summary_cols:
        s = df_feat[col]
        quantiles[col] = {
            "mean": round(float(s.mean()), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "p50": round(float(s.quantile(0.50)), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "p90": round(float(s.quantile(0.90)), 4),
        }

    stats = {
        "config": asdict(cfg),
        "n_pairs": int(n_pairs),
        "n_columns": int(df_feat.shape[1]),
        "global_history_ctr": round(global_ctr, 5),
        "feature_quantiles": quantiles,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Сохранено {n_pairs:,} пар x {df_feat.shape[1]} колонок за {stats['elapsed_sec']}s -> {out_path}")
    return stats


if __name__ == "__main__":
    summary = build_pair_features(force=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
