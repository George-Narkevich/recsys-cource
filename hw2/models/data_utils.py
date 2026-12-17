from __future__ import annotations

import ast
import csv
import gzip
import json
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

csv.field_size_limit(2**31 - 1)


@dataclass
class DataConfig:
    seed: int = 42
    n_users: int = 12_000
    min_train_pos: int = 10
    min_train_neg: int = 10
    history_ratio: float = 0.60
    attr_train_ratio: float = 0.25
    val_ratio: float = 0.15
    min_item_pos_in_history: int = 10


def resolve_hw2_dir(base_dir: Path | str | None = None) -> Path:
    """Находит директорию hw2 независимо от того, запущен код из корня репо или из hw2/."""
    if base_dir is not None:
        return Path(base_dir).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "data" / "raw").exists():
        return cwd
    if (cwd / "hw2" / "data" / "raw").exists():
        return cwd / "hw2"
    raise FileNotFoundError(
        f"Не найдена папка data/raw ни в {cwd}, ни в {cwd / 'hw2'}. "
        "Проверьте рабочую директорию и наличие исходных .gz файлов."
    )


def parse_ratings_dict(raw_str: str) -> Dict[str, int]:
    """Быстрый парсинг словаря вида {'item_id': 0/1, ...} из user_ratings.gz."""
    if not raw_str or raw_str == "{}":
        return {}
    try:
        return json.loads(raw_str.replace("'", '"'))
    except Exception:
        return ast.literal_eval(raw_str)


def _split_list(
    items: List[str],
    rng: random.Random,
    history_ratio: float,
    val_ratio: float,
) -> Tuple[List[str], List[str], List[str]]:
    """Детерминированно делит список объектов на history / attr_train / val."""
    items_sorted = sorted(items)
    rng.shuffle(items_sorted)
    n = len(items_sorted)

    n_hist = max(1, int(n * history_ratio))
    n_val = max(1, int(round(n * val_ratio)))
    if n_hist + n_val >= n:
        n_val = max(1, n - n_hist - 1)
    n_attr = n - n_hist - n_val

    hist = items_sorted[:n_hist]
    attr = items_sorted[n_hist : n_hist + n_attr]
    val = items_sorted[n_hist + n_attr :]
    return hist, attr, val


def prepare_dataset(
    cfg: DataConfig = DataConfig(),
    hw2_dir: Path | str | None = None,
    force: bool = False,
) -> dict:
    """
    Читает сырые файлы Дзена, собирает полную статистику, формирует воспроизводимую
    подвыборку пользователей по trainRatings, делит trainRatings на history/attr_train/val,
    сохраняет исходные testRatings и записывает готовые parquet-таблицы в data/processed/.
    """
    hw2_path = resolve_hw2_dir(hw2_dir)
    raw_dir = hw2_path / "data" / "raw"
    proc_dir = hw2_path / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    stats_path = proc_dir / "dataset_stats.json"
    if stats_path.exists() and not force:
        print(f"Найден готовый кеш в {proc_dir}. Используйте force=True для пересборки.")
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t_start = time.time()
    rng_sample = random.Random(cfg.seed)

    # 1. Один потоковый проход по user_ratings.gz:
    #    - собираем точные метрики ПОЛНОГО датасета ("до фильтрации")
    #    - воспроизводимо отбираем n_users с помощью reservoir sampling по trainRatings
    print("[1/4] Чтение user_ratings.gz и отбор подвыборки...")
    full_users = 0
    eligible_train_users = 0
    full_train_vals = Counter()
    full_test_vals = Counter()
    full_train_items = set()
    full_test_items = set()
    full_users_with_test_pos = 0

    reservoir: List[Tuple[str, str, str]] = []  # (userId, raw_train_str, raw_test_str)

    ratings_path = raw_dir / "user_ratings.gz"
    with gzip.open(ratings_path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_users += 1
            uid = str(row["userId"]).strip()
            tr_str = row["trainRatings"]
            te_str = row["testRatings"]

            tr = parse_ratings_dict(tr_str)
            te = parse_ratings_dict(te_str)

            tr_pos = 0
            tr_neg = 0
            for iid, val in tr.items():
                full_train_vals[val] += 1
                full_train_items.add(iid)
                if val == 1:
                    tr_pos += 1
                else:
                    tr_neg += 1

            te_pos = 0
            for iid, val in te.items():
                full_test_vals[val] += 1
                full_test_items.add(iid)
                if val == 1:
                    te_pos += 1
            if te_pos > 0:
                full_users_with_test_pos += 1

            if tr_pos >= cfg.min_train_pos and tr_neg >= cfg.min_train_neg:
                eligible_train_users += 1
                if len(reservoir) < cfg.n_users:
                    reservoir.append((uid, tr_str, te_str))
                else:
                    j = rng_sample.randint(0, eligible_train_users - 1)
                    if j < cfg.n_users:
                        reservoir[j] = (uid, tr_str, te_str)

    reservoir.sort(key=lambda x: x[0])
    print(
        f"    Полный датасет: {full_users:,} пользователей, "
        f"{sum(full_train_vals.values()):,} train, {sum(full_test_vals.values()):,} test. "
        f"Отобрано: {len(reservoir):,} пользователей ({time.time() - t_start:.1f}s)."
    )

    print("[2/4] Разбиение trainRatings внутри пользователей и индексация...")
    user_ids: List[str] = []
    item_to_idx: Dict[str, int] = {}

    def get_item_idx(iid: str) -> int:
        idx = item_to_idx.get(iid)
        if idx is None:
            idx = len(item_to_idx)
            item_to_idx[iid] = idx
        return idx

    hist_u, hist_i, hist_r = [], [], []
    attr_u, attr_i, attr_r = [], [], []
    val_u, val_i, val_r = [], [], []
    test_u, test_i, test_r = [], [], []
    test_seen_in_train_cnt = 0

    for u_idx, (uid, tr_str, te_str) in enumerate(reservoir):
        user_ids.append(uid)
        tr = parse_ratings_dict(tr_str)
        te = parse_ratings_dict(te_str)

        pos_items = [iid for iid, v in tr.items() if v == 1]
        neg_items = [iid for iid, v in tr.items() if v == 0]

        user_rng = random.Random(f"{cfg.seed}_{uid}")
        pos_h, pos_a, pos_v = _split_list(pos_items, user_rng, cfg.history_ratio, cfg.val_ratio)
        neg_h, neg_a, neg_v = _split_list(neg_items, user_rng, cfg.history_ratio, cfg.val_ratio)

        for iid in pos_h:
            hist_u.append(u_idx); hist_i.append(get_item_idx(iid)); hist_r.append(1)
        for iid in neg_h:
            hist_u.append(u_idx); hist_i.append(get_item_idx(iid)); hist_r.append(0)

        for iid in pos_a:
            attr_u.append(u_idx); attr_i.append(get_item_idx(iid)); attr_r.append(1)
        for iid in neg_a:
            attr_u.append(u_idx); attr_i.append(get_item_idx(iid)); attr_r.append(0)

        for iid in pos_v:
            val_u.append(u_idx); val_i.append(get_item_idx(iid)); val_r.append(1)
        for iid in neg_v:
            val_u.append(u_idx); val_i.append(get_item_idx(iid)); val_r.append(0)

        for iid, rating in sorted(te.items()):
            if iid in tr:
                test_seen_in_train_cnt += 1
            test_u.append(u_idx)
            test_i.append(get_item_idx(iid))
            test_r.append(int(rating))

    df_history = pd.DataFrame(
        {
            "user_idx": np.array(hist_u, dtype=np.int32),
            "item_idx": np.array(hist_i, dtype=np.int32),
            "rating": np.array(hist_r, dtype=np.int8),
        }
    )
    df_attr_train = pd.DataFrame(
        {
            "user_idx": np.array(attr_u, dtype=np.int32),
            "item_idx": np.array(attr_i, dtype=np.int32),
            "rating": np.array(attr_r, dtype=np.int8),
        }
    )
    df_val = pd.DataFrame(
        {
            "user_idx": np.array(val_u, dtype=np.int32),
            "item_idx": np.array(val_i, dtype=np.int32),
            "rating": np.array(val_r, dtype=np.int8),
        }
    )
    df_test = pd.DataFrame(
        {
            "user_idx": np.array(test_u, dtype=np.int32),
            "item_idx": np.array(test_i, dtype=np.int32),
            "rating": np.array(test_r, dtype=np.int8),
        }
    )
    df_users = pd.DataFrame(
        {"user_idx": np.arange(len(user_ids), dtype=np.int32), "userId": user_ids}
    )

    print("[3/4] Формирование каталога по history и чтение item_meta.gz...")
    n_sub_items = len(item_to_idx)
    hist_pos_counts = np.bincount(
        df_history.loc[df_history["rating"] == 1, "item_idx"].to_numpy(),
        minlength=n_sub_items,
    )
    hist_total_counts = np.bincount(
        df_history["item_idx"].to_numpy(),
        minlength=n_sub_items,
    )
    hist_neg_counts = hist_total_counts - hist_pos_counts
    in_catalog = hist_pos_counts >= cfg.min_item_pos_in_history

    titles = [""] * n_sub_items
    contents = [""] * n_sub_items
    full_meta_items = 0

    meta_path = raw_dir / "item_meta.gz"
    with gzip.open(meta_path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_meta_items += 1
            iid = str(row["itemId"]).strip()
            idx = item_to_idx.get(iid)
            if idx is not None:
                titles[idx] = (row.get("title") or "").strip()
                contents[idx] = (row.get("content") or "").strip()

    idx_to_item_id = [""] * n_sub_items
    for iid, idx in item_to_idx.items():
        idx_to_item_id[idx] = iid

    df_items = pd.DataFrame(
        {
            "item_idx": np.arange(n_sub_items, dtype=np.int32),
            "itemId": idx_to_item_id,
            "title": titles,
            "content": contents,
            "history_pos": hist_pos_counts.astype(np.int32),
            "history_neg": hist_neg_counts.astype(np.int32),
            "history_total": hist_total_counts.astype(np.int32),
            "in_catalog": in_catalog,
        }
    )

    df_test_pos = df_test[df_test["rating"] == 1]
    total_test_positives = int(len(df_test_pos))
    eligible_test_mask = in_catalog[df_test_pos["item_idx"].to_numpy()]
    eligible_test_positives = int(eligible_test_mask.sum())
    excluded_test_positives = total_test_positives - eligible_test_positives

    users_with_any_test_pos = int(df_test_pos["user_idx"].nunique())
    users_with_eligible_test_pos = int(df_test_pos.loc[eligible_test_mask, "user_idx"].nunique())
    excluded_eval_users = len(user_ids) - users_with_eligible_test_pos

    print("[4/4] Сохранение parquet-файлов и dataset_stats.json...")
    df_users.to_parquet(proc_dir / "users.parquet", index=False)
    df_items.to_parquet(proc_dir / "items.parquet", index=False)
    df_history.to_parquet(proc_dir / "history.parquet", index=False)
    df_attr_train.to_parquet(proc_dir / "attr_train.parquet", index=False)
    df_val.to_parquet(proc_dir / "val.parquet", index=False)
    df_test.to_parquet(proc_dir / "test.parquet", index=False)

    stats = {
        "config": asdict(cfg),
        "full_dataset": {
            "users": full_users,
            "eligible_train_users": eligible_train_users,
            "users_with_test_pos": full_users_with_test_pos,
            "meta_items": full_meta_items,
            "unique_items_in_ratings": len(full_train_items | full_test_items),
            "train_interactions": int(sum(full_train_vals.values())),
            "train_pos": int(full_train_vals.get(1, 0)),
            "train_neg": int(full_train_vals.get(0, 0)),
            "test_interactions": int(sum(full_test_vals.values())),
            "test_pos": int(full_test_vals.get(1, 0)),
            "test_neg": int(full_test_vals.get(0, 0)),
        },
        "subsample": {
            "users": len(user_ids),
            "unique_items_total": n_sub_items,
            "catalog_items": int(in_catalog.sum()),
            "non_catalog_items": int((~in_catalog).sum()),
            "history_interactions": int(len(df_history)),
            "history_pos": int((df_history["rating"] == 1).sum()),
            "attr_train_interactions": int(len(df_attr_train)),
            "attr_train_pos": int((df_attr_train["rating"] == 1).sum()),
            "val_interactions": int(len(df_val)),
            "val_pos": int((df_val["rating"] == 1).sum()),
            "test_interactions": int(len(df_test)),
            "test_pos_total": total_test_positives,
            "test_seen_in_train_overlap": int(test_seen_in_train_cnt),
            "eval_protocol": {
                "users_with_any_test_pos": users_with_any_test_pos,
                "users_with_eligible_test_pos": users_with_eligible_test_pos,
                "excluded_eval_users": excluded_eval_users,
                "eligible_test_positives": eligible_test_positives,
                "excluded_test_positives_non_catalog": excluded_test_positives,
                "eligible_test_pos_share": round(
                    eligible_test_positives / max(1, total_test_positives), 4
                ),
            },
        },
    }

    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово за {time.time() - t_start:.1f}s! Результаты сохранены в {proc_dir}")
    return stats


def load_processed_data(hw2_dir: Path | str | None = None) -> dict:
    """Быстрая загрузка всех подготовленных таблиц и статистики для ноутбука и моделей."""
    hw2_path = resolve_hw2_dir(hw2_dir)
    proc_dir = hw2_path / "data" / "processed"
    if not (proc_dir / "dataset_stats.json").exists():
        raise FileNotFoundError(
            f"Подготовленные данные не найдены в {proc_dir}. "
            "Сначала запустите prepare_dataset() или `python hw2/models/data_utils.py`."
        )
    return {
        "users": pd.read_parquet(proc_dir / "users.parquet"),
        "items": pd.read_parquet(proc_dir / "items.parquet"),
        "history": pd.read_parquet(proc_dir / "history.parquet"),
        "attr_train": pd.read_parquet(proc_dir / "attr_train.parquet"),
        "val": pd.read_parquet(proc_dir / "val.parquet"),
        "test": pd.read_parquet(proc_dir / "test.parquet"),
        "stats": json.loads((proc_dir / "dataset_stats.json").read_text(encoding="utf-8")),
    }


if __name__ == "__main__":
    stats = prepare_dataset(force=True)
    print("\n=== Сводка статистики ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
