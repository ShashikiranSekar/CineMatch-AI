"""Offline evaluation framework comparing Content-Based, Collaborative, and Hybrid models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.collaborative import CollaborativeFilteringRecommender
from src.content_based import ContentBasedRecommender
from src.data_loader import DEFAULT_DATA_DIR, load_movielens_100k, load_ratings
from src.hybrid_recommender import HybridRecommender
from src.preprocessing import clean_movies, clean_ratings, compute_movie_stats


def train_test_split_per_user(
    ratings_df: pd.DataFrame,
    test_ratio: float = 0.2,
    min_ratings_per_user: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings into train and test subsets without data leakage."""
    rng = np.random.default_rng(random_state)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ratings_df.groupby("user_id", sort=True):
        if len(group) < min_ratings_per_user:
            train_parts.append(group)
            continue

        n_test = max(1, int(round(len(group) * test_ratio)))
        n_test = min(n_test, len(group) - 1)
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)

        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        test_parts.append(group.loc[test_idx])
        train_parts.append(group.loc[train_idx])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else ratings_df.copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else ratings_df.iloc[0:0].copy()
    return train_df, test_df


def _compute_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return round(rmse, 4), round(mae, 4)


def _precision_recall_at_k(
    recommended_ids: list[int],
    relevant_test_ids: set[int],
    k: int,
) -> tuple[float, float]:
    if k <= 0 or not relevant_test_ids:
        return 0.0, 0.0
    top_k = recommended_ids[:k]
    hits = len(set(top_k) & relevant_test_ids)
    precision = hits / float(k)
    recall = hits / float(len(relevant_test_ids))
    return precision, recall


def evaluate_models(
    train_ratings: pd.DataFrame,
    test_ratings: pd.DataFrame,
    base_movies_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    content_weight: float = 0.4,
    collaborative_weight: float = 0.6,
    max_ranking_users: int | None = None,
) -> dict[str, Any]:
    """Evaluate Content-Based, Collaborative Filtering, and Hybrid models on RMSE, MAE, Precision@K, and Recall@K.

    All movie statistics used during model training are recomputed strictly from ``train_ratings``
    to guarantee zero leakage from ``test_ratings``.
    """
    # Strip any prior rating aggregates and recompute strictly from training ratings
    stat_cols = [c for c in ("rating_count", "avg_rating", "rating_std", "weighted_rating") if c in base_movies_df.columns]
    clean_catalog = base_movies_df.drop(columns=stat_cols)
    train_movies = compute_movie_stats(train_ratings, clean_catalog, min_ratings_for_weighted=20)

    cb_model = ContentBasedRecommender().fit(train_movies)
    cf_model = CollaborativeFilteringRecommender(k_neighbors=35, similarity_shrinkage=2.0).fit(
        train_ratings, train_movies
    )
    hybrid_model = HybridRecommender(
        content_weight=content_weight,
        collaborative_weight=collaborative_weight,
        min_rating_count=10,
        content_model=cb_model,
        collaborative_model=cf_model,
    )
    hybrid_model.movies_df = train_movies.sort_values("movie_id").reset_index(drop=True).copy()
    hybrid_model.is_fitted = True

    # Build train lookup per user
    train_user_ratings: dict[int, dict[int, float]] = {}
    for uid, grp in train_ratings.groupby("user_id"):
        train_user_ratings[int(uid)] = dict(
            zip(grp["movie_id"].astype(int), grp["rating"].astype(float))
        )

    # 1. Rating prediction metrics (RMSE & MAE) over all test ratings
    y_true_list: list[float] = []
    cb_preds_list: list[float] = []
    cf_preds_list: list[float] = []
    hyb_preds_list: list[float] = []

    for uid, grp in test_ratings.groupby("user_id"):
        uid_int = int(uid)
        u_train = train_user_ratings.get(uid_int, {})
        cf_all = cf_model.predict_all_for_user(
            user_id=uid_int if uid_int in cf_model.user_id_to_idx else None,
            user_ratings=None if uid_int in cf_model.user_id_to_idx else u_train,
        )

        for mid, actual in zip(grp["movie_id"].astype(int), grp["rating"].astype(float)):
            cb_p = cb_model.predict_rating(u_train, mid) if u_train else cb_model.global_mean_rating
            cf_p = float(cf_all.get(mid, cf_model.global_mean))
            hyb_p = float(np.clip(
                hybrid_model.content_weight * cb_p + hybrid_model.collaborative_weight * cf_p,
                1.0,
                5.0,
            ))

            y_true_list.append(actual)
            cb_preds_list.append(cb_p)
            cf_preds_list.append(cf_p)
            hyb_preds_list.append(hyb_p)

    y_true = np.array(y_true_list, dtype=float)
    cb_rmse, cb_mae = _compute_rmse_mae(y_true, np.array(cb_preds_list, dtype=float))
    cf_rmse, cf_mae = _compute_rmse_mae(y_true, np.array(cf_preds_list, dtype=float))
    hyb_rmse, hyb_mae = _compute_rmse_mae(y_true, np.array(hyb_preds_list, dtype=float))

    # 2. Top-K ranking metrics (Precision@K & Recall@K)
    test_grouped = {
        int(uid): {
            int(mid)
            for mid, r in zip(grp["movie_id"], grp["rating"])
            if float(r) >= relevance_threshold
        }
        for uid, grp in test_ratings.groupby("user_id")
    }
    eval_users = [uid for uid, rel in test_grouped.items() if len(rel) > 0 and uid in train_user_ratings]
    if max_ranking_users is not None:
        eval_users = eval_users[: int(max_ranking_users)]

    metrics_accum: dict[str, dict[str, list[float]]] = {
        "Content-Based": {"precision": [], "recall": []},
        "Collaborative Filtering": {"precision": [], "recall": []},
        "Hybrid": {"precision": [], "recall": []},
    }

    all_movie_ids = train_movies["movie_id"].to_numpy(dtype=int)
    eligible_ranking_ids = set(
        train_movies[train_movies["rating_count"] >= 5]["movie_id"].astype(int).tolist()
    )

    for uid in eval_users:
        u_train = train_user_ratings[uid]
        rated_set = set(u_train.keys())
        excluded_for_ranking = rated_set | (set(all_movie_ids.tolist()) - eligible_ranking_ids)
        relevant_test = test_grouped[uid]

        # Content-Based ranking
        cb_scores = cb_model.score_all_for_user(u_train)
        cb_candidates = cb_scores[~cb_scores.index.isin(excluded_for_ranking)].sort_values(ascending=False)
        cb_top_k = [int(m) for m in cb_candidates.head(k).index.tolist()]
        p_cb, r_cb = _precision_recall_at_k(cb_top_k, relevant_test, k)
        metrics_accum["Content-Based"]["precision"].append(p_cb)
        metrics_accum["Content-Based"]["recall"].append(r_cb)

        # Collaborative Filtering ranking
        cf_preds = cf_model.predict_all_for_user(user_id=uid)
        cf_candidates = cf_preds[~cf_preds.index.isin(excluded_for_ranking)].sort_values(ascending=False)
        cf_top_k = [int(m) for m in cf_candidates.head(k).index.tolist()]
        p_cf, r_cf = _precision_recall_at_k(cf_top_k, relevant_test, k)
        metrics_accum["Collaborative Filtering"]["precision"].append(p_cf)
        metrics_accum["Collaborative Filtering"]["recall"].append(r_cf)

        # Hybrid ranking
        cf_norm = ((cf_preds - 1.0) / 4.0).clip(0.0, 1.0)
        hyb_scores = (
            hybrid_model.content_weight * cb_scores.reindex(all_movie_ids).fillna(0.0)
            + hybrid_model.collaborative_weight * cf_norm.reindex(all_movie_ids).fillna(0.0)
        )
        hyb_candidates = hyb_scores[~hyb_scores.index.isin(excluded_for_ranking)].sort_values(ascending=False)
        hyb_top_k = [int(m) for m in hyb_candidates.head(k).index.tolist()]
        p_hyb, r_hyb = _precision_recall_at_k(hyb_top_k, relevant_test, k)
        metrics_accum["Hybrid"]["precision"].append(p_hyb)
        metrics_accum["Hybrid"]["recall"].append(r_hyb)

    results_table = [
        {
            "Model": "Content-Based Filtering",
            "RMSE": cb_rmse,
            "MAE": cb_mae,
            f"Precision@{k}": round(float(np.mean(metrics_accum["Content-Based"]["precision"])), 4),
            f"Recall@{k}": round(float(np.mean(metrics_accum["Content-Based"]["recall"])), 4),
        },
        {
            "Model": "Collaborative Filtering",
            "RMSE": cf_rmse,
            "MAE": cf_mae,
            f"Precision@{k}": round(float(np.mean(metrics_accum["Collaborative Filtering"]["precision"])), 4),
            f"Recall@{k}": round(float(np.mean(metrics_accum["Collaborative Filtering"]["recall"])), 4),
        },
        {
            "Model": "Hybrid Recommendation",
            "RMSE": hyb_rmse,
            "MAE": hyb_mae,
            f"Precision@{k}": round(float(np.mean(metrics_accum["Hybrid"]["precision"])), 4),
            f"Recall@{k}": round(float(np.mean(metrics_accum["Hybrid"]["recall"])), 4),
        },
    ]

    return {
        "k": k,
        "relevance_threshold": relevance_threshold,
        "train_size": int(len(train_ratings)),
        "test_size": int(len(test_ratings)),
        "evaluated_users": len(eval_users),
        "weights": {
            "content_weight": hybrid_model.content_weight,
            "collaborative_weight": hybrid_model.collaborative_weight,
        },
        "metrics": results_table,
    }


def run_benchmark_and_save_artifacts(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    models_dir: Path | str | None = None,
    use_official_u1_split: bool = True,
    save_component_models: bool = False,
) -> dict[str, Any]:
    """Run evaluation on MovieLens 100K, fit full models, and save artifacts under ``models/``."""
    resolved_models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "models"
    resolved_models_dir.mkdir(parents=True, exist_ok=True)

    raw = load_movielens_100k(data_dir)
    genres = raw["genres"]
    movies_cleaned = clean_movies(raw["movies"], genres)
    full_ratings = clean_ratings(raw["ratings"])

    if use_official_u1_split and (Path(data_dir) / "u1.base").is_file() and (Path(data_dir) / "u1.test").is_file():
        train_df = clean_ratings(load_ratings(data_dir, "u1.base"))
        test_df = clean_ratings(load_ratings(data_dir, "u1.test"))
        split_name = "MovieLens official u1.base / u1.test (80/20)"
    else:
        train_df, test_df = train_test_split_per_user(full_ratings, test_ratio=0.2, random_state=42)
        split_name = "Per-user 80/20 random holdout (seed=42)"

    eval_report = evaluate_models(
        train_ratings=train_df,
        test_ratings=test_df,
        base_movies_df=movies_cleaned,
        k=10,
        relevance_threshold=4.0,
        content_weight=0.4,
        collaborative_weight=0.6,
    )
    eval_report["split_methodology"] = split_name

    # Fit production hybrid model on full cleaned dataset and persist artifacts
    full_movies = compute_movie_stats(full_ratings, movies_cleaned, min_ratings_for_weighted=20)
    production_hybrid = HybridRecommender(
        content_weight=0.4,
        collaborative_weight=0.6,
        min_rating_count=10,
    ).fit(full_ratings, full_movies)

    production_hybrid.save(resolved_models_dir / "hybrid_recommender.joblib")
    if save_component_models:
        production_hybrid.content_model.save(resolved_models_dir / "content_based.joblib")
        production_hybrid.collaborative_model.save(resolved_models_dir / "collaborative.joblib")

    report_path = resolved_models_dir / "evaluation_results.json"
    report_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    save_evaluation_chart(eval_report, resolved_models_dir / "evaluation_comparison.png")
    return eval_report


def save_evaluation_chart(
    eval_report: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Save a Matplotlib side-by-side comparison figure of RMSE/MAE and Precision@K/Recall@K."""
    metrics_df = pd.DataFrame(eval_report["metrics"])
    k_val = eval_report.get("k", 10)
    p_col = f"Precision@{k_val}"
    r_col = f"Recall@{k_val}"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
    x = np.arange(len(metrics_df))
    width = 0.34

    # Left: RMSE & MAE
    axes[0].bar(x - width / 2, metrics_df["RMSE"], width, label="RMSE", color="#E50914")
    axes[0].bar(x + width / 2, metrics_df["MAE"], width, label="MAE", color="#F59E0B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Content-Based", "Collaborative", "Hybrid"], fontsize=9)
    axes[0].set_ylabel("Error (Lower is Better)")
    axes[0].set_title("Rating Prediction Error")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Precision@K & Recall@K
    axes[1].bar(x - width / 2, metrics_df[p_col], width, label=p_col, color="#38BDF8")
    axes[1].bar(x + width / 2, metrics_df[r_col], width, label=r_col, color="#10B981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Content-Based", "Collaborative", "Hybrid"], fontsize=9)
    axes[1].set_ylabel("Score (Higher is Better)")
    axes[1].set_title(f"Top-{k_val} Ranking Accuracy")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("CineMatch AI — Model Evaluation Comparison (MovieLens 100K)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    report = run_benchmark_and_save_artifacts()
    print(json.dumps(report, indent=2))
