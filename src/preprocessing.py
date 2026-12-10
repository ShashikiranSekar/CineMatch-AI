"""Data cleaning, feature engineering, merging, and rating distribution analysis."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def clean_ratings(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Clean ratings by validating types/ranges and removing duplicate user-movie pairs."""
    df = ratings_df.copy()

    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce")
    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["user_id", "movie_id", "rating"])

    df["user_id"] = df["user_id"].astype(int)
    df["movie_id"] = df["movie_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df = df[(df["rating"] >= 1.0) & (df["rating"] <= 5.0)]

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(int)
        df = df.sort_values("timestamp")
        df["rating_datetime"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

    # Keep the latest rating if a user rated the same movie more than once.
    df = df.drop_duplicates(subset=["user_id", "movie_id"], keep="last")
    return df.sort_values(["user_id", "movie_id"]).reset_index(drop=True)


def _extract_release_year(row: pd.Series) -> float:
    release_date = str(row.get("release_date", "") or "").strip()
    if release_date and release_date.lower() != "nan":
        parsed = pd.to_datetime(release_date, errors="coerce")
        if pd.notna(parsed):
            return float(parsed.year)

    title = str(row.get("title", "") or "")
    match = _YEAR_PATTERN.search(title)
    if match:
        return float(match.group(1))
    return np.nan


def clean_movies(movies_df: pd.DataFrame, genre_cols: list[str]) -> pd.DataFrame:
    """Clean movie metadata, handle missing values, and construct genre features."""
    df = movies_df.copy()

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"])
    df["movie_id"] = df["movie_id"].astype(int)
    df = df.drop_duplicates(subset=["movie_id"], keep="first")

    df["title"] = df["title"].fillna("Unknown Title").astype(str).str.strip()
    df["clean_title"] = df["title"].str.replace(_YEAR_PATTERN, "", regex=True).str.strip()
    df["release_date"] = df["release_date"].fillna("").astype(str).str.strip()
    df["imdb_url"] = df["imdb_url"].fillna("").astype(str).str.strip()

    # video_release_date is entirely empty in MovieLens 100K; drop if present and all-null.
    if "video_release_date" in df.columns and df["video_release_date"].isna().all():
        df = df.drop(columns=["video_release_date"])

    df["release_year"] = df.apply(_extract_release_year, axis=1).astype("Int64")

    for col in genre_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    active_genre_cols = [col for col in genre_cols if col != "unknown"]

    def _row_genres(row: pd.Series) -> list[str]:
        matched = [col for col in active_genre_cols if row[col] == 1]
        if not matched and "unknown" in df.columns and row["unknown"] == 1:
            return ["unknown"]
        return matched if matched else ["unknown"]

    df["genres_list"] = df.apply(_row_genres, axis=1)
    df["genres_str"] = df["genres_list"].apply(lambda items: ", ".join(items))
    df["decade"] = (df["release_year"] // 10 * 10).astype("Int64")

    return df.sort_values("movie_id").reset_index(drop=True)


def clean_users(users_df: pd.DataFrame) -> pd.DataFrame:
    """Clean user demographic records."""
    df = users_df.copy()
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce")
    df = df.dropna(subset=["user_id"])
    df["user_id"] = df["user_id"].astype(int)
    df = df.drop_duplicates(subset=["user_id"], keep="first")

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    if df["age"].notna().any():
        df["age"] = df["age"].fillna(df["age"].median()).astype(int)
    else:
        df["age"] = 0

    df["gender"] = df["gender"].fillna("U").astype(str).str.strip()
    df["occupation"] = df["occupation"].fillna("other").astype(str).str.strip()
    df["zip_code"] = df["zip_code"].fillna("").astype(str).str.strip()
    return df.sort_values("user_id").reset_index(drop=True)


def compute_movie_stats(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    min_ratings_for_weighted: int = 20,
) -> pd.DataFrame:
    """Aggregate rating count, average rating, and Bayesian weighted rating per movie."""
    stats = (
        ratings_df.groupby("movie_id")["rating"]
        .agg(rating_count="count", avg_rating="mean", rating_std="std")
        .reset_index()
    )
    stats["rating_std"] = stats["rating_std"].fillna(0.0)

    global_mean = float(ratings_df["rating"].mean()) if not ratings_df.empty else 0.0
    m = max(1, int(min_ratings_for_weighted))
    stats["weighted_rating"] = (
        (stats["rating_count"] / (stats["rating_count"] + m)) * stats["avg_rating"]
        + (m / (stats["rating_count"] + m)) * global_mean
    )

    merged = movies_df.merge(stats, on="movie_id", how="left")
    merged["rating_count"] = merged["rating_count"].fillna(0).astype(int)
    merged["avg_rating"] = merged["avg_rating"].fillna(0.0).round(4)
    merged["rating_std"] = merged["rating_std"].fillna(0.0).round(4)
    merged["weighted_rating"] = merged["weighted_rating"].fillna(0.0).round(4)
    return merged


def merge_movies_and_ratings(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge ratings with cleaned movie metadata (and optionally user demographics)."""
    movie_cols = [
        col
        for col in [
            "movie_id",
            "title",
            "clean_title",
            "release_date",
            "release_year",
            "genres_list",
            "genres_str",
        ]
        if col in movies_df.columns
    ]
    merged = ratings_df.merge(movies_df[movie_cols], on="movie_id", how="inner")
    if users_df is not None and not users_df.empty:
        merged = merged.merge(users_df, on="user_id", how="left")
    return merged


def analyze_rating_distribution(
    ratings_df: pd.DataFrame,
    total_catalog_movies: int | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics on movie ratings and user-item matrix sparsity."""
    if ratings_df.empty:
        return {
            "total_ratings": 0,
            "total_users": 0,
            "total_movies_rated": 0,
            "mean_rating": 0.0,
            "median_rating": 0.0,
            "std_rating": 0.0,
            "rating_counts": {},
            "sparsity": 1.0,
            "avg_ratings_per_user": 0.0,
            "avg_ratings_per_movie": 0.0,
        }

    total_ratings = int(len(ratings_df))
    total_users = int(ratings_df["user_id"].nunique())
    total_movies_rated = int(ratings_df["movie_id"].nunique())
    denom_movies = total_catalog_movies if total_catalog_movies else total_movies_rated
    matrix_size = max(1, total_users * denom_movies)
    sparsity = float(1.0 - (total_ratings / matrix_size))

    rating_counts_series = ratings_df["rating"].value_counts().sort_index()
    rating_counts = {float(k): int(v) for k, v in rating_counts_series.items()}

    user_counts = ratings_df.groupby("user_id")["rating"].count()
    movie_counts = ratings_df.groupby("movie_id")["rating"].count()

    return {
        "total_ratings": total_ratings,
        "total_users": total_users,
        "total_movies_rated": total_movies_rated,
        "mean_rating": round(float(ratings_df["rating"].mean()), 4),
        "median_rating": round(float(ratings_df["rating"].median()), 4),
        "std_rating": round(float(ratings_df["rating"].std()), 4),
        "rating_counts": rating_counts,
        "sparsity": round(sparsity, 6),
        "avg_ratings_per_user": round(float(user_counts.mean()), 2),
        "avg_ratings_per_movie": round(float(movie_counts.mean()), 2),
    }


def preprocess_dataset(
    raw_data: dict[str, Any],
    min_ratings_for_weighted: int = 20,
) -> dict[str, Any]:
    """Run full preprocessing pipeline on loaded MovieLens 100K tables."""
    genres: list[str] = list(raw_data["genres"])
    ratings = clean_ratings(raw_data["ratings"])
    movies_cleaned = clean_movies(raw_data["movies"], genres)
    users = clean_users(raw_data["users"])
    movies = compute_movie_stats(
        ratings,
        movies_cleaned,
        min_ratings_for_weighted=min_ratings_for_weighted,
    )
    merged = merge_movies_and_ratings(ratings, movies, users)
    distribution = analyze_rating_distribution(ratings, total_catalog_movies=len(movies))

    return {
        "ratings": ratings,
        "movies": movies,
        "users": users,
        "merged": merged,
        "genres": genres,
        "distribution": distribution,
    }
