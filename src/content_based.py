"""Content-Based Movie Recommendation Engine using TF-IDF and Cosine Similarity."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def normalize_movie_title(title: str) -> str:
    """Normalize a movie title for case-insensitive duplicate-title detection."""
    return " ".join(str(title).strip().casefold().split())


def deduplicate_movie_recommendations(
    df: pd.DataFrame,
    excluded_titles: set[str] | None = None,
) -> pd.DataFrame:
    """Drop movies matching excluded titles and keep only the top-ranked row per unique title."""
    if df.empty or "title" not in df.columns:
        return df

    norm_titles = df["title"].map(normalize_movie_title)
    result = df.copy()
    result["_norm_title"] = norm_titles
    if excluded_titles:
        result = result[~result["_norm_title"].isin(excluded_titles)]
    result = result.drop_duplicates(subset=["_norm_title"], keep="first")
    return result.drop(columns=["_norm_title"])


def search_movies(
    movies_df: pd.DataFrame,
    query: str = "",
    genre: str | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    sort_by: str = "popularity",
    top_n: int | None = 50,
) -> pd.DataFrame:
    """Search and filter movies by title substring, genre, and release year."""
    df = movies_df.copy()

    if query and query.strip():
        q = query.strip()
        df = df[df["title"].str.contains(q, case=False, na=False, regex=False)]

    if genre and genre.strip() and genre.strip().lower() != "all":
        selected_genre = genre.strip()
        if selected_genre in df.columns:
            df = df[df[selected_genre] == 1]
        elif "genres_str" in df.columns:
            df = df[df["genres_str"].str.contains(selected_genre, case=False, na=False, regex=False)]

    if min_year is not None and "release_year" in df.columns:
        df = df[df["release_year"].fillna(0) >= int(min_year)]

    if max_year is not None and "release_year" in df.columns:
        df = df[df["release_year"].fillna(9999) <= int(max_year)]

    if sort_by == "rating" and "weighted_rating" in df.columns:
        df = df.sort_values(["weighted_rating", "rating_count"], ascending=[False, False])
    elif sort_by == "avg_rating" and "avg_rating" in df.columns:
        df = df.sort_values(["avg_rating", "rating_count"], ascending=[False, False])
    elif sort_by == "year" and "release_year" in df.columns:
        df = df.sort_values(["release_year", "rating_count"], ascending=[False, False])
    elif sort_by == "title":
        df = df.sort_values("title", ascending=True)
    elif "rating_count" in df.columns:
        df = df.sort_values(["rating_count", "avg_rating"], ascending=[False, False])

    if top_n is not None and top_n > 0:
        df = df.head(top_n)

    return df.reset_index(drop=True)


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity content-based movie recommender."""

    def __init__(
        self,
        genre_weight: float = 0.78,
        metadata_weight: float = 0.22,
        min_rating_threshold: float = 3.0,
    ) -> None:
        self.genre_weight = float(genre_weight)
        self.metadata_weight = float(metadata_weight)
        self.min_rating_threshold = float(min_rating_threshold)

        self.genre_vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b[\w'-]+\b",
            lowercase=True,
        )
        self.metadata_vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b[\w'-]+\b",
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )

        self.movies_df: pd.DataFrame | None = None
        self.feature_matrix: csr_matrix | None = None
        self.similarity_matrix: np.ndarray | None = None
        self.movie_id_to_idx: dict[int, int] = {}
        self.idx_to_movie_id: dict[int, int] = {}
        self.global_mean_rating: float = 3.5

    @staticmethod
    def _build_genre_corpus(movies_df: pd.DataFrame) -> pd.Series:
        if "genres_list" in movies_df.columns:
            return movies_df["genres_list"].apply(
                lambda items: " ".join(str(g).replace("-", "_").replace("'", "") for g in items)
            )
        return movies_df["genres_str"].fillna("unknown").astype(str).str.replace(",", " ")

    @staticmethod
    def _build_metadata_corpus(movies_df: pd.DataFrame) -> pd.Series:
        title_col = "clean_title" if "clean_title" in movies_df.columns else "title"
        titles = movies_df[title_col].fillna("").astype(str)
        if "decade" in movies_df.columns:
            decades = movies_df["decade"].apply(
                lambda d: f"decade_{int(d)}s" if pd.notna(d) else ""
            )
        else:
            decades = pd.Series([""] * len(movies_df), index=movies_df.index)
        return (titles + " " + decades).str.strip()

    def fit(self, movies_df: pd.DataFrame) -> ContentBasedRecommender:
        """Fit TF-IDF representations on movie genres, titles, and release decades."""
        if movies_df.empty:
            raise ValueError("Cannot fit ContentBasedRecommender on an empty movies DataFrame.")

        self.movies_df = movies_df.sort_values("movie_id").reset_index(drop=True).copy()
        self.movie_id_to_idx = {
            int(mid): idx for idx, mid in enumerate(self.movies_df["movie_id"])
        }
        self.idx_to_movie_id = {idx: mid for mid, idx in self.movie_id_to_idx.items()}

        if "avg_rating" in self.movies_df.columns:
            rated = self.movies_df[self.movies_df["avg_rating"] > 0]["avg_rating"]
            if not rated.empty:
                self.global_mean_rating = float(rated.mean())

        genre_corpus = self._build_genre_corpus(self.movies_df)
        metadata_corpus = self._build_metadata_corpus(self.movies_df)

        genre_tfidf = self.genre_vectorizer.fit_transform(genre_corpus)
        metadata_tfidf = self.metadata_vectorizer.fit_transform(metadata_corpus)

        combined = hstack(
            [
                genre_tfidf * self.genre_weight,
                metadata_tfidf * self.metadata_weight,
            ],
            format="csr",
        )
        self.feature_matrix = normalize(combined, norm="l2", axis=1)
        self.similarity_matrix = cosine_similarity(self.feature_matrix).astype(np.float32)
        return self

    def _ensure_fitted(self) -> None:
        if self.movies_df is None or self.similarity_matrix is None or self.feature_matrix is None:
            raise RuntimeError("ContentBasedRecommender must be fitted before generating recommendations.")

    def recommend_similar(
        self,
        movie_id: int,
        top_n: int = 10,
        exclude_movie_ids: Iterable[int] | None = None,
        min_rating_count: int = 0,
    ) -> pd.DataFrame:
        """Recommend top-N movies most similar to the selected movie."""
        self._ensure_fitted()
        assert self.movies_df is not None and self.similarity_matrix is not None

        if int(movie_id) not in self.movie_id_to_idx:
            raise ValueError(f"Unknown movie_id: {movie_id}")

        target_idx = self.movie_id_to_idx[int(movie_id)]
        scores = self.similarity_matrix[target_idx].copy()

        excluded = {int(movie_id)}
        if exclude_movie_ids is not None:
            excluded.update(int(mid) for mid in exclude_movie_ids)

        excluded_titles = self._titles_for_movie_ids(excluded)

        result = self.movies_df.copy()
        result["content_score"] = scores
        result = result[~result["movie_id"].isin(excluded)]

        if min_rating_count > 0 and "rating_count" in result.columns:
            result = result[result["rating_count"] >= int(min_rating_count)]

        tie_breakers = [col for col in ["weighted_rating", "rating_count"] if col in result.columns]
        sort_cols = ["content_score", *tie_breakers]
        result = result.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        result = deduplicate_movie_recommendations(result, excluded_titles=excluded_titles)
        return result.head(top_n).reset_index(drop=True)

    def _titles_for_movie_ids(self, movie_ids: Iterable[int]) -> set[str]:
        assert self.movies_df is not None
        titles: set[str] = set()
        for mid in movie_ids:
            idx = self.movie_id_to_idx.get(int(mid))
            if idx is not None:
                titles.add(normalize_movie_title(self.movies_df.iloc[idx]["title"]))
        return titles

    def _build_user_profile_scores(self, user_ratings: dict[int, float]) -> np.ndarray | None:
        """Build a weighted TF-IDF user profile vector and return cosine scores across all movies."""
        self._ensure_fitted()
        assert self.feature_matrix is not None

        valid_items = [
            (self.movie_id_to_idx[int(mid)], float(r))
            for mid, r in user_ratings.items()
            if int(mid) in self.movie_id_to_idx
        ]
        if not valid_items:
            return None

        # Prefer positively rated movies; fall back to all rated movies if all ratings are low.
        liked_items = [(idx, r) for idx, r in valid_items if r >= self.min_rating_threshold]
        selected = liked_items if liked_items else valid_items

        indices = [idx for idx, _ in selected]
        weights = np.array(
            [max(0.25, r - 2.0) if liked_items else max(0.1, r / 5.0) for _, r in selected],
            dtype=np.float32,
        )

        profile_vec = self.feature_matrix[indices].T.dot(weights)
        profile_vec = np.asarray(profile_vec).reshape(1, -1)
        norm = np.linalg.norm(profile_vec)
        if norm == 0:
            return None
        profile_vec = profile_vec / norm

        scores = cosine_similarity(profile_vec, self.feature_matrix).ravel()
        return np.clip(scores, 0.0, 1.0)

    def score_all_for_user(self, user_ratings: dict[int, float]) -> pd.Series:
        """Compute content similarity scores (0..1) for every catalog movie given user ratings."""
        self._ensure_fitted()
        assert self.movies_df is not None

        scores = self._build_user_profile_scores(user_ratings)
        if scores is None:
            # Cold-start fallback: normalized weighted rating or popularity
            if "weighted_rating" in self.movies_df.columns:
                fallback = (self.movies_df["weighted_rating"] / 5.0).to_numpy(dtype=float)
            else:
                fallback = np.zeros(len(self.movies_df), dtype=float)
            return pd.Series(fallback, index=self.movies_df["movie_id"].to_numpy())

        return pd.Series(scores, index=self.movies_df["movie_id"].to_numpy())

    def recommend_for_user(
        self,
        user_ratings: dict[int, float],
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> pd.DataFrame:
        """Recommend movies matching a user's rated movie genres and metadata profile."""
        self._ensure_fitted()
        assert self.movies_df is not None

        scores = self.score_all_for_user(user_ratings)
        result = self.movies_df.copy()
        result["content_score"] = result["movie_id"].map(scores).astype(float)

        excluded_titles: set[str] | None = None
        if exclude_rated and user_ratings:
            rated_ids = {int(mid) for mid in user_ratings.keys()}
            excluded_titles = self._titles_for_movie_ids(rated_ids)
            result = result[~result["movie_id"].isin(rated_ids)]

        tie_breakers = [col for col in ["weighted_rating", "rating_count"] if col in result.columns]
        sort_cols = ["content_score", *tie_breakers]
        result = result.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        result = deduplicate_movie_recommendations(result, excluded_titles=excluded_titles)
        return result.head(top_n).reset_index(drop=True)

    def predict_rating(self, user_ratings: dict[int, float], movie_id: int) -> float:
        """Predict rating (1..5) for a movie via similarity-weighted user rating average."""
        self._ensure_fitted()
        assert self.movies_df is not None and self.similarity_matrix is not None

        mid = int(movie_id)
        if mid not in self.movie_id_to_idx:
            return self.global_mean_rating

        if mid in user_ratings:
            return float(user_ratings[mid])

        target_idx = self.movie_id_to_idx[mid]
        sims = self.similarity_matrix[target_idx]

        weighted_sum = 0.0
        sim_sum = 0.0
        for rated_mid, r in user_ratings.items():
            rated_idx = self.movie_id_to_idx.get(int(rated_mid))
            if rated_idx is None:
                continue
            sim = float(sims[rated_idx])
            if sim > 0.0:
                weighted_sum += sim * float(r)
                sim_sum += sim

        if sim_sum > 1e-8:
            pred = weighted_sum / sim_sum
        else:
            row = self.movies_df.iloc[target_idx]
            avg_r = float(row.get("avg_rating", 0.0))
            pred = avg_r if avg_r > 0 else self.global_mean_rating

        return float(np.clip(pred, 1.0, 5.0))

    def save(self, filepath: Path | str) -> Path:
        """Persist fitted recommender artifact with Joblib."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, filepath: Path | str) -> ContentBasedRecommender:
        """Load a persisted ContentBasedRecommender artifact."""
        return joblib.load(Path(filepath))
