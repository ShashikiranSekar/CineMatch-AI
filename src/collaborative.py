"""User-Based Collaborative Filtering Recommendation Engine."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.content_based import deduplicate_movie_recommendations, normalize_movie_title


class CollaborativeFilteringRecommender:
    """Mean-centered User-Based Collaborative Filtering using Scikit-learn cosine similarity."""

    def __init__(
        self,
        k_neighbors: int = 35,
        similarity_shrinkage: float = 2.0,
        min_common_items: int = 1,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.similarity_shrinkage = float(similarity_shrinkage)
        self.min_common_items = int(min_common_items)

        self.movies_df: pd.DataFrame | None = None
        self.user_id_to_idx: dict[int, int] = {}
        self.idx_to_user_id: dict[int, int] = {}
        self.movie_id_to_idx: dict[int, int] = {}
        self.idx_to_movie_id: dict[int, int] = {}

        self.rating_matrix: csr_matrix | None = None
        self.centered_matrix: csr_matrix | None = None
        self.binary_matrix: csr_matrix | None = None
        self.user_similarity_matrix: np.ndarray | None = None

        self.user_means: np.ndarray | None = None
        self.movie_means: np.ndarray | None = None
        self.movie_counts: np.ndarray | None = None
        self.global_mean: float = 3.5

    def fit(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
    ) -> CollaborativeFilteringRecommender:
        """Construct the user-movie rating matrix and compute user-user similarities."""
        if ratings_df.empty or movies_df.empty:
            raise ValueError("Cannot fit CollaborativeFilteringRecommender on empty data.")

        self.movies_df = movies_df.sort_values("movie_id").reset_index(drop=True).copy()

        unique_users = np.sort(ratings_df["user_id"].unique().astype(int))
        unique_movies = self.movies_df["movie_id"].to_numpy(dtype=int)

        self.user_id_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
        self.idx_to_user_id = {idx: uid for uid, idx in self.user_id_to_idx.items()}
        self.movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(unique_movies)}
        self.idx_to_movie_id = {idx: mid for mid, idx in self.movie_id_to_idx.items()}

        valid_ratings = ratings_df[ratings_df["movie_id"].isin(self.movie_id_to_idx)].copy()
        row_idx = valid_ratings["user_id"].map(self.user_id_to_idx).to_numpy(dtype=int)
        col_idx = valid_ratings["movie_id"].map(self.movie_id_to_idx).to_numpy(dtype=int)
        values = valid_ratings["rating"].to_numpy(dtype=np.float32)

        n_users = len(unique_users)
        n_movies = len(unique_movies)

        self.rating_matrix = csr_matrix(
            (values, (row_idx, col_idx)),
            shape=(n_users, n_movies),
            dtype=np.float32,
        )
        self.binary_matrix = csr_matrix(
            (np.ones_like(values, dtype=np.float32), (row_idx, col_idx)),
            shape=(n_users, n_movies),
            dtype=np.float32,
        )

        self.global_mean = float(values.mean()) if len(values) > 0 else 3.5

        user_sums = np.asarray(self.rating_matrix.sum(axis=1)).ravel()
        user_counts = np.asarray(self.binary_matrix.sum(axis=1)).ravel()
        self.user_means = np.where(
            user_counts > 0,
            user_sums / np.maximum(user_counts, 1.0),
            self.global_mean,
        ).astype(np.float32)

        movie_sums = np.asarray(self.rating_matrix.sum(axis=0)).ravel()
        self.movie_counts = np.asarray(self.binary_matrix.sum(axis=0)).ravel().astype(np.float32)
        self.movie_means = np.where(
            self.movie_counts > 0,
            movie_sums / np.maximum(self.movie_counts, 1.0),
            self.global_mean,
        ).astype(np.float32)

        # Mean-center only observed entries so unrated cells stay zero in sparse format.
        centered_values = values - self.user_means[row_idx]
        self.centered_matrix = csr_matrix(
            (centered_values, (row_idx, col_idx)),
            shape=(n_users, n_movies),
            dtype=np.float32,
        )

        self.user_similarity_matrix = cosine_similarity(self.centered_matrix).astype(np.float32)
        np.fill_diagonal(self.user_similarity_matrix, 0.0)
        return self

    def _ensure_fitted(self) -> None:
        if (
            self.movies_df is None
            or self.rating_matrix is None
            or self.centered_matrix is None
            or self.binary_matrix is None
            or self.user_similarity_matrix is None
            or self.user_means is None
            or self.movie_means is None
        ):
            raise RuntimeError("CollaborativeFilteringRecommender must be fitted before prediction.")

    def get_user_item_matrix_df(self) -> pd.DataFrame:
        """Return the user-movie rating matrix as a DataFrame (users x movies)."""
        self._ensure_fitted()
        assert self.rating_matrix is not None

        user_ids = [self.idx_to_user_id[i] for i in range(len(self.idx_to_user_id))]
        movie_ids = [self.idx_to_movie_id[j] for j in range(len(self.idx_to_movie_id))]
        return pd.DataFrame(
            self.rating_matrix.toarray(),
            index=user_ids,
            columns=movie_ids,
        )

    def get_user_rated_movies(self, user_id: int) -> dict[int, float]:
        """Return ``{movie_id: rating}`` for a known training user."""
        self._ensure_fitted()
        assert self.rating_matrix is not None

        uid = int(user_id)
        if uid not in self.user_id_to_idx:
            return {}
        u_idx = self.user_id_to_idx[uid]
        row = self.rating_matrix.getrow(u_idx)
        return {
            self.idx_to_movie_id[int(col)]: float(val)
            for col, val in zip(row.indices, row.data)
        }

    def resolve_effective_ratings(
        self,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
    ) -> dict[int, float]:
        """Merge known ``user_id`` ratings with explicit ``user_ratings`` (session takes precedence)."""
        merged: dict[int, float] = {}
        if user_id is not None and int(user_id) in self.user_id_to_idx:
            merged.update(self.get_user_rated_movies(int(user_id)))
        if user_ratings:
            merged.update({int(mid): float(r) for mid, r in user_ratings.items()})
        return merged

    def _compute_neighbor_weights_for_known_user(self, user_id: int) -> tuple[float, np.ndarray]:
        assert self.user_similarity_matrix is not None and self.user_means is not None
        u_idx = self.user_id_to_idx[int(user_id)]
        sims = self.user_similarity_matrix[u_idx].copy()
        return float(self.user_means[u_idx]), sims

    def _compute_neighbor_weights_for_ratings(
        self,
        user_ratings: dict[int, float],
        exclude_user_id: int | None = None,
    ) -> tuple[float, np.ndarray] | None:
        assert (
            self.centered_matrix is not None
            and self.binary_matrix is not None
            and self.rating_matrix is not None
        )

        valid_pairs = [
            (self.movie_id_to_idx[int(mid)], float(r))
            for mid, r in user_ratings.items()
            if int(mid) in self.movie_id_to_idx
        ]
        if not valid_pairs:
            return None

        cols = np.array([c for c, _ in valid_pairs], dtype=int)
        vals = np.array([r for _, r in valid_pairs], dtype=np.float32)
        user_mean = float(vals.mean())

        # If all ratings match the user's own mean (e.g. a single rating or identical scores),
        # fall back to raw centered-from-global-mean similarity so neighbors can still be matched.
        centered_vals = vals - user_mean
        if np.allclose(centered_vals, 0.0):
            centered_vals = vals - self.global_mean
            if np.allclose(centered_vals, 0.0):
                centered_vals = np.ones_like(vals) * 0.1

        n_movies = self.rating_matrix.shape[1]
        user_vec = csr_matrix(
            (centered_vals, (np.zeros(len(cols), dtype=int), cols)),
            shape=(1, n_movies),
            dtype=np.float32,
        )
        sims = cosine_similarity(user_vec, self.centered_matrix).ravel().astype(np.float32)

        if self.min_common_items > 1:
            user_bin = csr_matrix(
                (np.ones(len(cols), dtype=np.float32), (np.zeros(len(cols), dtype=int), cols)),
                shape=(1, n_movies),
                dtype=np.float32,
            )
            overlap = (self.binary_matrix @ user_bin.T).toarray().ravel()
            sims = np.where(overlap >= self.min_common_items, sims, 0.0)

        if exclude_user_id is not None and int(exclude_user_id) in self.user_id_to_idx:
            sims[self.user_id_to_idx[int(exclude_user_id)]] = 0.0

        return user_mean, sims

    def _predict_scores_from_weights(
        self,
        user_mean: float,
        sims: np.ndarray,
    ) -> np.ndarray:
        assert (
            self.centered_matrix is not None
            and self.binary_matrix is not None
            and self.movie_means is not None
        )

        positive_mask = sims > 0
        if not np.any(positive_mask):
            return np.clip(self.movie_means.copy(), 1.0, 5.0)

        filtered_sims = np.where(positive_mask, sims, 0.0).astype(np.float32)
        if self.k_neighbors > 0 and np.count_nonzero(filtered_sims) > self.k_neighbors:
            top_k_idx = np.argpartition(filtered_sims, -self.k_neighbors)[-self.k_neighbors :]
            top_sims = np.zeros_like(filtered_sims)
            top_sims[top_k_idx] = filtered_sims[top_k_idx]
            filtered_sims = top_sims

        numerators = np.asarray(filtered_sims @ self.centered_matrix).ravel()
        denominators = np.asarray(np.abs(filtered_sims) @ self.binary_matrix).ravel()

        has_support = denominators > 1e-8
        preds = np.where(
            has_support,
            user_mean + numerators / (denominators + self.similarity_shrinkage),
            self.movie_means,
        )
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_all_for_user(
        self,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
    ) -> pd.Series:
        """Predict ratings (1..5) for every catalog movie for a user ID or custom rating dict."""
        self._ensure_fitted()
        assert self.movies_df is not None and self.movie_means is not None

        if user_ratings is not None and len(user_ratings) > 0:
            effective_ratings = self.resolve_effective_ratings(
                user_id=user_id,
                user_ratings=user_ratings,
            )
            computed = self._compute_neighbor_weights_for_ratings(
                effective_ratings,
                exclude_user_id=user_id,
            )
            if computed is None:
                preds = np.clip(self.movie_means.copy(), 1.0, 5.0)
            else:
                user_mean, sims = computed
                preds = self._predict_scores_from_weights(user_mean, sims)
        elif user_id is not None and int(user_id) in self.user_id_to_idx:
            user_mean, sims = self._compute_neighbor_weights_for_known_user(int(user_id))
            preds = self._predict_scores_from_weights(user_mean, sims)
        else:
            # Cold-start user with no ratings
            preds = np.clip(self.movie_means.copy(), 1.0, 5.0)

        return pd.Series(preds, index=self.movies_df["movie_id"].to_numpy())

    def predict_rating(
        self,
        movie_id: int,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
    ) -> float:
        """Predict a single rating (1..5) for a user-movie pair."""
        self._ensure_fitted()
        assert self.movie_means is not None

        mid = int(movie_id)
        if mid not in self.movie_id_to_idx:
            return self.global_mean

        if user_ratings is not None and mid in user_ratings:
            return float(user_ratings[mid])

        preds = self.predict_all_for_user(user_id=user_id, user_ratings=user_ratings)
        return float(preds.get(mid, self.global_mean))

    def recommend(
        self,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
        top_n: int = 10,
        exclude_rated: bool = True,
        min_rating_count: int = 10,
    ) -> pd.DataFrame:
        """Generate top-N collaborative filtering movie recommendations."""
        self._ensure_fitted()
        assert self.movies_df is not None

        preds = self.predict_all_for_user(user_id=user_id, user_ratings=user_ratings)
        result = self.movies_df.copy()
        result["predicted_rating"] = result["movie_id"].map(preds).astype(float)
        result["cf_score"] = ((result["predicted_rating"] - 1.0) / 4.0).clip(0.0, 1.0)

        excluded_titles: set[str] | None = None
        if exclude_rated:
            excluded_ids = set(
                self.resolve_effective_ratings(
                    user_id=user_id,
                    user_ratings=user_ratings,
                ).keys()
            )
            if excluded_ids:
                excluded_titles = {
                    normalize_movie_title(self.movies_df.iloc[self.movie_id_to_idx[mid]]["title"])
                    for mid in excluded_ids
                    if mid in self.movie_id_to_idx
                }
                result = result[~result["movie_id"].isin(excluded_ids)]

        if min_rating_count > 0 and "rating_count" in result.columns:
            filtered = result[result["rating_count"] >= int(min_rating_count)]
            if len(filtered) >= top_n:
                result = filtered

        sort_cols = ["predicted_rating"]
        if "rating_count" in result.columns:
            sort_cols.append("rating_count")
        result = result.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        result = deduplicate_movie_recommendations(result, excluded_titles=excluded_titles)
        return result.head(top_n).reset_index(drop=True)

    def save(self, filepath: Path | str) -> Path:
        """Persist fitted collaborative filtering model with Joblib."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, filepath: Path | str) -> CollaborativeFilteringRecommender:
        """Load a persisted CollaborativeFilteringRecommender artifact."""
        return joblib.load(Path(filepath))
