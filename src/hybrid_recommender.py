"""Hybrid Movie Recommendation Engine combining Content-Based and Collaborative Filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from src.collaborative import CollaborativeFilteringRecommender
from src.content_based import (
    ContentBasedRecommender,
    deduplicate_movie_recommendations,
)


StrategyType = Literal["hybrid", "content", "collaborative"]


class HybridRecommender:
    """Weighted Hybrid Movie Recommender with cold-start fallback."""

    def __init__(
        self,
        content_weight: float = 0.4,
        collaborative_weight: float = 0.6,
        min_rating_count: int = 10,
        content_model: ContentBasedRecommender | None = None,
        collaborative_model: CollaborativeFilteringRecommender | None = None,
    ) -> None:
        if content_weight < 0 or collaborative_weight < 0:
            raise ValueError("Weights must be non-negative.")
        total = content_weight + collaborative_weight
        if total <= 0:
            raise ValueError("At least one model weight must be positive.")

        self.content_weight = float(content_weight / total)
        self.collaborative_weight = float(collaborative_weight / total)
        self.min_rating_count = int(min_rating_count)

        self.content_model = content_model or ContentBasedRecommender()
        self.collaborative_model = collaborative_model or CollaborativeFilteringRecommender()
        self.movies_df: pd.DataFrame | None = None
        self.is_fitted: bool = False

    def fit(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
    ) -> HybridRecommender:
        """Fit both Content-Based and Collaborative Filtering components."""
        self.movies_df = movies_df.sort_values("movie_id").reset_index(drop=True).copy()
        self.content_model.fit(self.movies_df)
        self.collaborative_model.fit(ratings_df, self.movies_df)
        self.is_fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self.is_fitted or self.movies_df is None:
            raise RuntimeError("HybridRecommender must be fitted before generating recommendations.")

    @staticmethod
    def _normalize_weights(content_w: float, collab_w: float) -> tuple[float, float]:
        if content_w < 0 or collab_w < 0:
            raise ValueError("Recommendation weights must be non-negative.")
        total = content_w + collab_w
        if total <= 0:
            raise ValueError("At least one weight must be positive.")
        return float(content_w / total), float(collab_w / total)

    def _resolve_user_ratings(
        self,
        user_id: int | None,
        user_ratings: dict[int, float] | None,
    ) -> dict[int, float]:
        return self.collaborative_model.resolve_effective_ratings(
            user_id=user_id,
            user_ratings=user_ratings,
        )

    def _compute_content_scores(
        self,
        effective_ratings: dict[int, float],
        seed_movie_id: int | None,
    ) -> pd.Series:
        profile_scores = self.content_model.score_all_for_user(effective_ratings)
        if seed_movie_id is not None and int(seed_movie_id) in self.content_model.movie_id_to_idx:
            assert self.content_model.similarity_matrix is not None
            seed_idx = self.content_model.movie_id_to_idx[int(seed_movie_id)]
            seed_sims = pd.Series(
                self.content_model.similarity_matrix[seed_idx],
                index=self.content_model.movies_df["movie_id"].to_numpy(),
            )
            return 0.5 * seed_sims + 0.5 * profile_scores
        return profile_scores

    def _popular_fallback(
        self,
        top_n: int,
        exclude_ids: set[int],
    ) -> pd.DataFrame:
        assert self.movies_df is not None
        df = self.movies_df.copy()
        excluded_titles = self.content_model._titles_for_movie_ids(exclude_ids)
        if exclude_ids:
            df = df[~df["movie_id"].isin(exclude_ids)]

        if "rating_count" in df.columns and self.min_rating_count > 0:
            filtered = df[df["rating_count"] >= self.min_rating_count]
            if len(filtered) >= top_n:
                df = filtered

        score_col = "weighted_rating" if "weighted_rating" in df.columns else "avg_rating"
        if score_col in df.columns:
            max_score = max(float(df[score_col].max()), 1.0)
            df["hybrid_score"] = (df[score_col] / max_score).clip(0.0, 1.0)
            df["predicted_rating"] = df[score_col].clip(1.0, 5.0)
        else:
            df["hybrid_score"] = 0.0
            df["predicted_rating"] = 3.5

        df["content_score"] = 0.0
        df["cf_score"] = 0.0
        df["strategy_used"] = "popular_fallback"

        sort_cols = [c for c in ["weighted_rating", "rating_count", "avg_rating"] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        df = deduplicate_movie_recommendations(df, excluded_titles=excluded_titles)
        return df.head(top_n).reset_index(drop=True)

    def recommend(
        self,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
        seed_movie_id: int | None = None,
        top_n: int = 10,
        strategy: StrategyType = "hybrid",
        content_weight: float | None = None,
        collaborative_weight: float | None = None,
        exclude_rated: bool = True,
        min_rating_count: int | None = None,
    ) -> pd.DataFrame:
        """Generate top-N recommendations using Hybrid, Content-Based, or Collaborative strategy."""
        self._ensure_fitted()
        assert self.movies_df is not None

        if strategy not in ("hybrid", "content", "collaborative"):
            raise ValueError(
                f"Invalid strategy '{strategy}'. Choose from 'hybrid', 'content', or 'collaborative'."
            )

        effective_ratings = self._resolve_user_ratings(user_id=user_id, user_ratings=user_ratings)
        excluded_ids = set(effective_ratings.keys()) if exclude_rated else set()
        if seed_movie_id is not None:
            excluded_ids.add(int(seed_movie_id))
        excluded_titles = self.content_model._titles_for_movie_ids(excluded_ids)

        min_count = self.min_rating_count if min_rating_count is None else int(min_rating_count)

        # Cold-start check: brand new user with no rating history
        has_ratings = len(effective_ratings) > 0
        if not has_ratings:
            if seed_movie_id is not None:
                recs = self.content_model.recommend_similar(
                    movie_id=int(seed_movie_id),
                    top_n=top_n,
                    exclude_movie_ids=excluded_ids,
                    min_rating_count=min_count,
                )
                recs["cf_score"] = 0.0
                recs["predicted_rating"] = recs.get("weighted_rating", 3.5)
                recs["hybrid_score"] = recs["content_score"]
                recs["strategy_used"] = "content_cold_start_fallback"
                return recs
            return self._popular_fallback(top_n=top_n, exclude_ids=excluded_ids)

        if strategy == "content":
            content_scores = self._compute_content_scores(effective_ratings, seed_movie_id)
            result = self.movies_df.copy()
            result["content_score"] = result["movie_id"].map(content_scores).astype(float)

            if excluded_ids:
                result = result[~result["movie_id"].isin(excluded_ids)]

            if min_count > 0 and "rating_count" in result.columns:
                filtered = result[result["rating_count"] >= min_count]
                if len(filtered) >= top_n:
                    result = filtered

            sort_cols = ["content_score"]
            if "weighted_rating" in result.columns:
                sort_cols.append("weighted_rating")
            if "rating_count" in result.columns:
                sort_cols.append("rating_count")

            result = result.sort_values(sort_cols, ascending=[False] * len(sort_cols))
            result = deduplicate_movie_recommendations(result, excluded_titles=excluded_titles)
            recs = result.head(top_n).reset_index(drop=True)
            recs["cf_score"] = 0.0
            recs["predicted_rating"] = [
                self.content_model.predict_rating(effective_ratings, int(mid))
                for mid in recs["movie_id"]
            ]
            recs["hybrid_score"] = recs["content_score"]
            recs["strategy_used"] = "content"
            return recs

        if strategy == "collaborative":
            recs = self.collaborative_model.recommend(
                user_id=user_id,
                user_ratings=user_ratings,
                top_n=top_n + (2 if seed_movie_id is not None else 0),
                exclude_rated=exclude_rated,
                min_rating_count=min_count,
            )
            if seed_movie_id is not None:
                recs = recs[recs["movie_id"] != int(seed_movie_id)]
                recs = deduplicate_movie_recommendations(
                    recs,
                    excluded_titles=self.content_model._titles_for_movie_ids({int(seed_movie_id)}),
                )
            recs = recs.head(top_n).reset_index(drop=True)
            recs["content_score"] = 0.0
            recs["hybrid_score"] = recs["cf_score"]
            recs["strategy_used"] = "collaborative"
            return recs

        # Hybrid strategy: combine normalized content and collaborative scores
        cw, cf_w = self._normalize_weights(
            self.content_weight if content_weight is None else content_weight,
            self.collaborative_weight if collaborative_weight is None else collaborative_weight,
        )

        content_scores = self._compute_content_scores(effective_ratings, seed_movie_id)

        cf_preds = self.collaborative_model.predict_all_for_user(
            user_id=user_id,
            user_ratings=user_ratings,
        )
        cf_scores = ((cf_preds - 1.0) / 4.0).clip(0.0, 1.0)

        result = self.movies_df.copy()
        result["content_score"] = result["movie_id"].map(content_scores).astype(float)
        result["predicted_rating"] = result["movie_id"].map(cf_preds).astype(float)
        result["cf_score"] = result["movie_id"].map(cf_scores).astype(float)
        result["hybrid_score"] = (
            cw * result["content_score"] + cf_w * result["cf_score"]
        ).astype(float)
        result["strategy_used"] = "hybrid"

        if excluded_ids:
            result = result[~result["movie_id"].isin(excluded_ids)]

        if min_count > 0 and "rating_count" in result.columns:
            filtered = result[result["rating_count"] >= min_count]
            if len(filtered) >= top_n:
                result = filtered

        sort_cols = ["hybrid_score"]
        if "weighted_rating" in result.columns:
            sort_cols.append("weighted_rating")
        if "rating_count" in result.columns:
            sort_cols.append("rating_count")

        result = result.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        result = deduplicate_movie_recommendations(result, excluded_titles=excluded_titles)
        return result.head(top_n).reset_index(drop=True)

    def predict_rating(
        self,
        movie_id: int,
        user_id: int | None = None,
        user_ratings: dict[int, float] | None = None,
        content_weight: float | None = None,
        collaborative_weight: float | None = None,
    ) -> float:
        """Predict a 1..5 rating using weighted Content-Based and Collaborative predictions."""
        self._ensure_fitted()
        effective_ratings = self._resolve_user_ratings(user_id=user_id, user_ratings=user_ratings)
        if not effective_ratings:
            assert self.movies_df is not None
            row = self.movies_df[self.movies_df["movie_id"] == int(movie_id)]
            if not row.empty and float(row.iloc[0].get("weighted_rating", 0.0)) > 0:
                return float(row.iloc[0]["weighted_rating"])
            return self.collaborative_model.global_mean

        cw, cf_w = self._normalize_weights(
            self.content_weight if content_weight is None else content_weight,
            self.collaborative_weight if collaborative_weight is None else collaborative_weight,
        )
        cb_pred = self.content_model.predict_rating(effective_ratings, int(movie_id))
        cf_pred = self.collaborative_model.predict_rating(
            movie_id=int(movie_id),
            user_id=user_id,
            user_ratings=user_ratings,
        )
        hybrid_pred = cw * cb_pred + cf_w * cf_pred
        return float(np.clip(hybrid_pred, 1.0, 5.0))

    def save(self, filepath: Path | str) -> Path:
        """Persist fitted hybrid recommender artifact with Joblib."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, filepath: Path | str) -> HybridRecommender:
        """Load a persisted HybridRecommender artifact."""
        return joblib.load(Path(filepath))
