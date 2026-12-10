"""Unit tests for the Hybrid Recommendation Engine and cold-start fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.analytics import (
    build_genre_distribution_chart,
    build_rating_distribution_chart,
    get_genre_summary,
    get_highest_rated_movies,
    get_most_popular_movies,
    get_overview_metrics,
)
from src.content_based import normalize_movie_title
from src.data_loader import DEFAULT_DATA_DIR, load_movielens_100k
from src.evaluation import evaluate_models, run_benchmark_and_save_artifacts, train_test_split_per_user
from src.hybrid_recommender import HybridRecommender
from src.preprocessing import clean_movies, preprocess_dataset


class TestHybridRecommender(unittest.TestCase):
    """Tests for hybrid scoring, strategy switching, cold-start fallback, and persistence."""

    @classmethod
    def setUpClass(cls) -> None:
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        cls.data = preprocess_dataset(raw)
        cls.hybrid = HybridRecommender(
            content_weight=0.4,
            collaborative_weight=0.6,
        ).fit(cls.data["ratings"], cls.data["movies"])

    def test_hybrid_recommendations_for_existing_user(self) -> None:
        user_id = 10
        rated_ids = set(self.hybrid.collaborative_model.get_user_rated_movies(user_id).keys())
        recs = self.hybrid.recommend(user_id=user_id, top_n=10, strategy="hybrid")
        self.assertEqual(len(recs), 10)
        self.assertTrue(rated_ids.isdisjoint(set(recs["movie_id"].tolist())))
        self.assertIn("hybrid_score", recs.columns)
        self.assertTrue(recs["hybrid_score"].is_monotonic_decreasing)

    def test_hybrid_excludes_session_rated_movies(self) -> None:
        session_ratings = {1: 5.0, 50: 5.0, 127: 4.0, 258: 4.0}
        recs = self.hybrid.recommend(user_ratings=session_ratings, top_n=12, strategy="hybrid")
        self.assertEqual(len(recs), 12)
        self.assertTrue(set(session_ratings.keys()).isdisjoint(set(recs["movie_id"].tolist())))

    def test_unseen_user_cold_start_fallback(self) -> None:
        # User with no rating history and no seed movie falls back to weighted popular movies
        recs = self.hybrid.recommend(user_id=999999, user_ratings={}, top_n=10)
        self.assertEqual(len(recs), 10)
        self.assertEqual(recs.iloc[0]["strategy_used"], "popular_fallback")

        # Unseen user with a seed movie falls back to content-based similarity
        seed_recs = self.hybrid.recommend(
            user_id=999999,
            user_ratings={},
            seed_movie_id=50,
            top_n=10,
        )
        self.assertEqual(len(seed_recs), 10)
        self.assertNotIn(50, seed_recs["movie_id"].tolist())
        self.assertEqual(seed_recs.iloc[0]["strategy_used"], "content_cold_start_fallback")

    def test_strategy_selection_and_model_serialization(self) -> None:
        session_ratings = {50: 5.0, 181: 5.0}
        for strategy in ("hybrid", "content", "collaborative"):
            recs = self.hybrid.recommend(
                user_ratings=session_ratings,
                top_n=5,
                strategy=strategy,
            )
            self.assertEqual(len(recs), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "hybrid_model.joblib"
            self.hybrid.save(model_path)
            loaded = HybridRecommender.load(model_path)
            recs_loaded = loaded.recommend(user_ratings=session_ratings, top_n=5, strategy="hybrid")
            self.assertEqual(len(recs_loaded), 5)

    def test_analytics_and_leak_free_evaluation(self) -> None:
        overview = get_overview_metrics(
            self.data["ratings"], self.data["movies"], self.data["users"]
        )
        self.assertEqual(overview["total_movies"], 1682)
        self.assertEqual(overview["total_users"], 943)
        self.assertEqual(overview["total_ratings"], 100000)

        popular = get_most_popular_movies(self.data["movies"], top_n=5)
        self.assertEqual(len(popular), 5)

        top_rated = get_highest_rated_movies(self.data["movies"], min_ratings=50, top_n=5)
        self.assertTrue((top_rated["rating_count"] >= 50).all())

        genre_summary = get_genre_summary(self.data["movies"], self.data["genres"])
        self.assertFalse(genre_summary.empty)
        self.assertIsNotNone(build_rating_distribution_chart(self.data["ratings"]))
        self.assertIsNotNone(build_genre_distribution_chart(genre_summary))

        # Verify train/test split has zero (user_id, movie_id) overlap and evaluation computes valid metrics
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        base_movies = clean_movies(raw["movies"], raw["genres"])
        train_df, test_df = train_test_split_per_user(self.data["ratings"], test_ratio=0.2, random_state=42)
        train_pairs = set(zip(train_df["user_id"], train_df["movie_id"]))
        test_pairs = set(zip(test_df["user_id"], test_df["movie_id"]))
        self.assertTrue(train_pairs.isdisjoint(test_pairs))

        report = evaluate_models(
            train_ratings=train_df,
            test_ratings=test_df,
            base_movies_df=base_movies,
            k=5,
            max_ranking_users=25,
        )
        self.assertEqual(len(report["metrics"]), 3)
        for row in report["metrics"]:
            self.assertGreater(row["RMSE"], 0.0)
            self.assertGreater(row["MAE"], 0.0)
            self.assertGreaterEqual(row["Precision@5"], 0.0)
            self.assertGreaterEqual(row["Recall@5"], 0.0)

    def test_content_strategy_with_seed_movie_and_user_ratings(self) -> None:
        # Regression: seed_movie_id=50 with user_ratings={181: 5.0} must exclude 50 & 181 and blend both
        recs = self.hybrid.recommend(
            user_ratings={181: 5.0},
            seed_movie_id=50,
            strategy="content",
            top_n=10,
        )
        self.assertEqual(len(recs), 10)
        rec_ids = recs["movie_id"].tolist()
        self.assertNotIn(50, rec_ids)
        self.assertNotIn(181, rec_ids)

        recs_no_seed = self.hybrid.recommend(
            user_ratings={181: 5.0},
            seed_movie_id=None,
            strategy="content",
            top_n=10,
        )
        self.assertNotEqual(recs["content_score"].tolist(), recs_no_seed["content_score"].tolist())

        # Existing user_id + seed_movie_id must also incorporate user profile and exclude historical ratings
        user_rated = set(self.hybrid.collaborative_model.get_user_rated_movies(1).keys())
        recs_uid_seed = self.hybrid.recommend(
            user_id=1,
            seed_movie_id=50,
            strategy="content",
            top_n=10,
        )
        self.assertEqual(len(recs_uid_seed), 10)
        self.assertNotIn(50, recs_uid_seed["movie_id"].tolist())
        self.assertTrue(user_rated.isdisjoint(set(recs_uid_seed["movie_id"].tolist())))

    def test_hybrid_simultaneous_user_id_and_user_ratings_and_predict_rating(self) -> None:
        hist = self.hybrid.collaborative_model.get_user_rated_movies(1)
        unseen_id = int(next(mid for mid in self.data["movies"]["movie_id"] if int(mid) not in hist))
        overlay = {unseen_id: 5.0}

        recs_combined = self.hybrid.recommend(
            user_id=1,
            user_ratings=overlay,
            strategy="hybrid",
            top_n=10,
        )
        recs_guest_only = self.hybrid.recommend(
            user_ratings=overlay,
            strategy="hybrid",
            top_n=10,
        )
        rec_ids = set(recs_combined["movie_id"].tolist())
        self.assertTrue(set(hist.keys()).isdisjoint(rec_ids))
        self.assertNotIn(unseen_id, rec_ids)
        self.assertNotEqual(recs_combined["movie_id"].tolist(), recs_guest_only["movie_id"].tolist())

        # Duplicate title exclusion in hybrid recommendations
        dup_recs = self.hybrid.recommend(user_ratings={246: 5.0}, strategy="hybrid", top_n=15)
        self.assertNotIn(246, dup_recs["movie_id"].tolist())
        self.assertNotIn(268, dup_recs["movie_id"].tolist())
        norm_titles = [normalize_movie_title(t) for t in dup_recs["title"]]
        self.assertEqual(len(norm_titles), len(set(norm_titles)))

        # predict_rating warm & cold-start paths
        warm_pred = self.hybrid.predict_rating(movie_id=50, user_id=1, content_weight=0.3, collaborative_weight=0.7)
        cold_pred = self.hybrid.predict_rating(movie_id=50, user_id=999999)
        self.assertTrue(1.0 <= warm_pred <= 5.0)
        self.assertTrue(1.0 <= cold_pred <= 5.0)

    def test_clean_model_and_evaluation_regeneration_creates_models_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fresh_models_dir = Path(tmpdir) / "nested" / "models"
            self.assertFalse(fresh_models_dir.exists())

            report = run_benchmark_and_save_artifacts(
                data_dir=DEFAULT_DATA_DIR,
                models_dir=fresh_models_dir,
                use_official_u1_split=True,
                save_component_models=False,
            )
            self.assertTrue(fresh_models_dir.is_dir())
            self.assertTrue((fresh_models_dir / "hybrid_recommender.joblib").is_file())
            self.assertTrue((fresh_models_dir / "evaluation_results.json").is_file())
            self.assertTrue((fresh_models_dir / "evaluation_comparison.png").is_file())
            self.assertEqual(len(report["metrics"]), 3)


if __name__ == "__main__":
    unittest.main()
