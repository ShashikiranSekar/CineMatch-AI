"""Unit tests for movie search, content-based filtering, and collaborative filtering."""

from __future__ import annotations

import unittest

from src.collaborative import CollaborativeFilteringRecommender
from src.content_based import ContentBasedRecommender, normalize_movie_title, search_movies
from src.data_loader import DEFAULT_DATA_DIR, load_movielens_100k
from src.preprocessing import preprocess_dataset


class TestSearchAndRecommendations(unittest.TestCase):
    """Tests for movie search, content-based, and collaborative filtering modules."""

    @classmethod
    def setUpClass(cls) -> None:
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        cls.data = preprocess_dataset(raw)
        cls.movies = cls.data["movies"]
        cls.ratings = cls.data["ratings"]

        cls.cb = ContentBasedRecommender().fit(cls.movies)
        cls.cf = CollaborativeFilteringRecommender(k_neighbors=30).fit(cls.ratings, cls.movies)

    def test_movie_search_by_title_and_genre(self) -> None:
        results = search_movies(self.movies, query="Star Wars", genre="Sci-Fi")
        self.assertFalse(results.empty)
        self.assertTrue(results["title"].str.contains("Star Wars", case=False).any())
        self.assertTrue((results["Sci-Fi"] == 1).all())

        comedy_results = search_movies(self.movies, genre="Comedy", top_n=15)
        self.assertEqual(len(comedy_results), 15)
        self.assertTrue((comedy_results["Comedy"] == 1).all())

    def test_content_based_similar_movies(self) -> None:
        # Movie ID 1 is Toy Story (1995) - Animation, Children's, Comedy
        recs = self.cb.recommend_similar(movie_id=1, top_n=10)
        self.assertEqual(len(recs), 10)
        self.assertNotIn(1, recs["movie_id"].tolist())
        self.assertTrue((recs["content_score"] > 0).all())
        # Top recommendations should share at least one genre with Toy Story
        top_genres = recs.iloc[0]["genres_str"]
        self.assertTrue(
            any(g in top_genres for g in ["Animation", "Children's", "Comedy"])
        )

    def test_collaborative_filtering_excludes_rated_movies(self) -> None:
        user_id = 1
        rated_ids = set(self.cf.get_user_rated_movies(user_id).keys())
        recs = self.cf.recommend(user_id=user_id, top_n=10, exclude_rated=True)
        self.assertEqual(len(recs), 10)
        self.assertTrue(rated_ids.isdisjoint(set(recs["movie_id"].tolist())))
        self.assertTrue(((recs["predicted_rating"] >= 1.0) & (recs["predicted_rating"] <= 5.0)).all())

    def test_collaborative_filtering_for_custom_session_ratings(self) -> None:
        session_ratings = {50: 5.0, 172: 5.0, 181: 4.5, 1: 4.0}
        recs = self.cf.recommend(user_ratings=session_ratings, top_n=10, exclude_rated=True)
        self.assertEqual(len(recs), 10)
        self.assertTrue(set(session_ratings.keys()).isdisjoint(set(recs["movie_id"].tolist())))

    def test_duplicate_chasing_amy_excluded_and_unique_titles(self) -> None:
        # Movie IDs 246 and 268 are both "Chasing Amy (1997)" in MovieLens 100K
        for target_id, sibling_id in ((246, 268), (268, 246)):
            recs = self.cb.recommend_similar(movie_id=target_id, top_n=15)
            self.assertEqual(len(recs), 15)
            rec_ids = recs["movie_id"].tolist()
            self.assertNotIn(target_id, rec_ids)
            self.assertNotIn(sibling_id, rec_ids)
            norm_titles = [normalize_movie_title(t) for t in recs["title"]]
            self.assertEqual(len(norm_titles), len(set(norm_titles)))

        # User profile rating one Chasing Amy record must not be recommended its duplicate-ID sibling
        user_recs = self.cb.recommend_for_user(user_ratings={246: 5.0}, top_n=20, exclude_rated=True)
        self.assertNotIn(246, user_recs["movie_id"].tolist())
        self.assertNotIn(268, user_recs["movie_id"].tolist())
        user_norm_titles = [normalize_movie_title(t) for t in user_recs["title"]]
        self.assertEqual(len(user_norm_titles), len(set(user_norm_titles)))

    def test_collaborative_simultaneous_user_id_and_user_ratings(self) -> None:
        user_id = 1
        hist = self.cf.get_user_rated_movies(user_id)
        # Pick an unseen movie to add and an existing rated movie (movie 1) to override
        unseen_id = next(mid for mid in self.movies["movie_id"] if int(mid) not in hist)
        overlay = {1: 1.0, int(unseen_id): 5.0}

        effective = self.cf.resolve_effective_ratings(user_id=user_id, user_ratings=overlay)
        self.assertEqual(len(effective), len(hist) + 1)
        self.assertEqual(effective[1], 1.0)
        self.assertEqual(effective[int(unseen_id)], 5.0)

        preds_merged = self.cf.predict_all_for_user(user_id=user_id, user_ratings=overlay)
        preds_guest_only = self.cf.predict_all_for_user(user_ratings=overlay)
        self.assertFalse((preds_merged == preds_guest_only).all())

        recs = self.cf.recommend(user_id=user_id, user_ratings=overlay, top_n=10, exclude_rated=True)
        self.assertEqual(len(recs), 10)
        rec_ids = set(recs["movie_id"].tolist())
        self.assertTrue(set(effective.keys()).isdisjoint(rec_ids))

    def test_collaborative_user_item_matrix_df(self) -> None:
        matrix_df = self.cf.get_user_item_matrix_df()
        self.assertEqual(matrix_df.shape, (943, 1682))
        user_1_ratings = self.cf.get_user_rated_movies(1)
        sample_mid, sample_val = next(iter(user_1_ratings.items()))
        self.assertEqual(float(matrix_df.loc[1, sample_mid]), sample_val)


if __name__ == "__main__":
    unittest.main()
