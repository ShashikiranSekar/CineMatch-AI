"""Unit tests for MovieLens 100K data loading and preprocessing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_loader import (
    DEFAULT_DATA_DIR,
    DatasetNotFoundError,
    load_genres,
    load_movielens_100k,
    load_movies,
    load_ratings,
    load_users,
)
from src.preprocessing import (
    analyze_rating_distribution,
    clean_ratings,
    merge_movies_and_ratings,
    preprocess_dataset,
)


class TestDataLoader(unittest.TestCase):
    """Tests for loading the MovieLens 100K dataset."""

    def test_load_movielens_100k_counts(self) -> None:
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        self.assertEqual(len(raw["ratings"]), 100_000)
        self.assertEqual(len(raw["users"]), 943)
        self.assertEqual(len(raw["movies"]), 1_682)
        self.assertEqual(len(raw["genres"]), 19)

    def test_missing_dataset_raises_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(DatasetNotFoundError) as ctx:
                load_movielens_100k(Path(tmpdir))
            msg = str(ctx.exception)
            self.assertIn("https://grouplens.org/datasets/movielens/100k/", msg)
            self.assertIn("u.data", msg)

    def test_individual_loaders(self) -> None:
        genres = load_genres(DEFAULT_DATA_DIR)
        self.assertIn("Action", genres)
        self.assertIn("Sci-Fi", genres)

        ratings = load_ratings(DEFAULT_DATA_DIR)
        self.assertListEqual(
            list(ratings.columns),
            ["user_id", "movie_id", "rating", "timestamp"],
        )

        movies = load_movies(DEFAULT_DATA_DIR)
        self.assertIn("title", movies.columns)
        self.assertIn("Comedy", movies.columns)

        users = load_users(DEFAULT_DATA_DIR)
        self.assertListEqual(
            list(users.columns),
            ["user_id", "age", "gender", "occupation", "zip_code"],
        )


class TestPreprocessing(unittest.TestCase):
    """Tests for data cleaning, merging, and rating distribution analysis."""

    def test_clean_ratings_deduplicates_and_filters_invalid(self) -> None:
        sample = pd.DataFrame(
            {
                "user_id": [1, 1, 2, 3],
                "movie_id": [10, 10, 20, 30],
                "rating": [2, 5, 6, None],
                "timestamp": [100, 200, 300, 400],
            }
        )
        cleaned = clean_ratings(sample)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["rating"], 5.0)
        self.assertEqual(cleaned.iloc[0]["user_id"], 1)

    def test_clean_movies_and_merge(self) -> None:
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        processed = preprocess_dataset(raw)

        movies = processed["movies"]
        self.assertIn("genres_str", movies.columns)
        self.assertIn("release_year", movies.columns)
        self.assertIn("weighted_rating", movies.columns)
        self.assertFalse(movies["movie_id"].duplicated().any())

        merged = merge_movies_and_ratings(processed["ratings"], movies, processed["users"])
        self.assertEqual(len(merged), len(processed["ratings"]))
        self.assertIn("title", merged.columns)
        self.assertIn("occupation", merged.columns)

    def test_rating_distribution_statistics(self) -> None:
        raw = load_movielens_100k(DEFAULT_DATA_DIR)
        processed = preprocess_dataset(raw)
        dist = analyze_rating_distribution(
            processed["ratings"], total_catalog_movies=len(processed["movies"])
        )
        self.assertEqual(dist["total_ratings"], 100_000)
        self.assertEqual(dist["total_users"], 943)
        self.assertEqual(dist["total_movies_rated"], 1_682)
        self.assertGreater(dist["mean_rating"], 3.0)
        self.assertLess(dist["mean_rating"], 4.0)
        self.assertGreater(dist["sparsity"], 0.9)


if __name__ == "__main__":
    unittest.main()
