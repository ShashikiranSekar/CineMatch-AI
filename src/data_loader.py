"""Data loading utilities for the MovieLens 100K dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ml-100k"
DATASET_URL = "https://grouplens.org/datasets/movielens/100k/"

REQUIRED_FILES = ("u.data", "u.item", "u.user", "u.genre")

DEFAULT_GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the MovieLens 100K dataset or required files are missing."""


def _build_missing_dataset_message(data_dir: Path, missing_files: list[str]) -> str:
    missing_str = ", ".join(missing_files)
    return (
        f"MovieLens 100K dataset files missing in '{data_dir}': {missing_str}.\n"
        f"Please download the official MovieLens 100K dataset from:\n"
        f"  {DATASET_URL}\n"
        f"Extract the archive and place the files (u.data, u.item, u.user, u.genre) "
        f"inside '{DEFAULT_DATA_DIR}'."
    )


def validate_dataset_files(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    required_files: tuple[str, ...] = REQUIRED_FILES,
) -> Path:
    """Validate that the dataset directory and required files exist."""
    resolved_dir = Path(data_dir)
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise DatasetNotFoundError(
            _build_missing_dataset_message(resolved_dir, list(required_files))
        )

    missing = [fname for fname in required_files if not (resolved_dir / fname).is_file()]
    if missing:
        raise DatasetNotFoundError(_build_missing_dataset_message(resolved_dir, missing))

    return resolved_dir


def load_genres(data_dir: Path | str = DEFAULT_DATA_DIR) -> list[str]:
    """Load the ordered list of genres from ``u.genre``."""
    resolved_dir = validate_dataset_files(data_dir, ("u.genre",))
    genre_path = resolved_dir / "u.genre"

    genres_df = pd.read_csv(
        genre_path,
        sep="|",
        names=["genre", "genre_id"],
        encoding="latin-1",
    ).dropna(subset=["genre"])

    if genres_df.empty:
        return list(DEFAULT_GENRES)

    genres_df["genre_id"] = genres_df["genre_id"].astype(int)
    genres_df = genres_df.sort_values("genre_id")
    return genres_df["genre"].astype(str).str.strip().tolist()


def load_ratings(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    filename: str = "u.data",
) -> pd.DataFrame:
    """Load user-movie ratings from ``u.data`` or a compatible split file."""
    resolved_dir = validate_dataset_files(data_dir, (filename,))
    ratings_path = resolved_dir / filename

    return pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )


def load_movies(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load movie metadata and one-hot genre columns from ``u.item``."""
    resolved_dir = validate_dataset_files(data_dir, ("u.item", "u.genre"))
    genres = load_genres(resolved_dir)
    columns = [
        "movie_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        *genres,
    ]

    return pd.read_csv(
        resolved_dir / "u.item",
        sep="|",
        header=None,
        names=columns,
        encoding="latin-1",
    )


def load_users(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load user demographic metadata from ``u.user``."""
    resolved_dir = validate_dataset_files(data_dir, ("u.user",))
    return pd.read_csv(
        resolved_dir / "u.user",
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )


def load_movielens_100k(data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Load all core MovieLens 100K tables and genre definitions.

    Returns a dictionary containing:
        - ``ratings``: DataFrame of user ratings
        - ``movies``: DataFrame of movie titles, metadata, and genre indicators
        - ``users``: DataFrame of user demographics
        - ``genres``: Ordered list of genre column names
    """
    resolved_dir = validate_dataset_files(data_dir)
    genres = load_genres(resolved_dir)
    ratings = load_ratings(resolved_dir)
    movies = load_movies(resolved_dir)
    users = load_users(resolved_dir)

    return {
        "ratings": ratings,
        "movies": movies,
        "users": users,
        "genres": genres,
    }
