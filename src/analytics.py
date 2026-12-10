"""Analytics computation and interactive Plotly visualizations for CineMatch AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def apply_cinema_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    """Apply a consistent dark cinema-themed layout to Plotly figures."""
    fig.update_layout(
        title={"text": title, "font": {"size": 17, "color": "#F8FAFC"}},
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font={"color": "#E2E8F0", "family": "Inter, Segoe UI, sans-serif"},
        height=height,
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
    )
    return fig


def get_overview_metrics(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    users_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute top-level KPI metrics for the analytics dashboard."""
    total_movies = int(len(movies_df))
    total_users = int(len(users_df)) if not users_df.empty else int(ratings_df["user_id"].nunique())
    total_ratings = int(len(ratings_df))
    avg_rating = float(ratings_df["rating"].mean()) if total_ratings > 0 else 0.0
    sparsity = (
        1.0 - (total_ratings / max(1, total_users * total_movies))
        if total_movies > 0 and total_users > 0
        else 1.0
    )

    return {
        "total_movies": total_movies,
        "total_users": total_users,
        "total_ratings": total_ratings,
        "avg_movie_rating": round(avg_rating, 2),
        "matrix_sparsity_pct": round(sparsity * 100.0, 2),
    }


def get_most_popular_movies(movies_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the top-N most frequently rated movies."""
    return (
        movies_df.sort_values(["rating_count", "avg_rating"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def get_highest_rated_movies(
    movies_df: pd.DataFrame,
    min_ratings: int = 50,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the top-N highest-rated movies meeting a minimum rating-count threshold."""
    filtered = movies_df[movies_df["rating_count"] >= int(min_ratings)]
    if filtered.empty:
        filtered = movies_df[movies_df["rating_count"] > 0]
    return (
        filtered.sort_values(["avg_rating", "rating_count"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def get_genre_summary(
    movies_df: pd.DataFrame,
    genres: list[str],
) -> pd.DataFrame:
    """Compute movie counts and average ratings per genre."""
    records: list[dict[str, Any]] = []
    for genre in genres:
        if genre == "unknown" or genre not in movies_df.columns:
            continue
        subset = movies_df[movies_df[genre] == 1]
        rated_subset = subset[subset["rating_count"] > 0]
        avg_r = float(rated_subset["avg_rating"].mean()) if not rated_subset.empty else 0.0
        total_r = int(subset["rating_count"].sum())
        records.append(
            {
                "genre": genre,
                "movie_count": int(len(subset)),
                "total_ratings": total_r,
                "avg_rating": round(avg_r, 3),
            }
        )

    return pd.DataFrame(records).sort_values("movie_count", ascending=False).reset_index(drop=True)


def build_rating_distribution_chart(ratings_df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly bar chart of rating score counts (1 to 5)."""
    counts = (
        ratings_df["rating"]
        .value_counts()
        .sort_index()
        .rename_axis("rating")
        .reset_index(name="count")
    )
    counts["rating_label"] = counts["rating"].apply(lambda r: f"{int(r)} ★" if float(r).is_integer() else f"{r} ★")

    fig = px.bar(
        counts,
        x="rating_label",
        y="count",
        text="count",
        color="count",
        color_continuous_scale=["#334155", "#E50914", "#F59E0B"],
        labels={"rating_label": "Rating Score", "count": "Number of Ratings"},
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_coloraxes(showscale=False)
    return apply_cinema_layout(fig, "Rating Score Distribution (1–5 Stars)", height=390)


def build_genre_distribution_chart(genre_df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly bar chart of movie count by genre."""
    ordered = genre_df.sort_values("movie_count", ascending=True)
    fig = px.bar(
        ordered,
        x="movie_count",
        y="genre",
        orientation="h",
        text="movie_count",
        color="avg_rating",
        color_continuous_scale=["#38BDF8", "#A855F7", "#F59E0B"],
        hover_data=["total_ratings", "avg_rating"],
        labels={
            "movie_count": "Number of Movies",
            "genre": "Genre",
            "avg_rating": "Avg Rating",
        },
    )
    fig.update_traces(textposition="outside")
    return apply_cinema_layout(fig, "Catalog Distribution & Avg Rating by Genre", height=520)


def build_popular_movies_chart(popular_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of the most popular movies by rating count."""
    ordered = popular_df.sort_values("rating_count", ascending=True)
    fig = px.bar(
        ordered,
        x="rating_count",
        y="title",
        orientation="h",
        text="rating_count",
        color="avg_rating",
        color_continuous_scale=["#475569", "#E50914", "#F59E0B"],
        hover_data=["genres_str", "avg_rating"],
        labels={
            "rating_count": "Total Ratings",
            "title": "Movie",
            "avg_rating": "Avg Rating",
        },
    )
    fig.update_traces(textposition="outside")
    return apply_cinema_layout(fig, "Most Popular Movies (by Rating Count)", height=430)


def build_highest_rated_chart(
    top_rated_df: pd.DataFrame,
    min_ratings: int = 50,
) -> go.Figure:
    """Create a horizontal bar chart of the highest-rated movies above threshold."""
    ordered = top_rated_df.sort_values("avg_rating", ascending=True)
    fig = px.bar(
        ordered,
        x="avg_rating",
        y="title",
        orientation="h",
        text=ordered["avg_rating"].map(lambda x: f"{x:.2f}"),
        color="rating_count",
        color_continuous_scale=["#0EA5E9", "#10B981"],
        hover_data=["genres_str", "rating_count"],
        labels={
            "avg_rating": "Average Rating",
            "title": "Movie",
            "rating_count": "Rating Count",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(range=[0, 5.4])
    return apply_cinema_layout(
        fig,
        f"Highest-Rated Movies (Min {min_ratings} Ratings)",
        height=430,
    )
