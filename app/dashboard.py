"""Analytics & Model Evaluation Dashboard views for CineMatch AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import render_kpi_row
from src.analytics import (
    apply_cinema_layout,
    build_genre_distribution_chart,
    build_highest_rated_chart,
    build_popular_movies_chart,
    build_rating_distribution_chart,
    get_genre_summary,
    get_highest_rated_movies,
    get_most_popular_movies,
    get_overview_metrics,
)
from src.evaluation import run_benchmark_and_save_artifacts


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
EVAL_REPORT_PATH = MODELS_DIR / "evaluation_results.json"


def _load_saved_evaluation_report() -> dict[str, Any] | None:
    if EVAL_REPORT_PATH.is_file():
        try:
            return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def render_analytics_dashboard(dataset: dict[str, Any]) -> None:
    """Render the interactive Plotly Analytics and Model Evaluation page."""
    ratings_df: pd.DataFrame = dataset["ratings"]
    movies_df: pd.DataFrame = dataset["movies"]
    users_df: pd.DataFrame = dataset["users"]
    genres: list[str] = dataset["genres"]

    st.markdown("## Analytics & Model Insights")
    st.caption(
        "Explore MovieLens 100K catalog trends, rating distributions, genre popularity, "
        "and offline evaluation metrics."
    )

    overview = get_overview_metrics(ratings_df, movies_df, users_df)
    render_kpi_row(
        [
            ("Total Movies", f"{overview['total_movies']:,}", "MovieLens 100K catalog"),
            ("Total Users", f"{overview['total_users']:,}", "Min 20 ratings/user"),
            ("Total Ratings", f"{overview['total_ratings']:,}", f"Sparsity: {overview['matrix_sparsity_pct']}%"),
            ("Avg Movie Rating", f"{overview['avg_movie_rating']:.2f} / 5.0", "Across all ratings"),
        ]
    )

    st.markdown("---")
    tab_catalog, tab_eval = st.tabs(["Dataset Analytics", "Model Evaluation & Benchmarks"])

    with tab_catalog:
        col_left, col_right = st.columns(2)
        with col_left:
            fig_ratings = build_rating_distribution_chart(ratings_df)
            st.plotly_chart(fig_ratings, width="stretch")

        with col_right:
            popular_df = get_most_popular_movies(movies_df, top_n=10)
            fig_popular = build_popular_movies_chart(popular_df)
            st.plotly_chart(fig_popular, width="stretch")

        col_genre, col_top = st.columns(2)
        with col_genre:
            genre_df = get_genre_summary(movies_df, genres)
            fig_genre = build_genre_distribution_chart(genre_df)
            st.plotly_chart(fig_genre, width="stretch")

        with col_top:
            min_threshold = st.slider(
                "Minimum Rating Count Threshold (Highest-Rated Movies)",
                min_value=10,
                max_value=200,
                value=50,
                step=10,
            )
            highest_df = get_highest_rated_movies(movies_df, min_ratings=min_threshold, top_n=10)
            fig_highest = build_highest_rated_chart(highest_df, min_ratings=min_threshold)
            st.plotly_chart(fig_highest, width="stretch")

    with tab_eval:
        st.subheader("Model Comparison: Content-Based vs. Collaborative vs. Hybrid")
        report = _load_saved_evaluation_report()

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            if st.button("Re-run Live Evaluation (u1.base / u1.test)", type="primary"):
                with st.spinner("Running leak-free train/test evaluation across 20,000 test ratings..."):
                    report = run_benchmark_and_save_artifacts()
                st.cache_resource.clear()
                st.success("Evaluation completed and saved to models/evaluation_results.json!")

        if report is None:
            st.info(
                "No saved evaluation benchmark found yet. Click **Re-run Live Evaluation** above "
                "to compute RMSE, MAE, Precision@10, and Recall@10."
            )
            return

        with col_info:
            st.markdown(
                f"**Split Methodology:** `{report.get('split_methodology', '80/20 Train/Test')}`  \n"
                f"**Train Ratings:** `{report.get('train_size', 0):,}` | "
                f"**Test Ratings:** `{report.get('test_size', 0):,}` | "
                f"**Evaluated Users:** `{report.get('evaluated_users', 0):,}`"
            )

        metrics_df = pd.DataFrame(report["metrics"])
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        col_err, col_rank = st.columns(2)
        with col_err:
            err_melted = metrics_df.melt(
                id_vars="Model",
                value_vars=["RMSE", "MAE"],
                var_name="Metric",
                value_name="Error",
            )
            fig_err = px.bar(
                err_melted,
                x="Model",
                y="Error",
                color="Metric",
                barmode="group",
                text_auto=".4f",
                color_discrete_sequence=["#E50914", "#F59E0B"],
            )
            st.plotly_chart(
                apply_cinema_layout(fig_err, "Rating Prediction Error (Lower is Better)", height=380),
                width="stretch",
            )

        with col_rank:
            k_val = report.get("k", 10)
            p_col = f"Precision@{k_val}"
            r_col = f"Recall@{k_val}"
            rank_melted = metrics_df.melt(
                id_vars="Model",
                value_vars=[p_col, r_col],
                var_name="Metric",
                value_name="Score",
            )
            fig_rank = px.bar(
                rank_melted,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".4f",
                color_discrete_sequence=["#38BDF8", "#10B981"],
            )
            st.plotly_chart(
                apply_cinema_layout(fig_rank, f"Top-{k_val} Ranking Accuracy (Higher is Better)", height=380),
                width="stretch",
            )
