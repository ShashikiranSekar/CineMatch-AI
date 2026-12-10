"""CineMatch AI – Hybrid Movie Recommendation System (Streamlit Application)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path when invoked via `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import inject_custom_css, render_kpi_row, render_movie_card
from app.dashboard import render_analytics_dashboard
from src.analytics import get_highest_rated_movies, get_most_popular_movies, get_overview_metrics
from src.content_based import search_movies
from src.data_loader import DEFAULT_DATA_DIR, DatasetNotFoundError, load_movielens_100k
from src.hybrid_recommender import HybridRecommender
from src.preprocessing import preprocess_dataset


MODELS_DIR = PROJECT_ROOT / "models"
HYBRID_MODEL_PATH = MODELS_DIR / "hybrid_recommender.joblib"


st.set_page_config(
    page_title="CineMatch AI — Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading MovieLens 100K dataset and training CineMatch AI models...")
def load_system_resources() -> tuple[dict[str, Any], HybridRecommender]:
    """Load preprocessed MovieLens 100K data and load or fit the HybridRecommender."""
    raw = load_movielens_100k(DEFAULT_DATA_DIR)
    dataset = preprocess_dataset(raw, min_ratings_for_weighted=20)

    if HYBRID_MODEL_PATH.is_file():
        try:
            hybrid_model = HybridRecommender.load(HYBRID_MODEL_PATH)
            if hybrid_model.is_fitted and hybrid_model.movies_df is not None:
                return dataset, hybrid_model
        except Exception:
            pass

    hybrid_model = HybridRecommender(
        content_weight=0.4,
        collaborative_weight=0.6,
        min_rating_count=10,
    ).fit(dataset["ratings"], dataset["movies"])
    hybrid_model.save(HYBRID_MODEL_PATH)
    return dataset, hybrid_model


def _init_session_state() -> None:
    if "user_ratings" not in st.session_state:
        st.session_state["user_ratings"] = {}
    if "selected_seed_movie_id" not in st.session_state:
        st.session_state["selected_seed_movie_id"] = None


def _render_card_grid(
    df: pd.DataFrame,
    cols_per_row: int = 3,
    user_ratings: dict[int, float] | None = None,
    show_scores: bool = False,
    allow_quick_actions: bool = False,
    key_prefix: str = "grid",
) -> None:
    if df.empty:
        st.info("No movies matched your selection.")
        return

    ratings_map = user_ratings or {}
    rows = [df.iloc[i : i + cols_per_row] for i in range(0, len(df), cols_per_row)]

    for row_idx, chunk in enumerate(rows):
        cols = st.columns(cols_per_row)
        for col_idx, (_, movie) in enumerate(chunk.iterrows()):
            mid = int(movie["movie_id"])
            score_label = None
            score_detail = None

            if show_scores:
                strategy = str(movie.get("strategy_used", "hybrid"))
                if strategy == "popular_fallback":
                    score_label = f"Acclaimed Score: {float(movie.get('weighted_rating', 0.0)):.2f}/5"
                    score_detail = "Cold-start fallback (no ratings yet)"
                elif strategy in ("content", "content_cold_start_fallback"):
                    score_label = f"Content Match: {float(movie.get('content_score', 0.0)) * 100:.1f}%"
                    score_detail = f"Est. Rating: {float(movie.get('predicted_rating', 0.0)):.2f} ★"
                elif strategy == "collaborative":
                    score_label = f"Predicted Rating: {float(movie.get('predicted_rating', 0.0)):.2f} ★"
                    score_detail = f"CF Score: {float(movie.get('cf_score', 0.0)) * 100:.1f}%"
                else:
                    score_label = f"Hybrid Match: {float(movie.get('hybrid_score', 0.0)) * 100:.1f}%"
                    score_detail = (
                        f"Content {float(movie.get('content_score', 0.0)) * 100:.0f}% · "
                        f"CF {float(movie.get('predicted_rating', 0.0)):.2f} ★"
                    )

            with cols[col_idx]:
                render_movie_card(
                    movie,
                    score_label=score_label,
                    score_detail=score_detail,
                    user_rating=ratings_map.get(mid),
                )
                if allow_quick_actions:
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button(
                            "Similar",
                            key=f"{key_prefix}_sim_{mid}_{row_idx}_{col_idx}",
                            width="stretch",
                        ):
                            st.session_state["selected_seed_movie_id"] = mid
                    with b2:
                        current_r = int(ratings_map.get(mid, 4))
                        with st.popover("Rate", width="stretch"):
                            chosen_r = st.slider(
                                "Your rating",
                                min_value=1,
                                max_value=5,
                                value=current_r,
                                key=f"{key_prefix}_slider_{mid}_{row_idx}_{col_idx}",
                            )
                            if st.button(
                                "Save Rating",
                                key=f"{key_prefix}_save_{mid}_{row_idx}_{col_idx}",
                                type="primary",
                            ):
                                st.session_state["user_ratings"][mid] = float(chosen_r)
                                st.rerun()


def render_home_dashboard(dataset: dict[str, Any], hybrid: HybridRecommender) -> None:
    movies_df = dataset["movies"]
    ratings_df = dataset["ratings"]
    users_df = dataset["users"]
    session_ratings: dict[int, float] = st.session_state["user_ratings"]

    st.markdown(
        """
        <div class="cine-hero">
            <div class="cine-hero-badge">Hybrid AI Movie Discovery</div>
            <h1>CineMatch AI</h1>
            <p>
                Personalized cinema discovery powered by TF-IDF Content-Based Filtering,
                Mean-Centered User Collaborative Filtering, and a Weighted Hybrid Ranking Engine
                on the MovieLens 100K benchmark.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview = get_overview_metrics(ratings_df, movies_df, users_df)
    render_kpi_row(
        [
            ("Movies Indexed", f"{overview['total_movies']:,}", "19 genres analyzed"),
            ("Active Profiles", f"{overview['total_users']:,}", "Collaborative neighborhood"),
            ("Verified Ratings", f"{overview['total_ratings']:,}", f"Mean {overview['avg_movie_rating']:.2f} ★"),
            ("Your Session Ratings", f"{len(session_ratings)}", "Live personalization active" if session_ratings else "Rate movies to personalize"),
        ]
    )

    st.markdown("### Recommended For You")
    if session_ratings:
        st.caption(
            f"Personalized Hybrid recommendations based on your {len(session_ratings)} rated movie(s)."
        )
    else:
        st.caption(
            "You haven't rated any movies yet — showing critically acclaimed popular picks "
            "(cold-start fallback). Visit **Rate Movies** to unlock personalized matches!"
        )

    top_picks = hybrid.recommend(
        user_ratings=session_ratings,
        top_n=6,
        strategy="hybrid",
    )
    _render_card_grid(top_picks, cols_per_row=3, user_ratings=session_ratings, show_scores=True, key_prefix="home_top")

    st.markdown("### Most Popular on MovieLens 100K")
    popular = get_most_popular_movies(movies_df, top_n=6)
    _render_card_grid(popular, cols_per_row=3, user_ratings=session_ratings, key_prefix="home_pop")

    st.markdown("### Critically Acclaimed (100+ Ratings)")
    acclaimed = get_highest_rated_movies(movies_df, min_ratings=100, top_n=6)
    _render_card_grid(acclaimed, cols_per_row=3, user_ratings=session_ratings, key_prefix="home_acc")


def render_explore_movies(dataset: dict[str, Any], hybrid: HybridRecommender) -> None:
    movies_df = dataset["movies"]
    genres = [g for g in dataset["genres"] if g != "unknown"]
    session_ratings: dict[int, float] = st.session_state["user_ratings"]

    st.markdown("## Explore Movies")
    st.caption("Search by title, filter by genre or release year, rate films, or inspect content-based matches.")

    c1, c2, c3 = st.columns([2.2, 1.3, 1.3])
    with c1:
        query = st.text_input("Search by movie title", placeholder="e.g., Star Wars, Toy Story, Godfather")
    with c2:
        selected_genre = st.selectbox("Filter by genre", ["All", *genres])
    with c3:
        sort_option = st.selectbox(
            "Sort by",
            options=["popularity", "rating", "avg_rating", "year", "title"],
            format_func=lambda x: {
                "popularity": "Most Popular",
                "rating": "Weighted Rating",
                "avg_rating": "Average Rating",
                "year": "Release Year",
                "title": "Title (A–Z)",
            }[x],
        )

    valid_years = movies_df["release_year"].dropna()
    min_y = int(valid_years.min()) if not valid_years.empty else 1920
    max_y = int(valid_years.max()) if not valid_years.empty else 1998
    year_range = st.slider("Release Year Range", min_value=min_y, max_value=max_y, value=(min_y, max_y))

    filtered = search_movies(
        movies_df,
        query=query,
        genre=selected_genre,
        min_year=year_range[0],
        max_year=year_range[1],
        sort_by=sort_option,
        top_n=24,
    )

    st.write(f"Showing **{len(filtered)}** matching movie(s) (up to 24).")
    _render_card_grid(
        filtered,
        cols_per_row=3,
        user_ratings=session_ratings,
        allow_quick_actions=True,
        key_prefix="explore",
    )

    seed_id = st.session_state.get("selected_seed_movie_id")
    if seed_id is not None:
        seed_row = movies_df[movies_df["movie_id"] == int(seed_id)]
        if not seed_row.empty:
            seed_title = seed_row.iloc[0]["title"]
            st.markdown("---")
            st.markdown(f"### Similar Movies to *{seed_title}* (Content-Based TF-IDF)")
            sim_df = hybrid.content_model.recommend_similar(
                movie_id=int(seed_id),
                top_n=6,
                exclude_movie_ids=session_ratings.keys(),
            )
            sim_df["strategy_used"] = "content"
            sim_df["predicted_rating"] = sim_df["weighted_rating"]
            _render_card_grid(sim_df, cols_per_row=3, user_ratings=session_ratings, show_scores=True, key_prefix="explore_sim")


def render_recommendations_page(dataset: dict[str, Any], hybrid: HybridRecommender) -> None:
    movies_df = dataset["movies"]
    users_df = dataset["users"]
    session_ratings: dict[int, float] = st.session_state["user_ratings"]

    st.markdown("## Movie Recommendations")
    st.caption(
        "Compare Content-Based, Collaborative Filtering, and Hybrid recommendation strategies "
        "in real time."
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            user_mode = st.radio(
                "Target User Profile",
                options=["My Session Ratings", "Existing Dataset User"],
                horizontal=False,
            )
        with c2:
            strategy = st.selectbox(
                "Recommendation Strategy",
                options=["hybrid", "content", "collaborative"],
                format_func=lambda s: {
                    "hybrid": "Hybrid (Content + Collaborative)",
                    "content": "Content-Based Filtering (TF-IDF)",
                    "collaborative": "Collaborative Filtering (User-Based)",
                }[s],
            )
        with c3:
            top_n = st.slider("Number of Recommendations", min_value=3, max_value=24, value=9, step=3)
            min_count = st.slider("Min Movie Ratings Support", min_value=0, max_value=100, value=10, step=5)

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            if strategy == "hybrid":
                collab_weight = st.slider(
                    "Collaborative Filtering Weight (vs. Content-Based)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.6,
                    step=0.05,
                )
                content_weight = round(1.0 - collab_weight, 2)
                st.caption(f"Active Blend: **{content_weight:.0%} Content** + **{collab_weight:.0%} Collaborative**")
            else:
                collab_weight = 0.6
                content_weight = 0.4

        with col_w2:
            popular_titles = movies_df.sort_values("rating_count", ascending=False)
            movie_options = [None] + popular_titles["movie_id"].astype(int).tolist()
            title_lookup = dict(zip(movies_df["movie_id"].astype(int), movies_df["title"]))
            seed_movie_id = st.selectbox(
                "Optional Seed Movie ('Because you liked...')",
                options=movie_options,
                format_func=lambda mid: "None (Use full rating profile)" if mid is None else f"{title_lookup[mid]}",
            )

        selected_user_id: int | None = None
        active_session_ratings: dict[int, float] | None = session_ratings

        if user_mode == "Existing Dataset User":
            user_ids = users_df["user_id"].astype(int).tolist()
            selected_user_id = st.selectbox("Select MovieLens User ID", options=user_ids, index=0)
            active_session_ratings = None
            u_info = users_df[users_df["user_id"] == selected_user_id].iloc[0]
            u_rated_count = len(hybrid.collaborative_model.get_user_rated_movies(selected_user_id))
            st.info(
                f"User **#{selected_user_id}** — Age: {u_info['age']}, Gender: {u_info['gender']}, "
                f"Occupation: {u_info['occupation']} | Historical Ratings: **{u_rated_count}**"
            )
        else:
            if not session_ratings:
                st.warning(
                    "Your session has 0 ratings. Showing cold-start fallback "
                    "(content similarity if a seed movie is chosen, otherwise popular acclaimed movies). "
                    "Add ratings in **Rate Movies** for full personalization!"
                )
            else:
                st.success(f"Using **{len(session_ratings)}** live rating(s) from your current session.")

    recs = hybrid.recommend(
        user_id=selected_user_id,
        user_ratings=active_session_ratings,
        seed_movie_id=seed_movie_id,
        top_n=top_n,
        strategy=strategy,
        content_weight=content_weight,
        collaborative_weight=collab_weight,
        exclude_rated=True,
        min_rating_count=min_count,
    )

    strategy_used = recs.iloc[0]["strategy_used"] if not recs.empty else strategy
    st.markdown(f"### Top {len(recs)} Recommendations (`{strategy_used}`)")
    _render_card_grid(
        recs,
        cols_per_row=3,
        user_ratings=session_ratings if user_mode == "My Session Ratings" else None,
        show_scores=True,
        key_prefix="recs_page",
    )


def render_rate_movies_page(dataset: dict[str, Any]) -> None:
    movies_df = dataset["movies"]
    genres = [g for g in dataset["genres"] if g != "unknown"]
    session_ratings: dict[int, float] = st.session_state["user_ratings"]

    st.markdown("## Rate Movies")
    st.caption(
        "Rate movies from 1 to 5 stars. Your ratings are preserved for this session, "
        "power live personalized recommendations, and rated movies are automatically excluded from results."
    )

    col_main, col_side = st.columns([2.2, 1.1])

    with col_main:
        s1, s2 = st.columns([2, 1])
        with s1:
            search_q = st.text_input("Find a movie to rate", placeholder="Search title...")
        with s2:
            genre_filter = st.selectbox("Genre", ["All", *genres], key="rate_genre_select")

        candidates = search_movies(
            movies_df,
            query=search_q,
            genre=genre_filter,
            sort_by="popularity",
            top_n=12,
        )

        for _, row in candidates.iterrows():
            mid = int(row["movie_id"])
            with st.container(border=True):
                r1, r2, r3 = st.columns([2.6, 1.5, 0.9])
                with r1:
                    st.markdown(f"**{row['title']}**")
                    st.caption(f"{row['genres_str']} · Avg ★ {row['avg_rating']:.2f} ({row['rating_count']:,} ratings)")
                with r2:
                    existing = int(session_ratings.get(mid, 4))
                    val = st.select_slider(
                        "Stars",
                        options=[1, 2, 3, 4, 5],
                        value=existing,
                        key=f"rate_slider_{mid}",
                        label_visibility="collapsed",
                    )
                with r3:
                    btn_label = "Update" if mid in session_ratings else "Rate"
                    if st.button(btn_label, key=f"rate_btn_{mid}", width="stretch", type="primary"):
                        st.session_state["user_ratings"][mid] = float(val)
                        st.rerun()

    with col_side:
        st.markdown("### Your Rated Movies")
        if not session_ratings:
            st.info("No movies rated yet. Rate at least 3–5 movies on the left for stronger recommendations.")
        else:
            if st.button("Clear All Ratings", width="stretch"):
                st.session_state["user_ratings"] = {}
                st.rerun()

            title_map = dict(zip(movies_df["movie_id"].astype(int), movies_df["title"]))
            for mid, rating_val in list(session_ratings.items()):
                with st.container(border=True):
                    rc1, rc2 = st.columns([3, 1])
                    with rc1:
                        st.markdown(f"**{title_map.get(mid, f'Movie #{mid}')}**")
                        st.caption(f"Your rating: {'★' * int(rating_val)} ({int(rating_val)}/5)")
                    with rc2:
                        if st.button("✕", key=f"remove_rating_{mid}"):
                            del st.session_state["user_ratings"][mid]
                            st.rerun()


def main() -> None:
    inject_custom_css()
    _init_session_state()

    try:
        dataset, hybrid_model = load_system_resources()
    except DatasetNotFoundError as exc:
        DEFAULT_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
        st.error("MovieLens 100K Dataset Not Found")
        st.code(str(exc))
        st.stop()

    with st.sidebar:
        st.markdown("## 🎬 CineMatch AI")
        st.caption("Hybrid Movie Recommendation Engine")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Explore Movies",
                "Movie Recommendations",
                "Rate Movies",
                "Analytics",
            ],
            key="nav_page",
            label_visibility="collapsed",
        )
        st.markdown("---")
        n_rated = len(st.session_state["user_ratings"])
        st.metric("Session Ratings", n_rated)
        st.caption(
            "Dataset: MovieLens 100K  \n"
            "Models: TF-IDF + User CF + Hybrid"
        )

    if page == "Home Dashboard":
        render_home_dashboard(dataset, hybrid_model)
    elif page == "Explore Movies":
        render_explore_movies(dataset, hybrid_model)
    elif page == "Movie Recommendations":
        render_recommendations_page(dataset, hybrid_model)
    elif page == "Rate Movies":
        render_rate_movies_page(dataset)
    elif page == "Analytics":
        render_analytics_dashboard(dataset)


if __name__ == "__main__":
    main()
