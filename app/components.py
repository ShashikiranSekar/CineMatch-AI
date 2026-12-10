"""Reusable dark-cinema UI components and styling for CineMatch AI."""

from __future__ import annotations

import hashlib
import html
from typing import Any

import pandas as pd
import streamlit as st


_CARD_ACCENTS = [
    ("#E50914", "#7F1D1D"),
    ("#F59E0B", "#78350F"),
    ("#38BDF8", "#0C4A6E"),
    ("#10B981", "#064E3B"),
    ("#A855F7", "#581C87"),
    ("#EC4899", "#831843"),
]


def inject_custom_css() -> None:
    """Inject global dark streaming-inspired CSS styles into Streamlit."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #172036 0%, #0B0F19 55%);
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #090D16 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .cine-hero {
            background: linear-gradient(125deg, rgba(229, 9, 20, 0.22) 0%, rgba(19, 27, 46, 0.96) 55%, rgba(245, 158, 11, 0.16) 100%);
            border: 1px solid rgba(248, 250, 252, 0.12);
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
        }
        .cine-hero-badge {
            display: inline-block;
            background: rgba(229, 9, 20, 0.2);
            color: #FCA5A5;
            border: 1px solid rgba(229, 9, 20, 0.45);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .cine-hero h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2.1rem;
            font-weight: 800;
            color: #F8FAFC;
        }
        .cine-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 1rem;
            line-height: 1.55;
        }
        .cine-kpi-card {
            background: rgba(19, 27, 46, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        }
        .cine-kpi-label {
            color: #94A3B8;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .cine-kpi-value {
            color: #F8FAFC;
            font-size: 1.65rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }
        .cine-kpi-sub {
            color: #38BDF8;
            font-size: 0.8rem;
            margin-top: 0.15rem;
        }
        .cine-movie-card {
            background: rgba(19, 27, 46, 0.94);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            overflow: hidden;
            margin-bottom: 0.65rem;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        .cine-movie-card:hover {
            border-color: rgba(245, 158, 11, 0.55);
        }
        .cine-poster-fallback {
            height: 155px;
            padding: 0.9rem 1rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            position: relative;
        }
        .cine-poster-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .cine-year-pill {
            background: rgba(15, 23, 42, 0.72);
            color: #F8FAFC;
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .cine-star-pill {
            background: rgba(245, 158, 11, 0.2);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.75rem;
            font-weight: 700;
        }
        .cine-poster-title {
            color: #FFFFFF;
            font-size: 1.02rem;
            font-weight: 700;
            line-height: 1.25;
            text-shadow: 0 2px 8px rgba(0, 0, 0, 0.65);
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }
        .cine-card-body {
            padding: 0.85rem 1rem 0.95rem 1rem;
        }
        .cine-genre-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
            margin-bottom: 0.55rem;
            min-height: 24px;
        }
        .cine-genre-tag {
            background: rgba(56, 189, 248, 0.12);
            color: #BAE6FD;
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 6px;
            padding: 0.1rem 0.45rem;
            font-size: 0.72rem;
            font-weight: 500;
        }
        .cine-meta-line {
            color: #94A3B8;
            font-size: 0.8rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .cine-score-bar {
            margin-top: 0.5rem;
            padding-top: 0.5rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.78rem;
            color: #CBD5E1;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: list[tuple[str, str, str]]) -> None:
    """Render a responsive row of styled KPI cards."""
    cols = st.columns(len(metrics))
    for col, (label, value, sub) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="cine-kpi-card">
                    <div class="cine-kpi-label">{html.escape(label)}</div>
                    <div class="cine-kpi-value">{html.escape(value)}</div>
                    <div class="cine-kpi-sub">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _accent_for_movie(movie_id: int) -> tuple[str, str]:
    digest = hashlib.md5(str(movie_id).encode("utf-8")).hexdigest()
    idx = int(digest[:6], 16) % len(_CARD_ACCENTS)
    return _CARD_ACCENTS[idx]


def render_movie_card(
    movie: pd.Series | dict[str, Any],
    score_label: str | None = None,
    score_detail: str | None = None,
    user_rating: float | None = None,
) -> None:
    """Render a streaming-style dark movie card with graceful poster fallback."""
    movie_id = int(movie["movie_id"])
    title = html.escape(str(movie.get("title", "Unknown Title")))
    year_val = movie.get("release_year")
    year_str = str(int(year_val)) if pd.notna(year_val) else "N/A"
    avg_rating = float(movie.get("avg_rating", 0.0) or 0.0)
    rating_count = int(movie.get("rating_count", 0) or 0)
    genres_raw = str(movie.get("genres_str", "unknown") or "unknown")
    genre_items = [g.strip() for g in genres_raw.split(",") if g.strip()][:3]

    accent_light, accent_dark = _accent_for_movie(movie_id)
    poster_url = str(movie.get("poster_url", "") or "").strip()
    has_poster = poster_url.startswith("http://") or poster_url.startswith("https://")

    genre_pills = "".join(
        f'<span class="cine-genre-tag">{html.escape(g)}</span>' for g in genre_items
    )

    if user_rating is not None:
        user_badge = f'<span style="color:#FCD34D;font-weight:600;">Your Rating: {user_rating:.0f}/5</span>'
    else:
        user_badge = f"<span>{rating_count:,} ratings</span>"

    score_html = ""
    if score_label:
        detail_html = (
            f'<div style="color:#94A3B8;font-size:0.74rem;margin-top:0.15rem;">{html.escape(score_detail)}</div>'
            if score_detail
            else ""
        )
        score_html = f'<div class="cine-score-bar"><strong>{html.escape(score_label)}</strong>{detail_html}</div>'

    if has_poster:
        header_block = (
            f'<div class="cine-poster-fallback" style="background: linear-gradient(180deg, rgba(11,15,25,0.2), rgba(11,15,25,0.92)), url(\'{html.escape(poster_url)}\') center/cover no-repeat;">'
        )
    else:
        header_block = (
            f'<div class="cine-poster-fallback" style="background: linear-gradient(145deg, {accent_dark} 0%, #0F172A 72%, {accent_light}44 100%);">'
        )

    card_html = (
        f'<div class="cine-movie-card">'
        f"{header_block}"
        f'<div class="cine-poster-top">'
        f'<span class="cine-year-pill">{html.escape(year_str)}</span>'
        f'<span class="cine-star-pill">★ {avg_rating:.2f}</span>'
        f"</div>"
        f'<div class="cine-poster-title">{title}</div>'
        f"</div>"
        f'<div class="cine-card-body">'
        f'<div class="cine-genre-row">{genre_pills}</div>'
        f'<div class="cine-meta-line">'
        f"<span>Movie ID #{movie_id}</span>"
        f"{user_badge}"
        f"</div>"
        f"{score_html}"
        f"</div>"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)
