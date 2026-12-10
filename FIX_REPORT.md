# CineMatch AI — Fix & Regression Verification Report (`FIX_REPORT.md`)

**Date:** 2026-12-10  
**Reference Audit:** [CODE_REVIEW.md](CODE_REVIEW.md)

---

## 1. Bugs Fixed

1. **FIX 1 — Duplicate Movie Title Self-Recommendation & Duplicate Entries (`src/content_based.py`):**
   - MovieLens 100K (`u.item`) contains 18 duplicate movie titles across 36 distinct `movie_id`s (including `246` and `268`, both titled `"Chasing Amy (1997)"`). Previously, `recommend_similar(246)` returned `268` (`"Chasing Amy (1997)"`, score `1.0`) as recommendation #1.
2. **FIX 2 — `strategy="content"` + `seed_movie_id` Blending & Exclusion (`src/hybrid_recommender.py`):**
   - Previously, `recommend(user_ratings={181: 5.0}, seed_movie_id=50, strategy="content")` ignored `seed_movie_id=50` and returned `50` at rank #1; and `recommend(user_id=1, seed_movie_id=50, strategy="content")` ignored `user_id=1`'s historical rating profile.
3. **FIX 3 — Simultaneous `user_id` + `user_ratings` Mismatch (`src/collaborative.py`, `src/hybrid_recommender.py`):**
   - Previously, passing both `user_id` and `user_ratings` into `CollaborativeFilteringRecommender.predict_all_for_user` discarded `user_id`'s historical ratings while `HybridRecommender` merged both for Content-Based scoring.
4. **FIX 4 — Environment Investigation, Unused Code & Artifact Cleanup (`src/analytics.py`, `src/evaluation.py`, `app/dashboard.py`, `README.md`, `tests/test_data_loader.py`):**
   - Investigated Windows Application Control DLL blocking inside `venv`, removed unused `CINEMA_PALETTE` and unused test import `clean_movies`, avoided generating redundant `content_based.joblib` / `collaborative.joblib` duplicates by default, and added `st.cache_resource.clear()` after re-running live evaluation in the UI.

---

## 2. Files Modified & Created

### Modified Source & Config Files
- [src/content_based.py](src/content_based.py) — Added `normalize_movie_title`, `deduplicate_movie_recommendations`, and `_titles_for_movie_ids`; applied title-level exclusion and deduplication in `recommend_similar` and `recommend_for_user`.
- [src/collaborative.py](src/collaborative.py) — Added `resolve_effective_ratings`, updated `_compute_neighbor_weights_for_ratings(..., exclude_user_id=...)`, updated `predict_all_for_user` to merge `user_id` + `user_ratings` while excluding self-neighbor leakage, and applied title deduplication/exclusion in `recommend`.
- [src/hybrid_recommender.py](src/hybrid_recommender.py) — Unified `_resolve_user_ratings` via `collaborative_model.resolve_effective_ratings`, extracted `_compute_content_scores`, fixed `strategy="content"` to blend `seed_movie_id` + user profile and exclude `seed_movie_id` + rated titles, excluded `seed_movie_id` + duplicate titles in `strategy="collaborative"` / `"hybrid"` / `_popular_fallback`, and added optional weights to `predict_rating`.
- [src/analytics.py](src/analytics.py) — Removed unused `CINEMA_PALETTE` constant.
- [src/evaluation.py](src/evaluation.py) — Made standalone component serialization optional (`save_component_models: bool = False`) since `hybrid_recommender.joblib` already encapsulates both sub-models.
- [app/dashboard.py](app/dashboard.py) — Added `st.cache_resource.clear()` after re-running offline evaluation from the Analytics tab.
- [README.md](README.md) — Documented verified Windows execution behavior under Smart App Control / Application Control.

### Modified / Added Test & Artifact Files
- [tests/test_data_loader.py](tests/test_data_loader.py) — Removed unused `clean_movies` import.
- [tests/test_recommendations.py](tests/test_recommendations.py) — Added regression tests for *Chasing Amy (1997)* (`246`/`268`), simultaneous `user_id` + `user_ratings` in CF, and `get_user_item_matrix_df`.
- [tests/test_hybrid.py](tests/test_hybrid.py) — Added regression tests for `strategy="content"` + `seed_movie_id` + `user_ratings`/`user_id`, simultaneous `user_id` + `user_ratings` in Hybrid, duplicate-title exclusion, and `HybridRecommender.predict_rating`.
- [tests/test_app.py](tests/test_app.py) — Added end-to-end Streamlit `AppTest` covering all 5 pages and interactive flows.
- Removed redundant `models/content_based.joblib` and `models/collaborative.joblib`; regenerated `models/hybrid_recommender.joblib`, [models/evaluation_results.json](models/evaluation_results.json), and [models/evaluation_comparison.png](models/evaluation_comparison.png).

---

## 3. Explanation of Each Fix

### FIX 1 — Duplicate Movie Title Handling
- Added `normalize_movie_title(title)` (`" ".join(str(title).strip().casefold().split())`) and `deduplicate_movie_recommendations(df, excluded_titles)`.
- Because recommendations are sorted by relevance score and quality tie-breakers (`weighted_rating`, `rating_count`) **before** calling `drop_duplicates(..., keep="first")`, the best-supported `movie_id` and its exact metadata are preserved while preventing duplicate titles (such as `246` and `268` for *Chasing Amy (1997)*) from ever appearing together or recommending a duplicate of a seed/rated movie.

### FIX 2 — `strategy="content"` & `seed_movie_id` Alignment
- Extracted `_compute_content_scores(effective_ratings, seed_movie_id)` so `strategy="content"` and `strategy="hybrid"` follow identical logic when both a user profile (`user_id` and/or `user_ratings`) and a `seed_movie_id` are supplied (`0.5 * seed_sims + 0.5 * profile_scores`).
- `excluded_ids` (containing all `effective_ratings` keys plus `seed_movie_id`) and `excluded_titles` are consistently applied across `"content"`, `"collaborative"`, `"hybrid"`, and `_popular_fallback`.

### FIX 3 — Simultaneous `user_id` + `user_ratings` Semantics
- Defined clear merge semantics in `CollaborativeFilteringRecommender.resolve_effective_ratings(user_id, user_ratings)`: historical ratings for a known `user_id` are loaded first, and explicit session `user_ratings` overlay/override matching movie IDs without discarding unrelated historical ratings.
- When `predict_all_for_user` computes dynamic neighbor weights from the merged profile for a known `user_id`, it zeroes out `sims[user_id_to_idx[user_id]]` so the user does not match their own un-updated training row with near-`1.0` similarity.

### FIX 4 — Windows Environment Investigation
- Inspected `.pyd` Authenticode signatures via `Get-AuthenticodeSignature`: both `venv\Lib\site-packages\pandas\_libs\pandas_parser.cp311-win_amd64.pyd` and the pre-installed system `<Python311>\Lib\site-packages\pandas\_libs\pandas_parser.cp311-win_amd64.pyd` are `NotSigned`.
- Windows Application Control permits the pre-existing system Python installation while blocking newly downloaded `.pyd` extensions inside `venv\`. Without disabling or bypassing Windows security controls, the verified working interpreter on this host is system `python`, which `run.bat` automatically selects when `venv` imports fail.

---

## 4. Tests Added

1. `tests/test_recommendations.py`:
   - `test_duplicate_chasing_amy_excluded_and_unique_titles`
   - `test_collaborative_simultaneous_user_id_and_user_ratings`
   - `test_collaborative_user_item_matrix_df`
2. `tests/test_hybrid.py`:
   - `test_content_strategy_with_seed_movie_and_user_ratings`
   - `test_hybrid_simultaneous_user_id_and_user_ratings_and_predict_rating`
3. `tests/test_app.py`:
   - `test_all_pages_and_interactive_flows` (Streamlit `AppTest` testing Home Dashboard, Explore Movies search + genre + *"Similar"* button, Rate Movies rating persistence, Movie Recommendations strategy switching + existing user mode, and Analytics).

---

## 5. Regression Test Results

- **Unit & UI Test Suite (`python -m unittest discover -s tests -v`):**
  - **Result:** **Ran 21 tests in 8.974s — `OK` (21/21 passed, 0 failures, 0 errors)**.
- **Live Streamlit Server Probe (`python -m streamlit run app/main.py --server.headless true --server.port 8511`):**
  - **Result:** **`HTTP_STATUS: 200`**.
- **AST Unused-Import Check (`src/`, `app/`, `tests/`):**
  - **Result:** **0 unused imports** reported across all modules.

---

## 6. Before-and-After Model Evaluation Metrics

Re-running `python -m src.evaluation` on the official MovieLens 100K `u1.base` (`80,000` train ratings) / `u1.test` (`20,000` test ratings, `456` evaluated users, `K=10`, relevance $\ge 4.0$) produced the following verified metrics:

| Model | Metric | Before Fixes | After Fixes | Change |
|---|---|---:|---:|---:|
| **Content-Based Filtering** | RMSE | 1.0493 | 1.0493 | 0.0000 |
| **Content-Based Filtering** | MAE | 0.8362 | 0.8362 | 0.0000 |
| **Content-Based Filtering** | Precision@10 | 0.0496 | 0.0496 | 0.0000 |
| **Content-Based Filtering** | Recall@10 | 0.0226 | 0.0226 | 0.0000 |
| **Collaborative Filtering** | RMSE | 1.0105 | 1.0105 | 0.0000 |
| **Collaborative Filtering** | MAE | 0.7981 | 0.7981 | 0.0000 |
| **Collaborative Filtering** | Precision@10 | 0.1230 | 0.1230 | 0.0000 |
| **Collaborative Filtering** | Recall@10 | 0.0474 | 0.0474 | 0.0000 |
| **Hybrid Recommendation (0.4 CB / 0.6 CF)** | RMSE | 1.0079 | 1.0079 | 0.0000 |
| **Hybrid Recommendation (0.4 CB / 0.6 CF)** | MAE | 0.8027 | 0.8027 | 0.0000 |
| **Hybrid Recommendation (0.4 CB / 0.6 CF)** | Precision@10 | 0.0967 | 0.0967 | 0.0000 |
| **Hybrid Recommendation (0.4 CB / 0.6 CF)** | Recall@10 | 0.0417 | 0.0417 | 0.0000 |

*(As expected, because the fixes targeted duplicate-title deduplication, `seed_movie_id` blending/exclusion in `strategy="content"`, and simultaneous `user_id + user_ratings` merging without altering the underlying `u1` rating prediction math, the offline `u1.base`/`u1.test` evaluation scores remain identical and fully reproducible.)*

---

## 7. Remaining Limitations

- **Host `venv` DLL Policy:** On this specific Windows host, Application Control blocks newly downloaded unsigned `.pyd` extensions inside `venv\`. Execution via the trusted system `python` interpreter (or `run.bat`) works cleanly without bypassing Windows security.
- **Content Feature Ceiling:** MovieLens 100K only provides titles, release years, and 19 coarse genres (no plot synopses, cast, or directors), limiting Content-Based `Precision@10` (`0.0496`).
- **Uncalibrated Hybrid Score Distributions & Single-Split Benchmark:** Hybrid score fusion still combines bounded `[0, 1]` cosine and `(rating - 1)/4` scores linearly without per-user z-score/min-max calibration, and `src/evaluation.py` defaults to `u1.base`/`u1.test` rather than 5-fold averaging across `u1`–`u5`.
- **Silent `min_rating_count` Relaxation:** When fewer than `top_n` movies satisfy `min_rating_count`, recommenders still relax `min_rating_count` silently so `top_n` results can be returned.
- **Empty `notebooks/` & Legacy `src/inspect_data.py`:** Preserved untouched as non-runtime workspace items.
