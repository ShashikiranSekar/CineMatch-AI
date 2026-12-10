# CineMatch AI — Technical Audit & Code Review (`CODE_REVIEW.md`)

**Audit Date:** 2026-12-10  
**Scope:** Full technical, ML, data-leakage, UI, code-quality, and QA audit of CineMatch AI (read-only audit; no source code modified).

---

## 1. Audit Summary

CineMatch AI is a modular, genuinely implemented hybrid movie recommendation system built on the official **MovieLens 100K** dataset. All three recommendation paradigms—**TF-IDF Content-Based Filtering**, **Mean-Centered User-Based Collaborative Filtering**, and **Weighted Hybrid Ranking**—are backed by real Scikit-learn/SciPy/NumPy matrix computations rather than hardcoded or random outputs. The Streamlit dark-themed application runs cleanly across all five pages, and the offline evaluation pipeline on `u1.base` / `u1.test` is deterministic and free of test-set data leakage.

At the same time, the audit uncovered **several concrete logic bugs, ML design weaknesses, missing test cases, minor unused artifacts, and a Windows `venv` DLL execution block** on the current host that should be addressed before final production or grading sign-off.

---

## 2. Correctly Implemented Components

### A. Dataset Validation & Preprocessing (`src/data_loader.py`, `src/preprocessing.py`)
- **Dataset counts verified:** `100,000` ratings, `943` users, `1,682` movies, `19` genres (`u.genre`).
- **Missing-file handling:** `validate_dataset_files` raises `DatasetNotFoundError` with clear download instructions (`https://grouplens.org/datasets/movielens/100k/`) and target folder path.
- **Missing values & cleaning:**
  - `u.data`: `0` nulls and `0` duplicate `(user_id, movie_id)` pairs in raw data; `clean_ratings` validates `[1.0, 5.0]` bounds and deduplicates keeping the latest timestamp.
  - `u.item`: `video_release_date` (`1,682` nulls) is cleanly dropped; `imdb_url` (`3` nulls) and `release_date` (`1` null) are handled gracefully, leaving only 1 movie (`movie_id=267`, `"unknown"`) with `release_year = <NA>`.
  - `u.user`: `0` nulls across `943` user records.
- **Aggregations:** `compute_movie_stats` computes `rating_count`, `avg_rating`, `rating_std`, and Bayesian `weighted_rating` (`m=20`).

### B. Content-Based Filtering (`src/content_based.py`)
- **TF-IDF & Normalization:** Dual `TfidfVectorizer` setup combining genre tokens (`genre_weight=0.78`) and cleaned title + decade tokens (`metadata_weight=0.22`). Verified L2-normalized rows (`min norm = 1.0`, `max norm = 1.0`) and cosine similarity matrix (`diag = 1.0`).
- **Similarity & Exclusion:** `recommend_similar(1)` (*Toy Story (1995)*) returns genre-coherent titles (`Aladdin and the King of Thieves (1996)`, `Balto (1995)`, etc.) and excludes the queried `movie_id`.
- **Search & Filtering:** `search_movies` accurately filters by title substring (`regex=False`), genre, and release-year bounds.

### C. Collaborative Filtering (`src/collaborative.py`)
- **User-Movie Matrix:** Constructs sparse `csr_matrix` of shape `(943, 1682)` with `100,000` non-zero entries.
- **Mean-Centering & Similarity:** Correctly centers only observed ratings (`max |row sum| = 8.06e-5`), zeros self-similarity (`max |diag| = 0.0`), applies top-`K` (`k=35`) positive-neighbor filtering with shrinkage (`similarity_shrinkage=2.0`), and clips predictions to `[1.0, 5.0]`.
- **Rated Exclusion & Live Session Support:** Excludes already-rated movies for both dataset users (`user_id`) and live guest rating dictionaries (`user_ratings`).

### D. Hybrid Recommendation & Cold Start (`src/hybrid_recommender.py`)
- **Weight Normalization & Strategy Switching:** Normalizes `content_weight` and `collaborative_weight` to sum to `1.0`, validates invalid strategies (`ValueError`), and supports `"hybrid"`, `"content"`, and `"collaborative"`.
- **Cold-Start Fallback:** Unseen users (`user_id=999999`, `user_ratings={}`) fall back deterministically to `popular_fallback` (Bayesian `weighted_rating`) or `content_cold_start_fallback` when a `seed_movie_id` is supplied.

### E. Model Evaluation & Leakage Prevention (`src/evaluation.py`)
- **Zero Overlap:** `u1.base` (`80,000`) and `u1.test` (`20,000`) have `0` overlapping `(user_id, movie_id)` pairs and `0` unseen test users (`32` test movies have no ratings in `u1.base`).
- **Reproducibility:** Repeated runs of `evaluate_models` on `u1.base` / `u1.test` yield identical deterministic metrics.

### F. Streamlit Application (`app/main.py`, `app/dashboard.py`, `app/components.py`, `src/analytics.py`)
- All 5 pages (**Home Dashboard**, **Explore Movies**, **Movie Recommendations**, **Rate Movies**, **Analytics**) render without exceptions or Streamlit deprecation warnings.
- Interactive search, genre filtering, *"Similar"* button expansion, 1–5 star session rating updates, exclusion of rated movies, strategy switching, and Plotly charts all function during headless interactive `AppTest` runs.

---

## 3. Bugs and Weaknesses

| Severity | Location | Finding |
|---|---|---|
| **Medium** | `src/content_based.py` (`recommend_similar`), `data/ml-100k/u.item` | **Duplicate movie titles cause self-recommendation:** `u.item` contains **18 duplicate titles across 36 distinct `movie_id`s** (e.g., `movie_id=246` and `movie_id=268` are both `"Chasing Amy (1997)"`). Calling `cb.recommend_similar(246)` returns `movie_id=268` (`"Chasing Amy (1997)"`, score `1.0`) as the #1 recommendation. |
| **Medium** | `src/hybrid_recommender.py` L160–186 (`strategy="content"`) | **Seed movie not excluded & profile ignored in `"content"` branch:** When `user_ratings={181: 5.0}` and `seed_movie_id=50` are passed with `strategy="content"`, `recommend_for_user` ignores `seed_movie_id` and fails to exclude it—returning `movie_id=50` at rank #1 (`top3: [50, 172, 271]`). Conversely, when `user_id=1` (`user_ratings=None`) and `seed_movie_id=50` are passed with `strategy="content"`, `if seed_movie_id is not None and not user_ratings:` discards `user_id=1`'s entire rating profile. |
| **Medium** | `src/collaborative.py` L248–257 (`predict_all_for_user`) | **`user_id` history discarded when `user_ratings` is also supplied:** Calling `cf.predict_all_for_user(user_id=1, user_ratings={50: 5.0})` ignores `user_id=1`'s historical ratings and produces output identical to `user_ratings={50: 5.0}` alone. In `HybridRecommender.recommend()`, this creates a mismatch where Content-Based merges `user_id + user_ratings` while Collaborative Filtering only uses `user_ratings`. |
| **Low** | `src/collaborative.py` L311–313, `src/hybrid_recommender.py` L93–95, L175–177, L238–240 | **Silent relaxation of `min_rating_count`:** When fewer than `top_n` movies meet `min_rating_count`, `if len(filtered) >= top_n` is skipped silently and uncalibrated low-count movies are returned without notifying the caller or UI user. |
| **Low** | `app/dashboard.py` L102–105 vs. `app/main.py` L38–58 | **Cache staleness after re-evaluation:** Clicking *"Re-run Live Evaluation"* in the Analytics tab writes a fresh `models/hybrid_recommender.joblib` to disk, while `load_system_resources()` (`@st.cache_resource`) retains the previously cached model instance in memory until restart. |
| **Low** | `venv` on host Windows environment | **Windows Application Control blocks `venv` C-extensions:** Running `.\venv\Scripts\python.exe -m pytest -v` fails during collection with `ImportError: DLL load failed while importing pandas_parser: An Application Control policy has blocked this file` (`pip.exe` is similarly blocked). `run.bat` mitigates this by probing `venv` imports and falling back to system `python`, where all packages run cleanly. |

---

## 4. ML Algorithm Issues

1. **Uncalibrated Score Fusion in Hybrid Ranking (`src/hybrid_recommender.py` L223–231):**
   - `content_score` (TF-IDF cosine similarity) and `cf_score` (`(predicted_rating - 1.0) / 4.0`) have different empirical distributions and spreads. Combining them directly without per-user min-max or z-score normalization allows higher-variance signals to dominate unevenly.
   - This explains why on `u1.base` / `u1.test`, **Hybrid (`0.4 CB / 0.6 CF`)** achieves the best **RMSE (`1.0079`)** but lower **Precision@10 (`0.0967`)** than pure **Collaborative Filtering (`0.1230`)** for warm users.
2. **Evaluation Ranking vs. Production Ranking Divergence (`src/evaluation.py` L168–204):**
   - `evaluate_models` filters ranking candidates to `rating_count >= 5` and sorts purely by raw score, whereas `HybridRecommender.recommend()` defaults to `min_rating_count=10` and applies `weighted_rating` and `rating_count` as secondary tie-breakers.
   - `HybridRecommender.predict_rating()` does not accept per-call `content_weight` / `collaborative_weight` overrides (unlike `recommend()`).
3. **Cold-Start & Sparse-Profile CF Sensitivity (`src/collaborative.py` L21, L179–193):**
   - `min_common_items` defaults to `1`. While L2 normalization across full training-user rating vectors prevents `1.0` similarity spikes (`0` users with `sim >= 0.999` for a 1-rating guest), predictions for 1- or 2-rating guests still lack explicit co-rating significance weighting (e.g., `min(n_common, gamma) / gamma`).
4. **Content Representation Ceiling:**
   - Because MovieLens 100K provides only titles, release years, and 19 broad genres (no plot summaries, cast, or directors), pure Content-Based `Precision@10` is inherently constrained (`0.0496`).
5. **Single-Fold Benchmark:**
   - `models/evaluation_results.json` reports only fold 1 (`u1.base` / `u1.test`) rather than 5-fold cross-validation across `u1`–`u5`.

---

## 5. Data Leakage Findings

- **Evaluation Pipeline Status: Clean (No Test Leakage Found).**
  - `src/evaluation.py` L90–92 explicitly drops `rating_count`, `avg_rating`, `rating_std`, and `weighted_rating` from `base_movies_df` and recomputes them strictly from `train_ratings` before fitting `ContentBasedRecommender`, `CollaborativeFilteringRecommender`, and `HybridRecommender`.
  - Pairwise overlap check between `u1.base` and `u1.test`: **`0` overlapping `(user_id, movie_id)` pairs**.
  - Per-user split (`train_test_split_per_user`) overlap check: **`0` overlapping pairs**.
- **API Safety Caveat:** Outside `evaluate_models`, `HybridRecommender.fit(train_ratings, movies_df)` trusts the `movies_df` passed to it; callers conducting custom offline splits must ensure `movies_df` does not carry full-dataset rating statistics.

---

## 6. Code Quality & Unused Code / Artifacts

- **Unused constant:** `CINEMA_PALETTE` in `src/analytics.py` (L12–20) is never referenced anywhere.
- **Duplicate serialized artifacts:** `models/content_based.joblib` (~12.2 MB) and `models/collaborative.joblib` (~6.6 MB) duplicate sub-models already embedded inside `models/hybrid_recommender.joblib` (~19.5 MB); `app/main.py` only loads `hybrid_recommender.joblib`.
- **Empty directory:** `notebooks/` contains no files.
- **Legacy script path sensitivity:** `src/inspect_data.py` uses relative `"data/ml-100k/u.data"` paths (breaks if run outside project root), unlike `src/data_loader.py` which resolves via `PROJECT_ROOT`.
- **Untested public methods:** `HybridRecommender.predict_rating()`, `CollaborativeFilteringRecommender.get_user_item_matrix_df()`, and `ContentBasedRecommender` all-low-ratings (`< 3.0`) / empty-profile paths lack dedicated tests.

---

## 7. Actual Test & Verification Results

All tests below were executed directly during this audit without fabrication:

1. **Unit Test Suite (`python -m unittest discover -s tests -v`):**
   - **Result:** **Ran 15 tests in 5.926s — `OK` (15/15 passed)**
   - Breakdown:
     - `tests/test_data_loader.py`: 6/6 passed (dataset counts, missing-dataset error, individual loaders, rating deduplication/filtering, movie cleaning & merge, rating distribution stats).
     - `tests/test_recommendations.py`: 4/4 passed (title/genre search, content-based similarity, CF rated-movie exclusion, CF custom session ratings).
     - `tests/test_hybrid.py`: 5/5 passed (existing-user hybrid recs, session rated exclusion, unseen-user cold-start fallback with/without seed movie, strategy switching & Joblib serialization, analytics & leak-free evaluation).
2. **`venv` Pytest Check (`.\venv\Scripts\python.exe -m pytest -v`):**
   - **Result:** **Failed at collection (3 errors in 0.78s)** due to host Windows Application Control blocking `venv\Lib\site-packages\pandas\_libs\pandas_parser*.pyd`.
3. **Streamlit Interactive App Check (`streamlit.testing.v1.AppTest`):**
   - **Result:** **Passed with 0 exceptions** across Home Dashboard, Explore Movies (search `"Star Wars"`, genre `"Sci-Fi"`, clicking `"Similar"` -> `selected_seed_movie_id=50`), Rate Movies (saving rating `{50: 4.0}`), Movie Recommendations (switching `"hybrid"`, `"content"`, `"collaborative"`, and `"Existing Dataset User"`), and Analytics.
4. **Offline Benchmark Verification (`u1.base` / `u1.test`, 80,000 train / 20,000 test, 456 evaluated users, `K=10`, relevance `>= 4.0`):**

| Model | RMSE | MAE | Precision@10 | Recall@10 |
|---|---:|---:|---:|---:|
| Content-Based Filtering | 1.0493 | 0.8362 | 0.0496 | 0.0226 |
| Collaborative Filtering | 1.0105 | 0.7981 | 0.1230 | 0.0474 |
| Hybrid Recommendation (`0.4 CB / 0.6 CF`) | 1.0079 | 0.8027 | 0.0967 | 0.0417 |

---

## 8. Recommended Fixes (Prioritized)

### Priority 1 (Correctness & Edge-Case Bugs)
1. **Fix `strategy="content"` + `seed_movie_id` handling in `src/hybrid_recommender.py`:**
   - Always exclude `seed_movie_id` when `exclude_rated=True`, including when `user_ratings` is non-empty.
   - Blend `seed_sims` and `profile_scores` consistently when both a user profile (`user_id` or `user_ratings`) and `seed_movie_id` are provided, matching the `"hybrid"` branch.
2. **Unify `user_id` + `user_ratings` resolution in `src/collaborative.py`:**
   - Allow `predict_all_for_user` / `_compute_neighbor_weights_for_ratings` to merge known `user_id` ratings with overlay `user_ratings` (with `user_ratings` taking precedence), so CF and Content-Based always operate on the exact same effective rating set.
3. **Deduplicate same-title entries in `ContentBasedRecommender.recommend_similar` (`src/content_based.py`):**
   - Exclude movies whose `clean_title` (or normalized `title`) matches the target movie (or deduplicate by `clean_title`), preventing MovieLens 100K duplicate-ID titles like *Chasing Amy (1997)* (`246` / `268`) from recommending themselves.

### Priority 2 (ML Quality & Evaluation Rigor)
4. **Calibrate Hybrid score fusion & add significance weighting:**
   - Apply min-max normalization across candidate `content_score` and `cf_score` distributions before weighted fusion, and evaluate significance-weighted CF (`min(overlap, gamma) / gamma`).
5. **Align evaluation ranking with `HybridRecommender.recommend()` and add 5-fold CV:**
   - Use identical `min_rating_count` and tie-breaking logic in `evaluate_models`, and support 5-fold evaluation across `u1`–`u5`.
6. **Add dynamic weights to `HybridRecommender.predict_rating()`:**
   - Accept optional `content_weight` and `collaborative_weight` parameters to match `recommend()`.

### Priority 3 (Test Coverage & Code Hygiene)
7. **Expand unit & UI tests (`tests/`):**
   - Add tests for `HybridRecommender.predict_rating()`, `get_user_item_matrix_df()`, `strategy="content"` with `seed_movie_id` + `user_ratings`, duplicate-title exclusion in `recommend_similar`, `user_id + user_ratings` consistency, invalid arguments (`ValueError`), and an automated `AppTest` UI smoke test.
8. **Clean up unused artifacts & cache invalidation:**
   - Remove unused `CINEMA_PALETTE` from `src/analytics.py`, avoid writing redundant standalone `content_based.joblib` / `collaborative.joblib` unless explicitly requested, clear `st.cache_resource` after *"Re-run Live Evaluation"* in `app/dashboard.py`, and remove or mark `notebooks/` / `src/inspect_data.py` clearly.

---

## 9. Final Project Readiness Assessment

- **Assessment:** **Conditionally Ready (Strong Academic Prototype — 3 Medium Bugs to Fix for Full Polish).**
- **Rationale:** All core ML modules, data pipelines, leak-free evaluation metrics, unit tests (`15/15` passing on system Python), and the 5-page Streamlit application work end-to-end with genuine ML algorithms and reproducible outputs. Resolving the three Priority 1 edge-case bugs (duplicate-title exclusion, `"content"` + `seed_movie_id` handling, and `user_id` + `user_ratings` consistency in CF) and adding the missing unit tests will bring the codebase to high-reliability engineering quality.
