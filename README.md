# CineMatch AI — Hybrid Movie Recommendation System

**CineMatch AI** is a modular, machine-learning movie recommendation web application built on the **MovieLens 100K** benchmark. It combines **TF-IDF Content-Based Filtering**, **Mean-Centered User-Based Collaborative Filtering**, and a **Configurable Weighted Hybrid Engine** inside a dark-themed **Streamlit** interface with interactive **Plotly** analytics and leak-free offline evaluation.

---

## 1. Problem Statement

Streaming catalogs contain thousands of titles across overlapping genres, creating two core discovery challenges:
1. **Sparsity & Preference Modeling:** In MovieLens 100K, **$93.70\%$** of the user-movie rating matrix is unobserved, making accurate rating prediction and top-$N$ ranking difficult from sparse signals alone.
2. **Cold-Start Discovery:** New users without any rating history cannot receive collaborative recommendations unless a system falls back gracefully to content similarity or Bayesian popularity ranking.

---

## 2. Objectives

- Build a clean, leak-free ingestion and preprocessing pipeline for the MovieLens 100K dataset.
- Implement **Content-Based Filtering** using `TfidfVectorizer` and cosine similarity over genres, movie titles, and release decades, with duplicate-title deduplication.
- Implement **User-Based Collaborative Filtering** using a sparse user-movie matrix, user mean-centering, and shrinkage-regularized cosine neighborhoods.
- Fuse both models in a **Hybrid Recommendation Engine** with live strategy switching, weight tuning, rated-movie exclusion, and cold-start fallbacks.
- Provide an interactive **Streamlit** application with title/genre search, live session ratings (1–5 stars), and **Plotly** analytics.
- Benchmark all three approaches without data leakage using **RMSE**, **MAE**, **Precision@10**, and **Recall@10**.

---

## 3. Main Features

- **Home Dashboard:** Overview KPIs, personalized hybrid recommendations (or cold-start fallback), most popular titles, and critically acclaimed classics.
- **Explore Movies:** Title search, genre filtering across 19 categories, release-year range slider, multi-criteria sorting, one-click *"Similar"* TF-IDF matching, and inline rating popovers.
- **Movie Recommendations:** Switch between **Hybrid**, **Content-Based**, and **Collaborative Filtering**; adjust Content vs. Collaborative blend weights live; test with **Your Session Ratings** or any **MovieLens User (1–943)**; and anchor with an optional *"Because you liked..."* seed movie.
- **Rate Movies:** Rate films from 1 to 5 stars in-session; recommendations update dynamically and exclude already-rated movies (including duplicate-ID title variants).
- **Analytics & Model Evaluation:** Interactive Plotly charts for rating distributions, genre distributions, popularity, minimum-threshold top-rated films, and offline benchmark comparisons.

---

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.11+ |
| **Data & Math** | Pandas, NumPy, SciPy |
| **Machine Learning** | Scikit-learn (`TfidfVectorizer`, `cosine_similarity`, `normalize`), Joblib |
| **Web Interface** | Streamlit |
| **Visualizations** | Plotly (interactive dashboard), Matplotlib (benchmark charts) |
| **Testing** | Python `unittest`, Streamlit `AppTest` |
| **Dataset** | MovieLens 100K (GroupLens Research) |

---

## 5. Dataset Information & Setup

CineMatch AI uses the official **MovieLens 100K** dataset collected by the GroupLens Research Project at the University of Minnesota ([Harper & Konstan, 2015](https://grouplens.org/datasets/movielens/100k/)).

- **Dataset URL:** https://grouplens.org/datasets/movielens/100k/
- **Verified Statistics:**
  - **100,000** ratings (scale 1–5)
  - **943** users (minimum 20 ratings per user)
  - **1,682** movies across **19** genre indicators (including 18 duplicate-title entries handled by deduplication)
  - **93.70%** matrix sparsity (mean rating `3.53`, median `4.0`)

### Expected Files inside `data/ml-100k/`
- `u.data` — User-movie ratings (`user_id`, `movie_id`, `rating`, `timestamp`)
- `u.item` — Movie titles, release dates, IMDb URLs, and 19 binary genre columns
- `u.user` — User demographics (`user_id`, `age`, `gender`, `occupation`, `zip_code`)
- `u.genre` — Genre index mapping
- `u1.base`, `u1.test` — Official 80%/20% train/test split used for offline benchmarking

### Dataset Download & Extraction (Windows PowerShell)
> **Dataset Redistribution Notice:** Per the GroupLens MovieLens 100K usage license, the raw dataset files are excluded from this repository via `.gitignore`. Download and extract them before launching the app:

```powershell
# Download official MovieLens 100K archive and extract into data\ml-100k\
New-Item -ItemType Directory -Force -Path data | Out-Null
Invoke-WebRequest -Uri "https://files.grouplens.org/datasets/movielens/ml-100k.zip" -OutFile "data\ml-100k.zip"
Expand-Archive -Path "data\ml-100k.zip" -DestinationPath "data" -Force
Remove-Item "data\ml-100k.zip"
```

Verify that `data\ml-100k\u.data`, `data\ml-100k\u.item`, `data\ml-100k\u.user`, and `data\ml-100k\u.genre` exist (not nested under `data\ml-100k\ml-100k\`). If extracting manually from https://grouplens.org/datasets/movielens/100k/, extract `ml-100k.zip` into `data\` so the files reside directly inside `data\ml-100k\`.

---

## 6. System Architecture

```text
CineMatch-AI/
├── .streamlit/
│   └── config.toml                # Dark cinema theme configuration
├── data/
│   └── .gitkeep                   # Local MovieLens 100K goes in data/ml-100k/
├── src/
│   ├── data_loader.py             # Dataset validation & loading (u.data, u.item, u.user, u.genre)
│   ├── preprocessing.py           # Cleaning, deduplication, year/genre parsing, Bayesian stats
│   ├── content_based.py           # TF-IDF vectorization, cosine similarity, search & title dedup
│   ├── collaborative.py           # Sparse user-item matrix, mean-centered User-CF & session merge
│   ├── hybrid_recommender.py      # Weighted hybrid fusion, strategy routing & cold-start fallbacks
│   ├── evaluation.py              # Leak-free train/test evaluation & Joblib/PNG artifact export
│   ├── analytics.py               # KPI aggregations & dark-theme Plotly chart builders
│   └── inspect_data.py            # Standalone exploratory data check script
├── app/
│   ├── main.py                    # Multi-page Streamlit application & session state
│   ├── dashboard.py               # Analytics & model evaluation views
│   └── components.py              # Dark streaming CSS, KPI strip & movie card components
├── models/
│   ├── evaluation_results.json    # Saved offline benchmark results
│   └── evaluation_comparison.png  # Saved Matplotlib benchmark comparison figure
├── tests/
│   ├── test_data_loader.py        # Dataset loading & preprocessing tests
│   ├── test_recommendations.py    # Search, Content-Based, duplicate-title & CF tests
│   ├── test_hybrid.py             # Hybrid fusion, seed-movie, cold-start & evaluation tests
│   └── test_app.py                # End-to-end Streamlit AppTest across all 5 pages
├── requirements.txt
├── run.bat
├── .gitignore
└── README.md
```

---

## 7. Recommendation Algorithms

### A. Content-Based Filtering (`src/content_based.py`)
1. Builds two weighted text representations per movie:
   - **Genre corpus (`0.78` weight):** Active genre tokens preserving multi-word labels (`Sci_Fi`, `Film_Noir`).
   - **Metadata corpus (`0.22` weight):** Cleaned movie title (1–2 n-grams, English stop words removed) + release decade token (e.g., `decade_1990s`).
2. Fits `TfidfVectorizer` on each corpus, stacks and L2-normalizes the sparse matrix, and computes cosine similarity across all 1,682 titles.
3. For user profiles, aggregates weighted feature vectors from positively rated movies (`rating >= 3.0`, falling back to all rated movies if all are below `3.0`).
4. **Duplicate-Title Deduplication:** Normalizes titles and deduplicates ranked outputs so duplicate-ID catalog entries (e.g., *Chasing Amy (1997)* IDs `246` and `268`) cannot recommend themselves or appear twice.

### B. Collaborative Filtering (`src/collaborative.py`)
1. Constructs a sparse `943 x 1,682` CSR user-movie rating matrix ($R$).
2. Subtracts each user's mean rating ($\mu_u$) from observed entries to remove individual rating scale bias.
3. Computes user-user cosine similarity on the mean-centered matrix and selects the top $K = 35$ positive-similarity neighbors.
4. Predicts rating $\hat{r}_{u, i}$ using shrinkage-regularized ($\lambda = 2.0$) weighted neighbor deviations, clipped to $[1.0, 5.0]$:
   $$\hat{r}_{u, i} = \mu_u + \frac{\sum_{v \in N_k(u)} \text{sim}(u, v) \cdot (R_{v, i} - \mu_v)}{\lambda + \sum_{v \in N_k(u)} |\text{sim}(u, v)|}$$
5. Merges historical `user_id` ratings with explicit session `user_ratings` (with session ratings overriding overlapping items and self-similarity zeroed).

### C. Hybrid Recommendation Engine (`src/hybrid_recommender.py`)
1. Normalizes CF predicted ratings from $[1, 5]$ to $[0, 1]$ and computes the configurable weighted blend (default $w_c = 0.40$, $w_{cf} = 0.60$):
   $$\text{Score}_{\text{hybrid}} = w_c \cdot S_{\text{content}} + w_{cf} \cdot S_{\text{CF}}$$
2. Supports `"hybrid"`, `"content"`, and `"collaborative"` strategies, consistently blending optional `seed_movie_id` similarity (`0.5 * seed + 0.5 * profile`) and excluding rated/seed titles.
3. **Cold-Start Handling:** Unseen users with zero ratings fall back to Content-Based similarity if a `seed_movie_id` is selected, or Bayesian `weighted_rating` popular acclaim otherwise.

---

## 8. Installation Instructions (Windows PowerShell)

Run all commands from the project root directory (`CineMatch-AI/`):

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install required dependencies
pip install -r requirements.txt
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use Command Prompt with `venv\Scripts\activate.bat`.)*

> **Windows Smart App Control / Application Control Note:** On Windows environments where Application Control enforces signature policies on newly downloaded `.pyd` extensions inside user-created `venv` folders, importing `pandas` from `venv` may fail with a DLL policy error. Do **not** disable Windows security; use your trusted system `python` interpreter (`python -m streamlit run app/main.py`) or launch via `run.bat`, which automatically checks `venv` imports and falls back to system `python` if blocked.

---

## 9. Application Execution Instructions

### Launch the Streamlit Web Application
```powershell
streamlit run app/main.py
```
Or double-click **`run.bat`** from Windows Explorer / run `.\run.bat` in PowerShell.

### Run the Offline Evaluation Benchmark (Optional)
Recomputes `models/hybrid_recommender.joblib`, `models/evaluation_results.json`, and `models/evaluation_comparison.png`:
```powershell
python -m src.evaluation
```

### Run All Unit & Streamlit Regression Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 10. Evaluation Metrics & Actual Results

Models are evaluated on the official MovieLens 100K **80/20 split** (`u1.base`: `80,000` training ratings; `u1.test`: `20,000` held-out test ratings; `456` evaluated users with relevant held-out items $\ge 4.0$). Movie aggregates used during training (`rating_count`, `avg_rating`, `weighted_rating`) are recomputed strictly from `u1.base` to ensure zero test leakage.

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ |
|---|---:|---:|---:|---:|
| Content-Based Filtering | 1.0493 | 0.8362 | 0.0496 | 0.0226 |
| Collaborative Filtering | 1.0105 | 0.7981 | **0.1230** | **0.0474** |
| Hybrid Recommendation (`0.4 CB / 0.6 CF`) | **1.0079** | 0.8027 | 0.0967 | 0.0417 |

**Key Observations:**
- **Hybrid Recommendation** achieves the lowest **RMSE (`1.0079`)**, smoothing extreme rating prediction errors.
- **Collaborative Filtering** achieves the strongest **Precision@10 (`0.1230`)** and **Recall@10 (`0.0474`)** for warm-start users, while **Content-Based** and **Hybrid** solve cold-start and seed-movie discovery.

---

## 11. Screenshots & Visual Outputs

### Model Evaluation Comparison Chart
![CineMatch AI Model Evaluation Comparison](models/evaluation_comparison.png)

### Application Pages (`streamlit run app/main.py`)
1. **Home Dashboard** — Dark cinema hero header, dataset KPIs, personalized hybrid recommendations (or cold-start acclaimed fallback), most popular movies, and top-rated classics.
2. **Explore Movies** — Real-time title search, genre/year filtering, sorting, inline 1–5 star rating popovers, and one-click *"Similar"* TF-IDF matching.
3. **Movie Recommendations** — Strategy selector (`Hybrid`, `Content-Based`, `Collaborative`), live weight slider, session vs. dataset user profile toggle, and seed movie selector.
4. **Rate Movies** — Interactive 1–5 star session rating manager that updates personalized picks live and automatically excludes rated films.
5. **Analytics** — Interactive Plotly charts for rating score distributions, genre distributions, popularity, minimum-threshold top-rated titles, and offline benchmark comparisons.

---

## 12. Limitations & Future Enhancements

### Limitations
- **Sparse Metadata in MovieLens 100K:** Only titles, release dates, and 19 coarse genres are available (no plot synopses, directors, or cast), limiting pure Content-Based precision.
- **In-Memory Session Ratings:** Session ratings live in `st.session_state` and reset on browser refresh (by design, avoiding authentication).
- **Offline Poster Fallbacks:** `u.item` provides IMDb lookup links rather than direct image URLs, so movie cards display deterministic dark-cinema poster fallbacks.
- **Single-Fold Default Benchmark:** Default evaluation reports official fold 1 (`u1.base` / `u1.test`) rather than 5-fold averaging across `u1`–`u5`.

### Future Enhancements
- Add matrix factorization (`TruncatedSVD` / SVD++) and item-based collaborative filtering comparisons.
- Support 5-fold cross-validation across `u1`–`u5` and per-user score calibration (min-max / z-score) prior to hybrid fusion.
- Enrich content vectors with plot overviews and cast/crew metadata.
- Add optional local SQLite persistence for returning users.
