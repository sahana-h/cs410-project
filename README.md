# Plot & Review-Based Movie Recommendation System

**CS 410 — Text Information Systems** | Callum Anderson, Sahana Hariharan, Michael Pollack, Alex Yang

A hybrid movie recommender that combines a manual TF-IDF representation of plot summaries, VADER-derived sentiment scores from Rotten Tomatoes critic reviews, and TMDB global vote averages. A user's watch history (movie titles + 1–10 ratings) is converted into a rating-centered TF-IDF centroid; candidate movies are scored as `0.7 * plot_sim + 0.1 * sentiment + 0.2 * norm_vote` and ranked. All TF-IDF / cosine / scoring math is implemented from scratch.

## Quickstart

```bash
# 1. Create a venv and install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Open and run the notebook (data is already in data/, no download needed)
jupyter notebook demo.ipynb
```

The notebook builds the model, reproduces the ablation table (Interstellar / Martian / Gravity / Arrival), and runs the hold-out evaluation on real user `890.0`. **No CLI flags or config — just run all cells top-to-bottom.**

The interactive CLI is also available:
```bash
python main.py                  # type your own ratings
python main.py --evaluate       # hold-out eval after recommending
```

## Dependencies

```
pandas, numpy, nltk, notebook, ipykernel
```

All algorithmic logic (TF-IDF, cosine similarity, user-profile construction, scoring, baselines, evaluation) is plain Python stdlib (`math`, `collections.Counter`, `difflib`, `re`). No `sklearn` or vectorizer libraries.

The notebook auto-downloads the NLTK VADER lexicon (`nltk.download('vader_lexicon')`) on first run.

## Data

**The four CSVs are included in `data/`** — no Kaggle account or download step required for graders. Total bundled size is ~1.4 GB.

| File | Rows | Source |
|---|---|---|
| `tmdb_6000_movie_dataset.csv` | 5,790 movies | [TMDB 6000 Movie Dataset with Ratings (Kaggle)](https://www.kaggle.com/datasets/aayushsoni4/tmdb-6000-movie-dataset-with-ratings) |
| `tmdb_6000_movie_ratings.csv` | 24.5M ratings | same Kaggle dataset (used for the User 890.0 hold-out evaluation) |
| `rotten_tomatoes_movies.csv` | 143K movies | [Clapper RT Movies and Reviews (Kaggle)](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews) |
| `rotten_tomatoes_movie_reviews.csv` | 1.4M reviews | same Kaggle dataset |

The `data/` directory is gitignored (CSVs are too large for a normal git repo); they are shipped with the project archive separately.

## Directory map

```
.
├── demo.ipynb               # End-to-end reproducible demo (start here)
├── main.py                  # Interactive CLI: enter ratings, get recs
├── test_real_user.py        # Quick eval script on an arbitrary 30–50-rating user
├── tune.py                  # Grid search over (alpha, beta, gamma)
├── requirements.txt
├── data/                    # The four bundled CSVs (gitignored, but shipped with the archive)
├── cache/                   # Pickled fitted recommender (gitignored, auto-created)
└── src/
    ├── preprocessing.py     # CSV loading, text cleaning, TMDB↔RT title matching (exact + difflib fuzzy)
    ├── tfidf.py             # Manual TFIDFVectorizer + sparse-dict cosine similarity
    ├── sentiment.py         # VADER per-review compound → 0–1, averaged per movie
    ├── user_profile.py      # Rating-centered weighted TF-IDF centroid; title lookup
    ├── baseline.py          # RatingBaseline (vote-avg only) and PlotTFIDFBaseline (no reviews)
    └── recommender.py       # HybridRecommender — fit, recommend(mode=...), evaluate
```

## Runtime

- **First run of `demo.ipynb`:** ~10–30 minutes. Most of the time is spent on (a) chunked load of the 1.4M-row RT reviews CSV, (b) VADER sentiment scoring of every review, and (c) fuzzy title matching with `difflib`. The fitted recommender is pickled to `cache/recommender.pkl` (~hundreds of MB).
- **Subsequent runs:** a few seconds. The cache is reloaded and only the recommendation / evaluation cells re-execute.
- **First run of the User 890.0 evaluation cell:** an additional minute or so to chunk-scan the 24M-row ratings CSV. The user's filtered ratings are also cached under `cache/`.

Delete `cache/` to force a clean rebuild.

## Notes on reproducibility

The hold-out evaluation (`HybridRecommender.evaluate`) uses `random.shuffle` to pick the held-out subset. Concrete `Recall@50` / `MRR` values therefore depend on the random seed; the demo seeds with `random.seed(42)` for repeatability within a run. The numbers will not exactly match the report (`Recall@50 ≈ 0.1667`, `MRR ≈ 0.2000`) — that run used a different seed; the algorithm is identical.
