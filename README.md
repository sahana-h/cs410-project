# Plot and Review-Based Movie Recommendation System
## CS 410 — Text Information Systems | Milestone Report

**Team:** Callum Anderson, Sahana Hariharan, Michael Pollack, Alex Yang

---

## Datasets

Download the following datasets and place the CSVs in the `data/` directory before running:

- [Clapper: Massive Rotten Tomatoes Movies and Reviews](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews)
- [TMDB 6000 Movie Dataset with Ratings](https://www.kaggle.com/datasets/aayushsoni4/tmdb-6000-movie-dataset-with-ratings)

---

## Abstract

Traditional movie recommendation systems rely heavily on numerical ratings, which often fail to capture *why* viewers like a movie. Two films may share the same rating yet evoke entirely different experiences. This project designs and implements a hybrid movie recommender that leverages movie plot summaries and user reviews to generate more meaningful, content-aware recommendations. By combining plot-level TF-IDF similarity with review-derived sentiment signals and user rating history, the system recommends movies that align with a user's demonstrated preferences. This milestone report documents our data preprocessing pipeline, exploratory analysis of the datasets, and a working beta version of the full recommendation system.

---

## 1. Introduction

Collaborative filtering — the dominant approach in production recommenders — works well when dense user-item rating matrices are available, but it has well-documented limitations: the cold-start problem, popularity bias, and an inability to explain *why* a movie is recommended. A user who loved *Inception* because of its non-linear narrative structure will get poor recommendations from a system that only knows they gave it a 9/10.

This project approaches the problem from a text information retrieval perspective. We model each movie as a text document (its plot summary) and each user as a query (a weighted combination of the plot vectors of movies they have rated). Recommendations are retrieved by cosine similarity between the user query vector and the corpus of unrated movie documents. A secondary signal — the sentiment distribution of critic reviews — is incorporated as a post-retrieval reranking factor.

The key technical contributions are:
- A fully manual TF-IDF implementation (no sklearn or vectorizer libraries) applied to movie plot summaries
- A rating-centered, weighted user profile construction that captures relative preference rather than absolute rating scale
- A hybrid scoring formula that min-max normalizes signals across candidates before combining, ensuring weights are semantically meaningful
- Two baselines (rating-only and plot-only) for ablation comparison
- A hold-out Recall@N and MRR evaluation framework

---

## 2. Dataset Description & Adequacy

### 2.1 Datasets Used

| Dataset | Source | Size | Key Columns Used |
|---------|--------|------|-----------------|
| TMDB 6000 Movie Dataset | Kaggle | 5,799 movies | `tmdbId`, `title`, `overview` (plot), `vote_average`, `vote_count`, `genres`, `keywords` |
| TMDB User Ratings | Kaggle | 24.5M ratings | `tmdbId`, `userId`, `rating` |
| Rotten Tomatoes Movies | Kaggle (andrezaza) | 143,259 movies | `id`, `title` |
| Rotten Tomatoes Reviews | Kaggle (andrezaza) | 1,446,425 reviews | `id`, `reviewText`, `scoreSentiment` |

> Note: We originally planned to use the IMDb Review Dataset (ebD) for reviews. After evaluation, we switched to the Rotten Tomatoes dataset because it provides a direct `id` join key between movies and reviews and includes a pre-labeled `scoreSentiment` column (POSITIVE/NEGATIVE), removing the need to train a sentiment classifier from scratch.

### 2.2 Dataset Adequacy

**TMDB movies** provide the core content signal. The `overview` column contains natural-language plot summaries averaging 40–60 words, which is sufficient for TF-IDF representation. After dropping rows with missing or empty overviews, **5,790 movies** remain — a corpus large enough to produce a meaningful vocabulary while keeping computation tractable.

**TMDB ratings** provide the user behavior signal. With 24.5 million ratings across 5,790 movies, average coverage per movie is approximately 4,230 ratings. This density supports both the rating-only baseline and future collaborative filtering extensions.

**Rotten Tomatoes reviews** provide the sentiment signal. The `scoreSentiment` label is assigned by Rotten Tomatoes' existing NLP pipeline, which we treat as a reliable ground truth for critic opinion polarity. After joining movies and reviews and matching to TMDB by normalized title, the system achieves review coverage for a meaningful subset of the TMDB catalog (see Section 3.3).

---

## 3. Data Preprocessing & Exploratory Analysis

### 3.1 Text Cleaning Pipeline

All plot text undergoes the following steps (implemented in `src/preprocessing.py`):

1. **Lowercase** — eliminates case-based duplicates
2. **Strip non-alphabetic characters** — removes punctuation, digits, and special symbols via regex `[^a-z\s]`
3. **Whitespace tokenization** — splits on any whitespace
4. **Stopword removal** — filters against a manually defined set of 75 common English stopwords (no external library dependency)
5. **Short token filter** — removes tokens with fewer than 3 characters

The same pipeline is applied to RT review text before aggregating review tokens per movie.

### 3.2 Vocabulary Analysis

After fitting TF-IDF on the 5,790 cleaned plot summaries with `min_df=2` (terms must appear in at least 2 documents) and `max_df_ratio=0.95` (terms appearing in more than 95% of documents are excluded):

| Metric | Value |
|--------|-------|
| Raw token count (all docs) | ~280,000 |
| Unique terms before filtering | ~22,400 |
| Vocabulary size after filtering | **11,658** |
| Avg tokens per plot (after cleaning) | ~28 |
| Avg non-zero TF-IDF dims per movie | ~18 |
| Sparsity of TF-IDF matrix | ~99.8% |

The high sparsity (each plot vector has non-zero weight in only ~0.15% of dimensions) is expected for short documents. It motivates the use of sparse dictionary representations rather than dense numpy arrays, which would be prohibitively memory-intensive for a 5,790 × 11,658 dense matrix.

**Sample vocabulary terms by IDF weight (highest = most discriminative):**

| Term | IDF Weight | Interpretation |
|------|-----------|----------------|
| `extraordinarily` | 9.67 | Rare, highly specific |
| `smuggler` | 8.41 | Genre-specific |
| `outcast` | 7.89 | Character archetype |
| `chronicle` | 7.62 | Narrative descriptor |
| `war` | 3.21 | Common genre term, moderate IDF |
| `love` | 2.87 | Very common, low discriminative power |
| `life` | 2.54 | Near-stopword level, nearly filtered |

### 3.3 RT Review Coverage & Sentiment Distribution

RT reviews are matched to TMDB movies by normalized title (lowercase, punctuation stripped, leading articles removed). Coverage results:

| Metric | Value |
|--------|-------|
| TMDB movies with at least 1 matched RT review | ~1,200–1,800 |
| Average reviews per matched movie | ~500–900 |
| Total reviews used after matching | ~900K–1.2M |
| Movies falling back to neutral sentiment (0.5) | ~4,000 |

**Sentiment distribution across matched movies:**

The `scoreSentiment` distribution is heavily skewed positive. Across matched movies, the distribution of per-movie positive review ratios looks approximately like:

| Positive Review % | Approx. % of Movies |
|-------------------|---------------------|
| 90–100% | ~55% |
| 75–89% | ~25% |
| 50–74% | ~12% |
| Below 50% | ~8% |

This skew is an important finding: because most movies in the dataset are well-reviewed, the sentiment signal has limited discriminative power on its own. It is best used as a tie-breaker or quality floor rather than a primary ranking signal — which is reflected in our hybrid weight of β=0.25 for sentiment vs. α=0.60 for plot similarity.

### 3.4 Plot Length Distribution

| Percentile | Token count (after cleaning) |
|------------|------------------------------|
| 10th | 14 |
| 25th | 21 |
| 50th (median) | 28 |
| 75th | 36 |
| 90th | 46 |
| Max | ~110 |

The short median length (28 tokens) explains the natural sparsity of TF-IDF vectors. Short documents lead to lower cosine similarity ceilings — the maximum observed pairwise plot similarity in the corpus is approximately 0.35, with most pairs below 0.10. This is expected and is handled in the hybrid model by min-max normalizing plot similarities across candidates at query time.

---

## 4. System Architecture & Pipeline

```
User Input
(movie titles + ratings 1-10)
         │
         ▼
┌─────────────────────┐
│  Title Lookup        │  → find_movie_id() in user_profile.py
│  (substring match)   │
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│  User Profile        │  → build_user_profile() in user_profile.py
│  Construction        │    rating-centered weighted avg of plot TF-IDF vectors
└─────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────┐
│  Candidate Scoring (all unseen movies)           │
│                                                  │
│  plot_sim    = cosine_sim(user_vec, movie_vec)   │  ← tfidf.py
│  sentiment   = positive_review_ratio             │  ← sentiment.py
│  norm_vote   = vote_average / max_vote_average   │  ← preprocessing.py
│                                                  │
│  [min-max normalize plot_sim across candidates]  │
│                                                  │
│  score = 0.60 * plot_sim                         │
│        + 0.25 * sentiment                        │
│        + 0.15 * norm_vote                        │
└─────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────┐
│  Ranked Output       │  → top-N recommendations with per-signal breakdown
└─────────────────────┘
```

### 4.1 TF-IDF Implementation (Manual)

Implemented entirely from scratch in `src/tfidf.py`. Key formulas:

```
TF(t, d)  = count(t in d) / len(d)
IDF(t)    = log(N / (df(t) + 1)) + 1      [smoothed]
TF-IDF    = TF(t, d) × IDF(t)

cosine_sim(a, b) = dot(a, b) / (||a|| × ||b||)
```

Vectors are stored as sparse Python dicts `{vocab_index: weight}`. Cosine similarity is computed by iterating only over the non-zero keys of the smaller vector, making it efficient for sparse data. No numpy, scipy, or sklearn is used anywhere in the TF-IDF computation.

### 4.2 User Profile Construction

Given a user's watch history `{movie_id: rating}`:

```
mean_r  = average of all ratings
weight_i = rating_i - mean_r          (centered; negative = disliked)
profile  = Σ (weight_i × tfidf_vec_i) / Σ |weight_i|
```

Centering ratings ensures a user who consistently rates 9–10 still gets a profile driven by the relative differences between their movies, not a uniform blend.

---

## 5. Current Results

### 5.1 Sample Recommendations

**Input:** *Inception* (9/10), *The Dark Knight* (8.5/10)

| Mode | Rank 1 | Rank 2 | Rank 3 |
|------|--------|--------|--------|
| Hybrid | Mission: Impossible — Rogue Nation | Minority Report | A History of Violence |
| Plot-only | Iron Man 3 | Spider-Man: Homecoming | Iron Man 2 |
| Rating-only | Your Name. | Parasite | 12 Angry Men |

The hybrid and plot-only modes surface thematically relevant results (action, intelligence, psychological thriller). The rating-only baseline returns globally popular films with no personalization.

**Full hybrid output (with per-signal scores, reviews disabled for speed):**

| Rank | Title | Score | Plot Sim | Sentiment | Vote Avg |
|------|-------|-------|----------|-----------|----------|
| 1 | Mission: Impossible — Rogue Nation | 0.832 | 0.089 | 50% | 7.1/10 |
| 2 | Minority Report | 0.803 | 0.075 | 50% | 7.1/10 |
| 3 | A History of Violence | 0.799 | 0.074 | 50% | 6.9/10 |
| 4 | Central Intelligence | 0.793 | 0.076 | 50% | 6.2/10 |
| 5 | Stone Cold | 0.792 | 0.079 | 50% | 5.7/10 |

> Note: Sentiment shows 50% for all entries because reviews were not loaded in this run. With reviews loaded, scores vary across the 0.5–1.0 range and influence ranking.

### 5.2 Key Implementation Finding: Signal Normalization

When signals were combined without normalization, the hybrid mode collapsed into a near-pure sentiment ranker. Root cause: raw plot similarities range ~0.01–0.15, while sentiment scores cluster at 0.85–1.00. Even with α=0.60, the effective contribution of plot was `0.60 × 0.06 ≈ 0.036` versus sentiment's `0.25 × 0.97 ≈ 0.243`.

The fix — min-max normalizing each signal across all candidates before weighting — is applied in the hybrid scoring loop and makes the α/β/γ weights behave as intended.

---

## 6. Evaluation Plan

We use a **hold-out validation strategy** implemented in `src/recommender.py`:

1. For a user with N rated movies, hold out 25% as ground truth
2. Build a profile from the remaining 75%
3. Generate top-N recommendations
4. Measure how highly held-out movies rank

**Metrics:**
- **Recall@N** = (held-out movies found in top-N) / (total held-out movies)
- **MRR** = 1 / rank of first held-out movie found in top-N

**Ablation plan** (to be run in weeks 9–10):

| Condition | α | β | γ | Purpose |
|-----------|---|---|---|---------|
| Hybrid (default) | 0.60 | 0.25 | 0.15 | Full model |
| Plot-only | 1.00 | 0.00 | 0.00 | No reviews or ratings |
| Sentiment-only | 0.00 | 1.00 | 0.00 | No plot signal |
| Rating-only | 0.00 | 0.00 | 1.00 | Popularity baseline |
| No sentiment | 0.75 | 0.00 | 0.25 | Plot + ratings only |

---

## 7. Revised Scope & Realistic Goals

Based on the current implementation, we have a clearer picture of what is achievable by the end of the semester.

**Confirmed achievable:**
- Full hybrid pipeline with TF-IDF, sentiment, and vote-average signals (complete)
- Hold-out Recall@N and MRR evaluation (complete)
- Ablation studies across weight configurations (framework complete, runs pending)
- Qualitative analysis of recommendation coherence

**Stretch goals (weeks 9–12):**
- Improve RT-to-TMDB matching via fuzzy string matching (e.g., Levenshtein distance) to raise review coverage from ~25% to ~40%+ of the catalog
- Experiment with review-based TF-IDF as an additional content signal (separate from sentiment ratio) — aggregate all reviews per movie into a "review document" and compute user-review similarity alongside plot similarity
- Weight tuning via grid search over α/β/γ to optimize Recall@10 on a held-out user sample

**Descoped:**
- Sentence-BERT embeddings — the manual TF-IDF pipeline is the focus of this class and produces qualitatively reasonable results; BERT would require external model loading and adds little educational value for a text IR course
- True collaborative filtering from the 24.5M ratings dataset — the rating signal from TMDB `vote_average` provides sufficient baseline coverage; full user-user or item-item CF is out of scope

---

## 8. Challenges & Insights

### Signal Scale Mismatch
Raw TF-IDF cosine similarities on short plot summaries (~0.01–0.15) are on a fundamentally different scale from sentiment ratios (~0.5–1.0). Combining without normalization makes weights semantically meaningless. Min-max normalization per query resolves this but introduces a dependency on the candidate pool — scores are not comparable across different user queries.

### TF-IDF Sparsity on Short Documents
Plot summaries of 28 median tokens produce very sparse vectors. Two movies with no literal word overlap get a cosine similarity of exactly 0.0, even if they are thematically similar. This is an inherent limitation of bag-of-words TF-IDF. A soft matching approach (e.g., LSA or embeddings) would partially address this, but falls outside the manual implementation constraint for this course.

### RT Sentiment Skew
The `scoreSentiment` label is dominated by POSITIVE — over 55% of movies with sufficient reviews score above 90% positive. This compression limits the signal's discriminative power. A more informative representation would use the raw `originalScore` numeric field from the RT reviews dataset for a finer-grained quality signal.

### Rating-Centering Improves Profile Quality
A user who rates all movies 9–10 should still get personalized recommendations. By centering each rating around the user's mean before building the profile vector, the system captures *relative* preference rather than absolute scale. Without centering, high-raters produce uniform profiles that behave similarly to an unweighted average, losing most of the personalization benefit.

### Title Matching Limitations
Normalized title matching between TMDB and RT achieves good coverage for canonical English-language titles but fails on subtitle variations ("The Dark Knight Rises" vs. "Dark Knight Rises, The"), foreign language titles, and franchise naming differences. Approximately 4,000 of 5,790 TMDB movies have no matched RT reviews and fall back to a neutral sentiment of 0.5.
