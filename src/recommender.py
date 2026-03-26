"""
Hybrid recommendation engine.

Final score for each candidate movie:

    score = alpha * plot_sim
          + beta  * sentiment_score
          + gamma * norm_vote_avg

where:
    plot_sim        = cosine similarity between user profile and movie plot vector
    sentiment_score = fraction of positive reviews for the movie (0–1)
    norm_vote_avg   = TMDB vote_average normalised to [0, 1]

Default weights: alpha=0.6, beta=0.25, gamma=0.15
These can be tuned for ablation studies.
"""

from src.tfidf import (
    TFIDFVectorizer,
    cosine_similarity_bulk,
)
from src.preprocessing import (
    load_tmdb_movies,
    load_rt_data,
    match_rt_to_tmdb,
)
from src.sentiment import build_review_profiles, get_sentiment_score
from src.user_profile import build_user_profile, build_id_to_vector_map
from src.baseline import RatingBaseline, PlotTFIDFBaseline


class HybridRecommender:
    """
    End-to-end movie recommender that:
      1. Loads and preprocesses TMDB + RT data
      2. Builds manual TF-IDF plot representations
      3. Builds per-movie review sentiment profiles
      4. At query time, constructs a rating-weighted user profile
         and scores all unseen movies with a weighted hybrid formula
    """

    def __init__(self, alpha=0.6, beta=0.25, gamma=0.15):
        """
        alpha  : weight for plot TF-IDF similarity  (personalization signal)
        beta   : weight for review sentiment score  (audience reception)
        gamma  : weight for normalized vote average (global popularity)
        """
        assert abs(alpha + beta + gamma - 1.0) < 1e-6, \
            "Weights must sum to 1.0"
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.tmdb_df = None
        self.plot_vectors = None       # list[dict], aligned with tmdb_df rows
        self.id_to_vec = None          # tmdbId -> plot vector
        self.review_profiles = None    # tmdbId -> sentiment profile
        self.vectorizer = None
        self._max_vote_avg = 10.0      # TMDB vote scale cap

        # Baselines (built during fit)
        self.rating_baseline = None
        self.plot_baseline = None

    # ------------------------------------------------------------------
    # Data loading & fitting
    # ------------------------------------------------------------------

    def fit(self, load_reviews=True):
        """
        Load all data and build internal representations.

        Parameters
        ----------
        load_reviews : bool
            If False, skip loading RT reviews (faster, but sentiment
            signal will fall back to the neutral default of 0.5).
        """
        print("[1/4] Loading TMDB movies...")
        self.tmdb_df = load_tmdb_movies()
        print(f"      {len(self.tmdb_df)} movies loaded.")

        print("[2/4] Building plot TF-IDF vectors...")
        self.vectorizer = TFIDFVectorizer(min_df=2, max_df_ratio=0.95)
        self.plot_vectors = self.vectorizer.fit_transform(
            self.tmdb_df['tokens'].tolist()
        )
        self.id_to_vec = build_id_to_vector_map(self.tmdb_df, self.plot_vectors)
        print(f"      Vocabulary size: {self.vectorizer.vocab_size:,} terms.")

        if load_reviews:
            print("[3/4] Loading & matching RT reviews...")
            rt_df = load_rt_data()
            matched_rt = match_rt_to_tmdb(self.tmdb_df, rt_df)
            self.review_profiles = build_review_profiles(matched_rt)
            n_covered = len(self.review_profiles)
            print(f"      Review profiles built for {n_covered} movies.")
        else:
            print("[3/4] Skipping reviews (load_reviews=False).")
            self.review_profiles = {}

        print("[4/4] Initialising baselines...")
        self.rating_baseline = RatingBaseline(self.tmdb_df)
        self.plot_baseline = PlotTFIDFBaseline(self.tmdb_df, self.plot_vectors)
        print("      Done. Recommender is ready.\n")
        return self

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------

    def recommend(self, user_ratings, n=10, mode='hybrid'):
        """
        Generate movie recommendations for a user.

        Parameters
        ----------
        user_ratings : dict  {tmdbId (int) -> rating (float)}
        n            : int   number of recommendations to return
        mode         : str   'hybrid' | 'plot_only' | 'rating_only'

        Returns
        -------
        list of dicts sorted by descending score:
        [
          {
            'tmdbId'         : int,
            'title'          : str,
            'score'          : float,
            'plot_sim'       : float,
            'sentiment_score': float,
            'norm_vote_avg'  : float,
            'review_summary' : str,
          },
          ...
        ]
        """
        if not user_ratings:
            return []

        seen_ids = set(int(mid) for mid in user_ratings.keys())

        if mode == 'rating_only':
            return self.rating_baseline.recommend(seen_ids, n=n)

        if mode == 'plot_only':
            return self.plot_baseline.recommend(seen_ids, n=n)

        # --- Hybrid mode ---
        # Build personalised user profile vector
        user_vec = build_user_profile(user_ratings, self.id_to_vec)
        if not user_vec:
            # Fallback: no matching vectors found, use rating baseline
            return self.rating_baseline.recommend(seen_ids, n=n)

        # Cosine similarity against all movie plot vectors
        plot_sims = cosine_similarity_bulk(user_vec, self.plot_vectors)

        # Normalise vote_average to [0, 1]
        max_vote = self.tmdb_df['vote_average'].max()
        if max_vote == 0:
            max_vote = self._max_vote_avg

        # Collect raw signals for every eligible candidate first,
        # so we can min-max normalise plot_sim before combining.
        # Without this, plot_sim (range ~0.0–0.15) is dwarfed by
        # sentiment (range ~0.5–1.0) and the hybrid degenerates into
        # a pure sentiment/rating ranker.
        candidates = []
        for i, plot_sim in enumerate(plot_sims):
            row = self.tmdb_df.iloc[i]
            mid = int(row['tmdbId'])
            if mid in seen_ids:
                continue
            if row['vote_count'] < 10:
                continue
            sent = get_sentiment_score(self.review_profiles, mid, default=0.5)
            norm_vote = float(row['vote_average']) / max_vote
            candidates.append({
                'tmdbId'         : mid,
                'title'          : row['title'],
                'plot_sim'       : plot_sim,
                'sentiment_score': sent,
                'norm_vote_avg'  : norm_vote,
            })

        if not candidates:
            return []

        # Min-max normalise plot_sim across all candidates so it lives in
        # [0, 1] on the same scale as sentiment_score and norm_vote_avg.
        min_ps = min(c['plot_sim'] for c in candidates)
        max_ps = max(c['plot_sim'] for c in candidates)
        ps_range = max_ps - min_ps if max_ps > min_ps else 1.0

        results = []
        for c in candidates:
            norm_plot = (c['plot_sim'] - min_ps) / ps_range
            score = (
                self.alpha * norm_plot
                + self.beta  * c['sentiment_score']
                + self.gamma * c['norm_vote_avg']
            )
            results.append({
                'tmdbId'         : c['tmdbId'],
                'title'          : c['title'],
                'score'          : round(score, 4),
                'plot_sim'       : round(c['plot_sim'], 4),
                'sentiment_score': round(c['sentiment_score'], 4),
                'norm_vote_avg'  : round(c['norm_vote_avg'], 4),
            })

        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:n]

    # ------------------------------------------------------------------
    # Evaluation: hold-out recall / MRR
    # ------------------------------------------------------------------

    def evaluate(self, user_ratings, n=10, holdout_frac=0.25, mode='hybrid'):
        """
        Hold-out evaluation on a single user's rating history.

        Splits user_ratings into a train set (used to build profile)
        and a held-out set (ground truth). Measures how well the
        system ranks held-out movies in the recommendation list.

        Returns dict with keys: recall@n, mrr, n_holdout, n_found
        """
        import random
        all_ids = list(user_ratings.keys())
        if len(all_ids) < 4:
            return {'error': 'Need at least 4 rated movies for evaluation.'}

        n_holdout = max(1, int(len(all_ids) * holdout_frac))
        random.shuffle(all_ids)
        holdout_ids = set(all_ids[:n_holdout])
        train_ratings = {mid: user_ratings[mid] for mid in all_ids[n_holdout:]}

        recs = self.recommend(train_ratings, n=n, mode=mode)
        rec_ids = [r['tmdbId'] for r in recs]

        hits = holdout_ids & set(rec_ids)
        recall = len(hits) / len(holdout_ids)

        # Mean Reciprocal Rank
        rr = 0.0
        for rank, mid in enumerate(rec_ids, start=1):
            if mid in holdout_ids:
                rr = 1.0 / rank
                break  # MRR uses first hit only

        return {
            'recall@n' : round(recall, 4),
            'mrr'      : round(rr, 4),
            'n_holdout': n_holdout,
            'n_found'  : len(hits),
        }
