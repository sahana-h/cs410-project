"""
Baseline recommenders for ablation comparison.

Two baselines:
  1. RatingBaseline   — recommends the globally highest-rated unseen movies
                        (uses TMDB vote_average as the score signal)
  2. PlotTFIDFBaseline — recommends movies most similar to the user's
                         watched movies using plot TF-IDF cosine similarity,
                         with no review or personalized weighting
"""

from src.tfidf import cosine_similarity_bulk, add_vectors, scale_vector


# ---------------------------------------------------------------------------
# Baseline 1: Rating-only
# ---------------------------------------------------------------------------

class RatingBaseline:
    """
    Recommend movies the user has NOT seen, sorted by global vote_average.
    This is the simplest possible baseline — no personalization at all.
    """

    def __init__(self, tmdb_df):
        """
        Parameters
        ----------
        tmdb_df : DataFrame
            Output of load_tmdb_movies(): must have tmdbId, title, vote_average.
        """
        self.movies = tmdb_df.copy()

    def recommend(self, seen_ids, n=10):
        """
        Parameters
        ----------
        seen_ids : list[int]  TMDB movie IDs the user has already watched
        n        : int        number of recommendations to return

        Returns
        -------
        list of dicts: [{'tmdbId', 'title', 'score'}, ...]
        """
        unseen = self.movies[~self.movies['tmdbId'].isin(seen_ids)]
        # Require at least 20 votes to avoid obscure films dominating
        unseen = unseen[unseen['vote_count'] >= 20]
        top = unseen.nlargest(n, 'vote_average')
        return [
            {
                'tmdbId': int(row['tmdbId']),
                'title': row['title'],
                'score': round(float(row['vote_average']), 3),
            }
            for _, row in top.iterrows()
        ]


# ---------------------------------------------------------------------------
# Baseline 2: Plot TF-IDF only (no personalization, no reviews)
# ---------------------------------------------------------------------------

class PlotTFIDFBaseline:
    """
    Build a simple query vector by averaging the TF-IDF vectors of the
    user's watched movies (unweighted), then rank all unseen movies by
    cosine similarity to that centroid.
    """

    def __init__(self, tmdb_df, plot_vectors):
        """
        Parameters
        ----------
        tmdb_df      : DataFrame  with tmdbId and title columns
        plot_vectors : list[dict] TF-IDF sparse vectors, aligned with tmdb_df rows
        """
        self.movies = tmdb_df.copy().reset_index(drop=True)
        self.plot_vectors = plot_vectors
        # Build a lookup: tmdbId -> (row_index, sparse_vector)
        self._id_to_idx = {
            int(row['tmdbId']): i
            for i, row in self.movies.iterrows()
        }

    def recommend(self, seen_ids, n=10):
        """
        Parameters
        ----------
        seen_ids : list[int]  TMDB IDs the user has watched
        n        : int        number of recommendations

        Returns
        -------
        list of dicts: [{'tmdbId', 'title', 'score'}, ...]
        """
        # Build unweighted centroid of watched-movie vectors
        query_vec = {}
        count = 0
        for mid in seen_ids:
            idx = self._id_to_idx.get(int(mid))
            if idx is not None and self.plot_vectors[idx]:
                query_vec = add_vectors(query_vec, self.plot_vectors[idx])
                count += 1

        if count == 0 or not query_vec:
            return []

        # Scale by 1/count to get the true average (not strictly necessary
        # for ranking by cosine similarity, but keeps magnitudes sensible)
        query_vec = scale_vector(query_vec, 1.0 / count)

        # Score all movies
        all_scores = cosine_similarity_bulk(query_vec, self.plot_vectors)

        # Collect results, excluding already-seen movies
        seen_set = {int(mid) for mid in seen_ids}
        results = []
        for i, score in enumerate(all_scores):
            mid = int(self.movies.at[i, 'tmdbId'])
            if mid not in seen_set:
                results.append({
                    'tmdbId': mid,
                    'title': self.movies.at[i, 'title'],
                    'score': round(score, 4),
                })

        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:n]
