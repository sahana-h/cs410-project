"""
User profile construction from a personal watch history.

A user profile is a rating-weighted centroid in TF-IDF plot space:

    profile = sum( w_i * v_i ) / sum( w_i )

where:
    v_i  = TF-IDF plot vector for movie i
    w_i  = normalized rating weight for movie i

We center ratings around the user's mean before weighting so that
liked movies (above-average ratings) pull the profile *toward* them
and disliked movies (below-average ratings) push *away* — capturing
taste more precisely than raw rating weighting.

If all movies are rated identically, we fall back to a plain average
(no centering effect, equal weight for all watched movies).
"""

from src.tfidf import add_vectors, scale_vector, normalize_vector


def build_user_profile(user_ratings, id_to_plot_vector):
    """
    Build a rating-weighted TF-IDF user profile vector.

    Parameters
    ----------
    user_ratings : dict  {tmdbId (int) -> rating (float)}
        The user's personal ratings, e.g. {123: 8.0, 456: 5.0, ...}
    id_to_plot_vector : dict  {tmdbId (int) -> sparse TF-IDF vec (dict)}
        Pre-computed plot TF-IDF vectors for every movie.

    Returns
    -------
    dict  — sparse TF-IDF profile vector (same format as plot vectors)
    """
    if not user_ratings:
        return {}

    ratings = list(user_ratings.values())
    mean_rating = sum(ratings) / len(ratings)

    profile = {}
    total_weight = 0.0

    for tmdb_id, rating in user_ratings.items():
        vec = id_to_plot_vector.get(int(tmdb_id))
        if not vec:
            continue

        # Center the rating so positive = liked, negative = disliked
        weight = rating - mean_rating

        if weight == 0.0:
            # Neutral: still contribute, just with a small positive weight
            weight = 0.1

        if weight > 0:
            # Liked movie: add its vector
            profile = add_vectors(profile, vec, weight_a=1.0, weight_b=weight)
        else:
            # Disliked movie: subtract its vector (push profile away)
            profile = add_vectors(profile, vec, weight_a=1.0, weight_b=weight)

        total_weight += abs(weight)

    if total_weight == 0.0 or not profile:
        return {}

    # Normalize so vector magnitude doesn't depend on number of rated movies
    profile = scale_vector(profile, 1.0 / total_weight)
    return profile


def build_id_to_vector_map(tmdb_df, plot_vectors):
    """
    Build a convenience lookup dict from tmdbId to its TF-IDF vector.

    Parameters
    ----------
    tmdb_df      : DataFrame  with tmdbId column, row-aligned with plot_vectors
    plot_vectors : list[dict] TF-IDF sparse vectors (one per row in tmdb_df)

    Returns
    -------
    dict  tmdbId (int) -> sparse vector (dict)
    """
    return {
        int(row['tmdbId']): plot_vectors[i]
        for i, row in tmdb_df.reset_index(drop=True).iterrows()
    }


def find_movie_id(tmdb_df, title_query):
    """
    Find a TMDB movie ID by partial/case-insensitive title match.
    Returns the best-matching (tmdbId, canonical_title) or (None, None).
    """
    query = title_query.lower().strip()
    # Exact match first
    exact = tmdb_df[tmdb_df['title'].str.lower() == query]
    if not exact.empty:
        row = exact.iloc[0]
        return int(row['tmdbId']), row['title']
    # Substring match
    partial = tmdb_df[tmdb_df['title'].str.lower().str.contains(query, regex=False)]
    if not partial.empty:
        row = partial.iloc[0]
        return int(row['tmdbId']), row['title']
    return None, None
