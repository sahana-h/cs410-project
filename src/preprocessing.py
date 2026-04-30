"""
Data loading, text cleaning, and dataset matching utilities.
"""

import re
import os
import pandas as pd
import difflib

# Hardcoded English stopwords — no external dependency needed
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
    'shall', 'can', 'it', 'its', 'this', 'that', 'these', 'those',
    'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'him', 'his',
    'she', 'her', 'they', 'them', 'their', 'what', 'which', 'who', 'whom',
    'when', 'where', 'why', 'how', 'all', 'both', 'each', 'more', 'most',
    'other', 'some', 'such', 'no', 'not', 'only', 'same', 'so', 'than',
    'too', 'very', 'just', 'as', 'if', 'then', 'out', 'there', 'also',
    'while', 'after', 'before', 'between', 'over', 'under', 'again',
    'further', 'once', 'here', 'any', 'own', 'few', 'now', 's', 't',
}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def clean_text(text):
    """
    Lowercase, remove punctuation/digits, split on whitespace,
    filter stopwords and short tokens. Returns list of tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return tokens


def normalize_title(title):
    """
    Normalize a movie title for cross-dataset matching:
    lowercase, remove punctuation, strip leading articles.
    """
    if not isinstance(title, str):
        return ''
    title = title.lower()
    title = re.sub(r"[^a-z0-9\s]", "", title)
    title = re.sub(r"^(the|a|an)\s+", "", title.strip())
    return title.strip()


def load_tmdb_movies():
    """
    Load TMDB movie dataset. Returns DataFrame with columns:
    tmdbId, title, title_normalized, overview, genres, keywords,
    vote_average, vote_count, tokens (cleaned plot tokens).
    """
    path = os.path.join(DATA_DIR, 'tmdb_6000_movie_dataset.csv')
    df = pd.read_csv(path, usecols=[
        'tmdbId', 'title', 'overview', 'genres', 'keywords',
        'vote_average', 'vote_count', 'release_date'
    ])
    df = df.dropna(subset=['title', 'overview'])
    df = df[df['overview'].str.strip() != ''].copy()
    df['tokens'] = df['overview'].apply(clean_text)
    df['title_normalized'] = df['title'].apply(normalize_title)
    df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0.0)
    df['vote_count'] = pd.to_numeric(df['vote_count'], errors='coerce').fillna(0)
    return df.reset_index(drop=True)


def load_tmdb_ratings(tmdb_ids=None):
    """
    Load TMDB user ratings from the 24M-row CSV.
    Filters to movies in tmdb_ids if provided.
    Returns DataFrame with columns: tmdbId, userId, rating.
    """
    path = os.path.join(DATA_DIR, 'tmdb_6000_movie_ratings.csv')
    print("  Loading ratings dataset (chunked)...")
    chunks = []
    for chunk in pd.read_csv(
        path,
        chunksize=500_000,
        usecols=['tmdbId', 'userId', 'rating']
    ):
        if tmdb_ids is not None:
            chunk = chunk[chunk['tmdbId'].isin(tmdb_ids)]
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    print(f"  Loaded {len(df):,} ratings for {df['tmdbId'].nunique():,} movies.")
    return df


def load_rt_data():
    """
    Load and join Rotten Tomatoes movies + reviews.
    Returns DataFrame with columns:
    id, title_normalized, reviewText, scoreSentiment, tokens.
    """
    movies_path = os.path.join(DATA_DIR, 'rotten_tomatoes_movies.csv')
    reviews_path = os.path.join(DATA_DIR, 'rotten_tomatoes_movie_reviews.csv')

    rt_movies = pd.read_csv(movies_path, usecols=['id', 'title'])
    rt_movies['title_normalized'] = rt_movies['title'].apply(normalize_title)

    print("  Loading RT reviews (chunked)...")
    chunks = []
    for chunk in pd.read_csv(
        reviews_path,
        chunksize=200_000,
        usecols=['id', 'reviewText', 'scoreSentiment'],
        low_memory=False
    ):
        chunk = chunk.dropna(subset=['reviewText'])
        chunk = chunk[chunk['reviewText'].str.strip() != '']
        chunks.append(chunk)
    rt_reviews = pd.concat(chunks, ignore_index=True)

    # Join title_normalized onto reviews
    rt_merged = rt_reviews.merge(
        rt_movies[['id', 'title_normalized']], on='id', how='left'
    )
    rt_merged = rt_merged.dropna(subset=['title_normalized'])
    rt_merged['tokens'] = rt_merged['reviewText'].apply(clean_text)
    print(f"  Loaded {len(rt_merged):,} RT reviews.")
    return rt_merged


def match_rt_to_tmdb(tmdb_df, rt_df):
    """
   Match RT reviews to TMDB movies by normalized title,
    falling back to fuzzy matching for slight spelling/punctuation variations.
    """
    print("  Matching RT reviews to TMDB (Exact + Fuzzy)...")
    title_to_id = dict(zip(tmdb_df['title_normalized'], tmdb_df['tmdbId']))
    tmdb_titles = list(title_to_id.keys())
    
    # Get unique RT titles to avoid running fuzzy match 1.4 million times
    unique_rt_titles = rt_df['title_normalized'].dropna().unique()
    total_titles = len(unique_rt_titles)

    mapping = {}
    exact_count = 0
    fuzzy_count = 0
    
    for i, rt_title in enumerate(unique_rt_titles):
        if i % 10000 == 0 or i == total_titles - 1:
            pct = (i / total_titles) * 100
            print(f"    Progress: {i:,} / {total_titles:,} titles ({pct:.1f}%)")

        # Fast path: Exact match
        if rt_title in title_to_id:
            mapping[rt_title] = title_to_id[rt_title]
            exact_count += 1
        else:
            # Slow path: Fuzzy match (cutoff=0.90 prevents wild false positives)
            matches = difflib.get_close_matches(rt_title, tmdb_titles, n=1, cutoff=0.90)
            if matches:
                mapping[rt_title] = title_to_id[matches[0]]
                fuzzy_count += 1
                
    print(f"    Exact title matches: {exact_count}")
    print(f"    Fuzzy title matches: {fuzzy_count}")
    
    rt_df = rt_df.copy()
    rt_df['tmdbId'] = rt_df['title_normalized'].map(mapping)
    matched = rt_df.dropna(subset=['tmdbId']).copy()
    matched['tmdbId'] = matched['tmdbId'].astype(int)
    
    n_movies = matched['tmdbId'].nunique()
    print(f"  Final Review Coverage: {n_movies}/{len(tmdb_df)} TMDB movies.")
    return matched
