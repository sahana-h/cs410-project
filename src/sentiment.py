"""
Review-based analysis module.

For each TMDB movie that has matched RT reviews we compute:
  1. sentiment_score  — fraction of reviews labeled POSITIVE
  2. review_tokens    — aggregated cleaned tokens from all reviews
                        (used to build a review TF-IDF vector in the hybrid model)
  3. top_terms        — most frequent non-stopword terms in reviews
                        (lightweight "topic" signal)

This module uses NLTK's VADER SentimentIntensityAnalyzer to extract continuous 
polarity scores directly from the text, bypassing binary POSITIVE/NEGATIVE labels.
"""

from collections import Counter
from src.preprocessing import clean_text
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer


#download and initialize the analyzer 
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("  Downloading NLTK VADER lexicon...")
    nltk.download('vader_lexicon', quiet=True)

sia = SentimentIntensityAnalyzer()



def build_review_profiles(matched_rt_df):
    """
    Aggregate RT reviews per TMDB movie.

    Parameters
    ----------
    matched_rt_df : DataFrame
        Output of match_rt_to_tmdb(): columns include
        tmdbId, reviewText, scoreSentiment, tokens.

    Returns
    -------
    dict  tmdbId -> {
        'sentiment_score': float,   # 0.0–1.0  (fraction positive)
        'n_reviews'      : int,
        'review_tokens'  : list[str],  # all tokens concatenated
        'top_terms'      : list[str],  # 20 most frequent terms
    }
    """
    profiles = {}

    for tmdb_id, group in matched_rt_df.groupby('tmdbId'):
        sentiment_sum = 0.0
        valid_reviews = 0
        
        # Calculate continuous sentiment from the actual review text
        for text in group['reviewText'].dropna():
            text_str = str(text).strip()
            if text_str:
                # VADER compound score ranges from -1.0 to 1.0
                compound_score = sia.polarity_scores(text_str)['compound']
                # Map the [-1.0, 1.0] range to [0.0, 1.0] to fit the hybrid scale
                normalized_score = (compound_score + 1.0) / 2.0
                sentiment_sum += normalized_score
                valid_reviews += 1

        sentiment_score = (sentiment_sum / valid_reviews) if valid_reviews > 0 else 0.5

        # Flatten all token lists into one list for this movie
        all_tokens = []
        for token_list in group['tokens']:
            if isinstance(token_list, list):
                all_tokens.extend(token_list)

        # Top 20 most frequent terms (crude topic signal)
        freq = Counter(all_tokens)
        top_terms = [term for term, _ in freq.most_common(20)]

        profiles[int(tmdb_id)] = {
            'sentiment_score': round(float(sentiment_score), 4),
            'n_reviews': int(len(group)),
            'review_tokens': all_tokens,
            'top_terms': top_terms,
        }

    return profiles


def get_sentiment_score(review_profiles, tmdb_id, default=0.5):
    """
    Return the sentiment score for a movie, or `default` if no reviews exist.
    """
    profile = review_profiles.get(int(tmdb_id))
    if profile is None:
        return default
    return profile['sentiment_score']


def get_review_tokens(review_profiles, tmdb_id):
    """
    Return the aggregated review tokens for a movie (empty list if none).
    """
    profile = review_profiles.get(int(tmdb_id))
    if profile is None:
        return []
    return profile['review_tokens']


def build_review_tfidf_vectors(review_profiles, vectorizer):
    """
    Given a fitted TFIDFVectorizer (trained on plot text or reviews),
    convert each movie's aggregated review tokens into a TF-IDF vector.

    Returns dict  tmdbId -> sparse TF-IDF vector (dict)
    """
    review_vecs = {}
    for tmdb_id, profile in review_profiles.items():
        tokens = profile['review_tokens']
        if tokens:
            review_vecs[tmdb_id] = vectorizer.vectorize_query(tokens)
        else:
            review_vecs[tmdb_id] = {}
    return review_vecs


def summarize_review_profile(review_profiles, tmdb_id):
    """
    Return a human-readable summary string for a movie's review profile.
    Used by the CLI to annotate recommendations.
    """
    profile = review_profiles.get(int(tmdb_id))
    if profile is None:
        return "No reviews available."
    pct = int(profile['sentiment_score'] * 100)
    n = profile['n_reviews']
    terms = ', '.join(profile['top_terms'][:5]) if profile['top_terms'] else 'n/a'
    return f"{pct}% positive across {n} reviews | themes: {terms}"
