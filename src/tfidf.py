"""
Manual TF-IDF implementation from scratch.

No sklearn or any vectorizer library — all math is done explicitly:
  TF(t, d)  = count(t in d) / len(d)
  IDF(t)    = log(N / df(t))   [natural log, with +1 smoothing on df]
  TF-IDF    = TF * IDF

Vectors are stored as sparse dicts {vocab_index: weight} to handle
a large vocabulary efficiently. Cosine similarity is computed manually.
"""

import math
from collections import Counter


class TFIDFVectorizer:
    def __init__(self, min_df=2, max_df_ratio=0.95):
        """
        min_df       : minimum number of documents a term must appear in
        max_df_ratio : ignore terms appearing in more than this fraction of docs
        """
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.vocabulary = {}     # term -> index
        self.idf_scores = {}     # term -> IDF value
        self.n_docs = 0

    def fit(self, tokenized_docs):
        """
        Build vocabulary and compute IDF from a list of token lists.
        """
        self.n_docs = len(tokenized_docs)
        max_df = int(self.max_df_ratio * self.n_docs)

        # Count how many documents each term appears in (document frequency)
        doc_freq = Counter()
        for doc in tokenized_docs:
            for term in set(doc):       # set() so each doc counts once per term
                doc_freq[term] += 1

        # Filter vocabulary by min_df and max_df
        valid_terms = [
            term for term, df in doc_freq.items()
            if self.min_df <= df <= max_df
        ]
        # Assign a stable integer index to each term (sorted for reproducibility)
        self.vocabulary = {term: idx for idx, term in enumerate(sorted(valid_terms))}

        # Compute IDF for every vocabulary term
        # IDF(t) = log(N / (df(t) + 1))  — +1 smoothing avoids division by zero
        # We add 1 to the final value so no term ever gets weight 0
        for term in self.vocabulary:
            df = doc_freq[term]
            self.idf_scores[term] = math.log(self.n_docs / (df + 1)) + 1.0

        return self

    def transform(self, tokenized_docs):
        """
        Convert token lists to TF-IDF sparse vectors (list of dicts).
        Each dict maps vocabulary index -> TF-IDF weight.
        """
        vectors = []
        for doc in tokenized_docs:
            vec = self._vectorize(doc)
            vectors.append(vec)
        return vectors

    def fit_transform(self, tokenized_docs):
        self.fit(tokenized_docs)
        return self.transform(tokenized_docs)

    def _vectorize(self, tokens):
        """Compute TF-IDF sparse vector for a single token list."""
        if not tokens:
            return {}
        doc_len = len(tokens)
        term_counts = Counter(tokens)
        vec = {}
        for term, count in term_counts.items():
            if term in self.vocabulary:
                tf = count / doc_len
                idf = self.idf_scores[term]
                idx = self.vocabulary[term]
                vec[idx] = tf * idf
        return vec

    def vectorize_query(self, tokens):
        """
        Vectorize a single query (e.g. a user-provided movie title / description).
        Same as _vectorize but public-facing.
        """
        return self._vectorize(tokens)

    @property
    def vocab_size(self):
        return len(self.vocabulary)


# ---------------------------------------------------------------------------
# Similarity functions — all manual math, no library calls
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a, vec_b):
    """
    Cosine similarity between two sparse TF-IDF vectors (dicts).
    Returns a float in [0, 1].
    """
    if not vec_a or not vec_b:
        return 0.0

    # Dot product: only iterate over the smaller set of keys
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(vec_a[k] * vec_b[k] for k in vec_a if k in vec_b)

    # L2 norms
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_similarity_bulk(query_vec, doc_vecs):
    """
    Compute cosine similarity between one query vector and a list of
    document vectors. Returns a list of floats (one per document).

    Precomputes doc norms once for efficiency.
    """
    # Precompute norms for all docs
    doc_norms = [
        math.sqrt(sum(v * v for v in dv.values())) if dv else 0.0
        for dv in doc_vecs
    ]
    query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
    if query_norm == 0.0:
        return [0.0] * len(doc_vecs)

    scores = []
    for dv, dnorm in zip(doc_vecs, doc_norms):
        if dnorm == 0.0:
            scores.append(0.0)
            continue
        dot = sum(query_vec[k] * dv[k] for k in query_vec if k in dv)
        scores.append(dot / (query_norm * dnorm))
    return scores


def add_vectors(vec_a, vec_b, weight_a=1.0, weight_b=1.0):
    """
    Weighted addition of two sparse vectors. Returns a new dict.
    Used for building user profiles by summing weighted movie vectors.
    """
    result = {}
    for k, v in vec_a.items():
        result[k] = result.get(k, 0.0) + weight_a * v
    for k, v in vec_b.items():
        result[k] = result.get(k, 0.0) + weight_b * v
    return result


def scale_vector(vec, scalar):
    """Multiply every weight in a sparse vector by scalar."""
    return {k: v * scalar for k, v in vec.items()}


def normalize_vector(vec):
    """L2-normalize a sparse vector in place, returning a new dict."""
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return dict(vec)
    return {k: v / norm for k, v in vec.items()}
