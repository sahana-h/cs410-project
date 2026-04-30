import pandas as pd
from src.recommender import HybridRecommender
from src.preprocessing import load_tmdb_ratings

def main():
    print("Loading Hybrid Recommender with Optimal Weights...")
    # Using tuned weights
    rec = HybridRecommender(alpha=0.7, beta=0.1, gamma=0.2)
    rec.fit(load_reviews=True)

    print("\nLoading real user ratings...")
    # Load ratings, filtering to only movies in TMDB subset
    valid_tmdb_ids = set(rec.tmdb_df['tmdbId'].unique())
    ratings_df = load_tmdb_ratings(tmdb_ids=valid_tmdb_ids)

    # Find a user who has rated a decent amount of movies (30 to 50)
    user_counts = ratings_df['userId'].value_counts()
    valid_users = user_counts[(user_counts >= 30) & (user_counts <= 50)].index
    
    if len(valid_users) == 0:
        print("No users found in that range. Try a different range.")
        return

    # Pick the first valid user
    target_user_id = valid_users[0]
    user_data = ratings_df[ratings_df['userId'] == target_user_id]
    
    # Convert their data into the dictionary format the recommender expects
    test_user_profile = dict(zip(user_data['tmdbId'], user_data['rating']))

    print(f"\nEvaluating on Real User {target_user_id} (Rated {len(test_user_profile)} movies)...")
    
    # Evaluate at top 50
    results = rec.evaluate(test_user_profile, n=50, mode='hybrid')

    print("\n" + "="*40)
    print("REAL USER EVALUATION RESULTS (Top 50)")
    print("="*40)
    print(f"Recall@50: {results['recall@n']:.4f}")
    print(f"MRR:       {results['mrr']:.4f}")
    print(f"Hits:      {results['n_found']} out of {results['n_holdout']} held-out movies found")
    print("="*40)

if __name__ == '__main__':
    main()