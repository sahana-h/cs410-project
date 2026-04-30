from src.recommender import HybridRecommender

def main():
    print("Loading Recommender for Grid Search...")
    # Initialize without weights first to load data
    rec = HybridRecommender()
    rec.fit(load_reviews=True)

    # A mock user profile with ratings 
    test_user = {
        rec.tmdb_df.loc[rec.tmdb_df['title'] == 'Interstellar', 'tmdbId'].values[0]: 10.0,
        rec.tmdb_df.loc[rec.tmdb_df['title'] == 'Independence Day', 'tmdbId'].values[0]: 7.0,
        rec.tmdb_df.loc[rec.tmdb_df['title'] == 'Alien', 'tmdbId'].values[0]: 8.0,
        rec.tmdb_df.loc[rec.tmdb_df['title'] == 'Doom', 'tmdbId'].values[0]: 6.0,
        rec.tmdb_df.loc[rec.tmdb_df['title'] == 'Arrival', 'tmdbId'].values[0]: 4.0,
    }

    best_score = -1
    best_weights = None

    print("\nStarting Grid Search...")
    # Test different weights in increments of 0.1
    for a in range(4, 10):       # Alpha (Plot) from 0.4 to 0.9
        alpha = a / 10.0
        for b in range(0, 10 - a + 1): # Beta (Sentiment)
            beta = b / 10.0
            gamma = round(1.0 - alpha - beta, 1) # Gamma (Rating)

            if gamma < 0: continue

            # Update weights 
            rec.alpha = alpha
            rec.beta = beta
            rec.gamma = gamma

            # Run evaluation 
            recs = rec.recommend(test_user, n=10, mode='hybrid')
            
            # Count how many of the top 10 recommendations have a plot similarity > 0.05 (indicating a thematic match)
            plot_match_count = sum(1 for r in recs if r.get('plot_sim', 0) > 0.05)

            print(f"Testing a={alpha:.1f}, b={beta:.1f}, g={gamma:.1f} -> Thematic Matches in Top 10: {plot_match_count}")

            if plot_match_count > best_score:
                best_score = plot_match_count
                best_weights = (alpha, beta, gamma)

    print("\n" + "="*40)
    print(f"OPTIMAL WEIGHTS FOUND:")
    print(f"Alpha (Plot):      {best_weights[0]}")
    print(f"Beta (Sentiment):  {best_weights[1]}")
    print(f"Gamma (Rating):    {best_weights[2]}")
    print("="*40)

if __name__ == '__main__':
    main()