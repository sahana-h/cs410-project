"""
Movie Recommendation System — CLI entry point.

Usage:
    python main.py                  # interactive mode (hybrid recommender)
    python main.py --mode plot_only # use plot-only baseline
    python main.py --mode rating_only
    python main.py --no-reviews     # skip loading RT reviews (faster startup)
    python main.py --evaluate       # run hold-out evaluation after recommending
    python main.py --top 20         # return 20 recommendations (default: 10)
"""

import argparse
import sys
from src.recommender import HybridRecommender
from src.user_profile import find_movie_id


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_banner():
    print("=" * 60)
    print("   Plot & Review-Based Movie Recommendation System")
    print("   CS 410 — Text Information Systems")
    print("=" * 60)
    print()


def print_recommendations(recs, mode):
    if not recs:
        print("\nNo recommendations found. Try rating more movies.")
        return
    print(f"\nTop {len(recs)} recommendations  [{mode} mode]")
    print("-" * 60)
    for rank, r in enumerate(recs, start=1):
        print(f"  {rank:>2}. {r['title']}")
        if 'plot_sim' in r:
            print(f"       Score: {r['score']:.3f}  |  "
                  f"Plot sim: {r['plot_sim']:.3f}  |  "
                  f"Sentiment: {int(r['sentiment_score'] * 100)}% pos  |  "
                  f"Vote avg: {r['norm_vote_avg'] * 10:.1f}/10")
        else:
            print(f"       Score: {r['score']:.3f}")
    print()


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def prompt_user_ratings(tmdb_df):
    """
    Interactive loop: user types movie titles and ratings.
    Returns dict {tmdbId -> rating}.
    """
    print("Enter movies you have watched and your personal rating (1–10).")
    print("Type 'done' when finished, 'list' to see what you've entered.\n")

    user_ratings = {}
    entered_titles = {}   # tmdbId -> canonical title (for display)

    while True:
        raw = input("  Movie title (or 'done'): ").strip()
        if raw.lower() == 'done':
            break
        if raw.lower() == 'list':
            if not user_ratings:
                print("    (nothing entered yet)")
            else:
                for mid, rating in user_ratings.items():
                    print(f"    {entered_titles[mid]}  →  {rating}/10")
            continue
        if not raw:
            continue

        tmdb_id, canonical = find_movie_id(tmdb_df, raw)
        if tmdb_id is None:
            print(f"    Movie not found: '{raw}'. Try a different title.\n")
            continue

        print(f"    Found: {canonical}")
        while True:
            rating_str = input("    Your rating (1–10): ").strip()
            try:
                rating = float(rating_str)
                if 1.0 <= rating <= 10.0:
                    break
                print("    Please enter a number between 1 and 10.")
            except ValueError:
                print("    Invalid input, please enter a number.")

        user_ratings[tmdb_id] = rating
        entered_titles[tmdb_id] = canonical
        print(f"    Added: {canonical} ({rating}/10)\n")

    return user_ratings, entered_titles


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Movie Recommender CLI")
    parser.add_argument('--mode', choices=['hybrid', 'plot_only', 'rating_only'],
                        default='hybrid', help="Recommendation mode")
    parser.add_argument('--no-reviews', action='store_true',
                        help="Skip loading RT reviews (faster startup)")
    parser.add_argument('--evaluate', action='store_true',
                        help="Run hold-out evaluation after recommending")
    parser.add_argument('--top', type=int, default=10,
                        help="Number of recommendations to return")
    args = parser.parse_args()

    print_banner()

    # Build the recommender
    print("Loading data and building representations...")
    recommender = HybridRecommender(alpha=0.7, beta=0.1, gamma=0.2) #tuned weights 
    recommender.fit(load_reviews=not args.no_reviews)

    # Collect user input
    user_ratings, entered_titles = prompt_user_ratings(recommender.tmdb_df)

    if not user_ratings:
        print("No movies entered. Exiting.")
        sys.exit(0)

    print(f"\nYour watch history ({len(user_ratings)} movies):")
    for mid, rating in user_ratings.items():
        print(f"  {entered_titles[mid]}  →  {rating}/10")

    # Generate recommendations
    print(f"\nGenerating {args.top} recommendations...")
    recs = recommender.recommend(user_ratings, n=args.top, mode=args.mode)
    print_recommendations(recs, args.mode)

    # Optional evaluation
    if args.evaluate:
        if len(user_ratings) < 4:
            print("Need at least 4 rated movies for hold-out evaluation.")
        else:
            print("Running hold-out evaluation...")
            results = recommender.evaluate(
                user_ratings, n=args.top, mode=args.mode
            )
            if 'error' in results:
                print(f"  {results['error']}")
            else:
                print(f"  Recall@{args.top}: {results['recall@n']:.4f}")
                print(f"  MRR:          {results['mrr']:.4f}")
                print(f"  ({results['n_found']}/{results['n_holdout']} "
                      f"held-out movies found in top {args.top})")

    # Offer ablation comparison
    if args.mode == 'hybrid' and len(user_ratings) >= 2:
        compare = input("\nShow ablation comparison (plot_only vs rating_only)? [y/N]: ").strip().lower()
        if compare == 'y':
            seen_ids = set(user_ratings.keys())
            print("\n--- Plot-only baseline ---")
            plot_recs = recommender.recommend(user_ratings, n=5, mode='plot_only')
            print_recommendations(plot_recs, 'plot_only')

            print("--- Rating-only baseline ---")
            rating_recs = recommender.recommend(user_ratings, n=5, mode='rating_only')
            print_recommendations(rating_recs, 'rating_only')


if __name__ == '__main__':
    main()
