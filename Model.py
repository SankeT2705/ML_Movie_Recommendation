# Step 1: MovieLens 100k EDA
# Save this as a notebook cell or eda_ml100k.py and run.
# Requirements: pandas, matplotlib
# pip install pandas matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

DATA_DIR = "ml-100k"   # adjust if your dataset folder is different

# -------------------------
# 1) load ratings and movies
# -------------------------
ratings_path = os.path.join(DATA_DIR, "u.data")
movies_path  = os.path.join(DATA_DIR, "u.item")

# use memory-friendly dtypes
ratings = pd.read_csv(ratings_path, sep="\t", names=["userId","movieId","rating","timestamp"],
                      dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32, "timestamp": np.int64})

# u.item uses '|' separator and latin-1 encoding
movie_cols = ["movieId","title","release_date","video_release_date","IMDb_URL",
              "unknown","Action","Adventure","Animation","Children","Comedy","Crime",
              "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
              "Romance","Sci-Fi","Thriller","War","Western"]
movies = pd.read_csv(movies_path, sep="|", names=movie_cols, encoding="latin-1", dtype={"movieId": np.int32})

print("Loaded ratings:", ratings.shape)
print("Loaded movies: ", movies.shape)

# -------------------------
# 2) basic counts & sparsity
# -------------------------
n_users = ratings.userId.nunique()
n_movies = ratings.movieId.nunique()
n_ratings = len(ratings)
sparsity = 1 - (n_ratings / (n_users * n_movies))

print(f"\nUsers: {n_users}, Movies: {n_movies}, Ratings: {n_ratings}")
print(f"Sparsity: {sparsity:.6f}  (fraction of missing user-movie pairs)")

# -------------------------
# 3) rating distribution & stats
# -------------------------
rating_stats = ratings.rating.describe()
print("\nRating stats:\n", rating_stats)
print("Rating value counts:\n", ratings.rating.value_counts().sort_index())

# convert timestamp to datetime for time-based checks
ratings['datetime'] = pd.to_datetime(ratings.timestamp, unit='s')

# -------------------------
# 4) popularity & average rating per movie
# -------------------------
movie_counts = ratings.groupby('movieId').size().rename('count').reset_index()
movie_mean = ratings.groupby('movieId').rating.mean().rename('mean_rating').reset_index()
movie_summary = movie_counts.merge(movie_mean, on='movieId').merge(movies[['movieId','title']], on='movieId')

top_by_count = movie_summary.sort_values('count', ascending=False).head(20)
top_by_mean = movie_summary[movie_summary['count'] >= 10].sort_values('mean_rating', ascending=False).head(20)

print("\nTop 10 movies by number of ratings:")
print(top_by_count[['movieId','title','count']].head(10).to_string(index=False))

print("\nTop 10 movies by mean rating (min 10 ratings):")
print(top_by_mean[['movieId','title','mean_rating','count']].head(10).to_string(index=False))

# -------------------------
# 5) user activity distribution (ratings per user)
# -------------------------
user_counts = ratings.groupby('userId').size().rename('count').reset_index()
print("\nUsers with few ratings (<=5):", (user_counts['count'] <= 5).sum(),
      " / ", len(user_counts))

# -------------------------
# 6) cold-start counts (movies with few ratings)
# -------------------------
print("Movies with <=5 ratings:", (movie_counts['count'] <= 5).sum(), "/", len(movie_counts))

# -------------------------
# 7) genre distribution
# -------------------------
genre_cols = ["unknown","Action","Adventure","Animation","Children","Comedy","Crime",
              "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
              "Romance","Sci-Fi","Thriller","War","Western"]

# sum genres
genre_counts = movies[genre_cols].sum().sort_values(ascending=False)
print("\nTop genres by count (number of movies tagged):")
print(genre_counts.head(10))

# -------------------------
# 8) plots (saved to disk)
# -------------------------
os.makedirs("eda_outputs", exist_ok=True)

# ratings histogram
plt.figure(figsize=(6,4))
ratings.rating.hist(bins=np.arange(0.5,5.5,0.5))
plt.title("Ratings distribution")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_outputs/ratings_hist.png")
plt.close()

# ratings per user distribution (hist)
plt.figure(figsize=(6,4))
user_counts['count'].hist(bins=30)
plt.title("Ratings per user")
plt.xlabel("Number of ratings")
plt.ylabel("Count users")
plt.tight_layout()
plt.savefig("eda_outputs/ratings_per_user.png")
plt.close()

# ratings per movie distribution (log scale)
plt.figure(figsize=(6,4))
movie_summary['count'].hist(bins=50)
plt.title("Ratings per movie")
plt.xlabel("Number of ratings")
plt.ylabel("Count movies")
plt.tight_layout()
plt.savefig("eda_outputs/ratings_per_movie.png")
plt.close()

# genre bar chart
plt.figure(figsize=(8,4))
genre_counts.plot(kind='bar')
plt.title("Genre counts (number of movies per genre)")
plt.tight_layout()
plt.savefig("eda_outputs/genre_counts.png")
plt.close()

print("\nPlots saved to eda_outputs/*.png")

# -------------------------
# 9) save summary CSVs
# -------------------------
movie_summary.to_csv("eda_outputs/movie_summary.csv", index=False)
user_counts.to_csv("eda_outputs/user_counts.csv", index=False)
genre_counts.to_csv("eda_outputs/genre_counts.csv")

print("\nSaved CSV summaries to eda_outputs/")

# -------------------------
# 10) brief JSON-like print summary (copy/paste this back to me)
# -------------------------
summary = {
    "n_users": int(n_users),
    "n_movies": int(n_movies),
    "n_ratings": int(n_ratings),
    "sparsity": float(sparsity),
    "rating_mean": float(ratings.rating.mean()),
    "rating_median": float(ratings.rating.median()),
    "movies_with_<=5_ratings": int((movie_counts['count'] <= 5).sum()),
    "users_with_<=5_ratings": int((user_counts['count'] <= 5).sum())
}

import json
print("\n---- COPY THIS SUMMARY ----")
print(json.dumps(summary, indent=2))
