# src/load_data.py
import pandas as pd
import os

def load_movielens_data(data_path="data/ml-latest-small"):
    """
    Loads the modern MovieLens 'ml-latest-small' dataset.
    It merges movies.csv and ratings.csv into a single DataFrame.
    """
    movies_path = os.path.join(data_path, "movies.csv")
    ratings_path = os.path.join(data_path, "ratings.csv")

    # Load movies and ratings
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    # Merge them on movieId
    data = pd.merge(ratings, movies, on="movieId")

    # Rename for consistency
    data = data.rename(columns={
        "movieId": "item_id",
        "userId": "user_id"
    })

    # Convert rating to float
    data["rating"] = data["rating"].astype(float)

    return data


if __name__ == "__main__":
    df = load_movielens_data()
    print(df.head())
    print("\n✅ Total records loaded:", len(df))
    print("Unique movies:", df['title'].nunique())
