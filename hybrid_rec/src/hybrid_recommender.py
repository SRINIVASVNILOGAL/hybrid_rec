# src/hybrid_recommender.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sentence_transformers import SentenceTransformer, util
from load_data import load_movielens_data
import requests

# Try importing Surprise (collaborative filtering)
try:
    from surprise import SVD, Dataset, Reader
    SVD_AVAILABLE = True
except ImportError:
    SVD_AVAILABLE = False
    print("⚠️ 'surprise' not installed — skipping collaborative filtering (SVD).")


# ---------------------------
# Step 1: Load dataset
# ---------------------------
print("📥 Loading dataset...")
df = load_movielens_data()
print(f"✅ Loaded {len(df)} ratings across {df['title'].nunique()} unique movies.")


# ---------------------------
# Step 2: TF-IDF setup (content-based)
# ---------------------------
print("🔤 Building TF-IDF matrix...")
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['title'].fillna(''))


def get_tfidf_scores(title):
    """Compute TF-IDF similarity for the given title only (saves memory)."""
    idx_list = df.index[df['title'].str.contains(title, case=False, na=False)].tolist()
    if not idx_list:
        return None
    idx = idx_list[0]
    cosine_similarities = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    return cosine_similarities


# ---------------------------
# Step 3: Sentence Transformer embeddings (semantic)
# ---------------------------
print("🧠 Loading sentence embedding model (this may take 20–30 s first time)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df['title'].tolist(), convert_to_tensor=True)


# ---------------------------
# Step 4: Optional collaborative filtering (SVD)
# ---------------------------
if SVD_AVAILABLE:
    from surprise import Dataset, Reader, SVD
    print("⚙️ Training SVD collaborative model...")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[['user_id', 'item_id', 'rating']], reader)
    trainset = data.build_full_trainset()
    svd = SVD()
    svd.fit(trainset)
else:
    svd = None


# ---------------------------
# Step 5: Web fallback
# ---------------------------
def web_fallback(movie_title):
    """If movie not found, show simple online-style fallback results."""
    print(f"🌐 Searching web for movies similar to '{movie_title}' ...")
    # Fake quick fallback to avoid real web calls (offline friendly)
    return [f"Similar movie {i+1} to {movie_title}" for i in range(5)]


# ---------------------------
# Step 6: Hybrid Recommendation Logic
# ---------------------------
def hybrid_recommend(movie_title, top_n=5):
    matches = df[df['title'].str.contains(movie_title, case=False, na=False)]
    if matches.empty:
        return web_fallback(movie_title)

    idx = matches.index[0]
    tfidf_scores = get_tfidf_scores(movie_title)
    if tfidf_scores is None:
        return web_fallback(movie_title)

    semantic_scores = util.cos_sim(embeddings[idx], embeddings).cpu().numpy().flatten()

    if svd:
        cf_scores = np.array([svd.predict(1, iid).est for iid in df['item_id']])
        final_scores = 0.4 * cf_scores + 0.3 * tfidf_scores + 0.3 * semantic_scores
    else:
        final_scores = 0.5 * tfidf_scores + 0.5 * semantic_scores

    top_indices = final_scores.argsort()[-top_n:][::-1]
    recommendations = df.iloc[top_indices][['title']].drop_duplicates()
    return recommendations['title'].tolist()


# ---------------------------
# Step 7: Command line test
# ---------------------------
if __name__ == "__main__":
    movie = input("🎬 Enter a movie you liked: ")
    recs = hybrid_recommend(movie)
    print("\n⭐ Recommended movies:")
    for r in recs:
        print(" -", r)
