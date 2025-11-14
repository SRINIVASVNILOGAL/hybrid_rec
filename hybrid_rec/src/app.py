# src/app_streamlit.py

import os
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sentence_transformers import SentenceTransformer, util
import requests
from openai import OpenAI
from load_data import load_movielens_data

# -------------------------------
# Initialize OpenRouter client
# -------------------------------
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# -------------------------------
# Load dataset
# -------------------------------
@st.cache_data
def load_data():
    df = load_movielens_data()
    return df

df = load_data()
st.title("🎬 Hybrid Movie Recommender (ML + GenAI)")
st.write("Type a movie you liked — get smart recommendations blending ML + OpenRouter AI")

# -------------------------------
# Prepare models
# -------------------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['title'])

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df['title'].tolist(), convert_to_tensor=True)

# -------------------------------
# Helper: Hybrid recommendation
# -------------------------------
def hybrid_recommend(movie_title, top_n=5):
    matches = df[df['title'].str.contains(movie_title, case=False, na=False)]
    if matches.empty:
        return openrouter_fallback(movie_title)

    idx = matches.index[0]
    tfidf_scores = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    semantic_scores = util.cos_sim(embeddings[idx], embeddings).cpu().numpy().flatten()

    final_scores = 0.5 * tfidf_scores + 0.5 * semantic_scores
    top_indices = final_scores.argsort()[-top_n:][::-1]
    return df.iloc[top_indices]['title'].tolist()

# -------------------------------
# Helper: OpenRouter fallback (LLM)
# -------------------------------
def openrouter_fallback(movie_title):
    st.info(f"🤖 Using OpenRouter to find similar movies to '{movie_title}' ...")

    prompt = f"""
    The user liked the movie "{movie_title}".
    Suggest 5 similar movies with a one-line reason for each.
    Reply in bullet points only.
    """

    try:
        response = client.chat.completions.create(
            model="deepseek/deepseek-chat-v3-0324",
            messages=[{"role": "user", "content": prompt}]
        )
        result = response.choices[0].message.content
        return result.split("\n")
    except Exception as e:
        return [f"⚠️ OpenRouter error: {e}"]

# -------------------------------
# Streamlit UI
# -------------------------------
movie_input = st.text_input("🎥 Enter a movie you liked:")

if st.button("Get Recommendations"):
    if not movie_input.strip():
        st.warning("Please enter a movie name.")
    else:
        with st.spinner("Finding your recommendations..."):
            recs = hybrid_recommend(movie_input)
            st.subheader("⭐ Recommendations:")
            for r in recs:
                st.write("•", r)
