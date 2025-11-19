import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Use Streamlit's built-in charting to avoid matplotlib backend warnings

# -------------------------------
# Helper: robust dataset loader
# -------------------------------
@st.cache_data
def load_data_from_dir(directory: str):
    # directory can be either the app folder or a path passed by user
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    files = sorted(os.listdir(directory))
    csvs = [f for f in files if f.lower().endswith('.csv')]
    dats = [f for f in files if f.lower().endswith('.dat')]

    # Prefer CSVs, otherwise use DAT with common MovieLens separators
    if len(csvs) >= 2:
        movies_path = os.path.join(directory, csvs[0])
        ratings_path = os.path.join(directory, csvs[1])
        movies = pd.read_csv(movies_path)
        ratings = pd.read_csv(ratings_path)
    elif len(dats) >= 2:
        movies_path = os.path.join(directory, dats[0])
        ratings_path = os.path.join(directory, dats[1])
        # Use latin-1 for safety and try '::' separator (MovieLens classic)
        try:
            movies = pd.read_csv(movies_path, sep='::', engine='python', names=['movieId', 'title', 'genres'], encoding='latin-1')
        except Exception:
            movies = pd.read_csv(movies_path, sep='|', engine='python', names=['movieId', 'title', 'genres'], encoding='latin-1')
        try:
            ratings = pd.read_csv(ratings_path, sep='::', engine='python', names=['userId', 'movieId', 'rating', 'timestamp'], encoding='latin-1')
        except Exception:
            ratings = pd.read_csv(ratings_path, sep=r'\t|\s+', engine='python', names=['userId', 'movieId', 'rating', 'timestamp'], encoding='latin-1')
    else:
        raise FileNotFoundError(f"No suitable CSV or DAT files found in {directory}. Found: {files}")

    return movies, ratings


# Locate dataset directory relative to this file
APP_DIR = os.path.dirname(__file__)
DATA_DIR = APP_DIR  # this script lives inside the dataset folder

try:
    movies, ratings = load_data_from_dir(DATA_DIR)
except Exception as e:
    st.error(f"Failed to load dataset: {e}")
    st.stop()


# -------------------------------
# Cached computation: TF-IDF & item similarity
# -------------------------------
@st.cache_data
def compute_content_similarity(genres_series: pd.Series):
    tfidf = TfidfVectorizer(stop_words='english')
    matrix = tfidf.fit_transform(genres_series.fillna(''))
    sim = cosine_similarity(matrix, matrix)
    return sim

@st.cache_data
def build_user_item_matrix(ratings_df: pd.DataFrame):
    if not {'userId', 'movieId', 'rating'}.issubset(ratings_df.columns):
        raise ValueError('ratings file must contain userId, movieId, rating columns')
    uim = ratings_df.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    return uim

content_sim = compute_content_similarity(movies['genres'])
user_item_matrix = build_user_item_matrix(ratings)

@st.cache_data
def compute_item_similarity(uim: pd.DataFrame):
    item_sim = cosine_similarity(uim.T)
    return pd.DataFrame(item_sim, index=uim.columns, columns=uim.columns)

item_similarity_df = compute_item_similarity(user_item_matrix)


# -------------------------------
# Recommendation helpers
# -------------------------------
def content_recommend(movie_title, sim_matrix, n=5):
    matches = movies.index[movies['title'] == movie_title]
    if matches.empty:
        return []
    idx = matches[0]
    sim_scores = list(enumerate(sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()

def collaborative_recommend(user_id, uim, item_sim_df, n=5):
    if user_id not in uim.index:
        return []
    user_ratings = uim.loc[user_id]
    scores = item_sim_df.dot(user_ratings) / (item_sim_df.sum(axis=1).replace(0, np.nan))
    scores = scores.fillna(0)
    recommendations = scores.sort_values(ascending=False).head(n)
    movie_titles = movies.set_index('movieId').loc[recommendations.index]['title']
    return movie_titles.tolist()

def hybrid_recommend(user_id, movie_title, alpha=0.5, n=5):
    content_scores = content_recommend(movie_title, content_sim, n=n)
    collab_scores = collaborative_recommend(user_id, user_item_matrix, item_similarity_df, n=n)
    hybrid_list = list(dict.fromkeys(content_scores + collab_scores))
    scores = {m: 0.0 for m in hybrid_list}
    for movie in hybrid_list:
        if movie in content_scores:
            scores[movie] += alpha
        if movie in collab_scores:
            scores[movie] += (1 - alpha)
    sorted_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [m[0] for m in sorted_movies[:n]]


# -------------------------------
# Metrics
# -------------------------------
def precision_recall_at_n(recommended, relevant, n=5):
    recommended_at_n = recommended[:n]
    hits = len(set(recommended_at_n) & set(relevant))
    precision = hits / n
    recall = hits / len(relevant) if relevant else 0
    return precision, recall

def ndcg_at_n(recommended, relevant, n=5):
    rels = [1 if item in relevant else 0 for item in recommended[:n]]
    dcg = sum([rels[i] / np.log2(i+2) for i in range(len(rels))])
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum([ideal_rels[i] / np.log2(i+2) for i in range(len(ideal_rels))])
    return dcg / idcg if idcg > 0 else 0


# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎬Movie Recommendation System")
st.write("A simple demo combining Content-Based and Collaborative Filtering with evaluation metrics.")

# User input (convert options to lists to avoid weird numpy warnings in Streamlit)
user_ids = list(user_item_matrix.index)
movie_titles = list(movies['title'].unique())

user_id = st.selectbox("Select User ID:", user_ids)
movie_title = st.selectbox("Select a Movie:", movie_titles)
alpha = st.slider("Weight for Content-Based (alpha)", 0.0, 1.0, 0.5)

if st.button("Get Recommendations"):
    recommended_movies = hybrid_recommend(user_id, movie_title, alpha=alpha, n=5)
    if not recommended_movies:
        st.info("No recommendations could be generated for the selected inputs.")
    else:
        st.subheader("Recommended Movies:")
        for m in recommended_movies:
            st.write(f"- {m}")

        # Example relevant set (demo purposes)
        relevant_movies = ['Toy Story 2 (1999)', 'Finding Nemo (2003)', 'Monsters, Inc. (2001)']

        precision, recall = precision_recall_at_n(recommended_movies, relevant_movies, n=5)
        ndcg_score = ndcg_at_n(recommended_movies, relevant_movies, n=5)

        # st.subheader("Evaluation Metrics:")
        # st.write(f"**Precision@5:** {precision:.2f}")
        # st.write(f"**Recall@5:** {recall:.2f}")
        # st.write(f"**NDCG@5:** {ndcg_score:.2f}")

        # Plot metrics using Streamlit's charting
        # n_values = [1, 3, 5, 10]
        # precision_scores, recall_scores, ndcg_scores = [], [], []
        # for n in n_values:
        #     p, r = precision_recall_at_n(recommended_movies, relevant_movies, n=n)
        #     precision_scores.append(p)
        #     recall_scores.append(r)
        #     ndcg_scores.append(ndcg_at_n(recommended_movies, relevant_movies, n=n))

        # metrics_df = pd.DataFrame({'Precision': precision_scores, 'Recall': recall_scores, 'NDCG': ndcg_scores}, index=n_values)
        # st.line_chart(metrics_df)

