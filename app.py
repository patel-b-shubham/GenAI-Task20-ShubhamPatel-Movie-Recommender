import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender")


# Load the cleaned data and build the TF-IDF matrix (done once, then kept in memory)
@st.cache_resource
def load_data():
    movies = pd.read_csv("movies_clean.csv")

    # Fill the blanks (empty cells are read as NaN), so "nan" is never shown on the page
    movies["clean_text"] = movies["clean_text"].fillna("")
    movies["genres_text"] = movies["genres_text"].fillna("")
    movies["overview"] = movies["overview"].fillna("")

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(movies["clean_text"])
    return movies, tfidf_matrix


movies, tfidf_matrix = load_data()
indices = pd.Series(movies.index, index=movies["title"])


# Recommendation function: returns the top N most similar movies
def recommend(item_name, top_n=5):
    if item_name not in indices:
        return pd.DataFrame()

    index = indices[item_name]

    # Cosine similarity between the selected movie and all movies
    scores = cosine_similarity(tfidf_matrix[index], tfidf_matrix).ravel()

    # Sort the scores (highest first) and skip the movie itself
    top_indices = scores.argsort()[::-1]
    top_indices = [i for i in top_indices if i != index][:top_n]

    result = movies.iloc[top_indices][["title", "genres_text", "overview"]].copy()
    result["similarity"] = scores[top_indices]
    return result


# ----- User interface -----
st.title("Movie Recommendation System")
st.write("Pick a movie you like and get similar movies. The recommendations are based on the "
         "movie descriptions, genres and keywords (content-based filtering with TF-IDF and cosine similarity).")

# Dropdown to select an item
titles = sorted(movies["title"].tolist())
default_index = titles.index("Avatar") if "Avatar" in titles else 0
selected_movie = st.selectbox("Select a movie", titles, index=default_index)
number_of_movies = st.slider("Number of recommendations", 3, 10, 5)

# Button to generate recommendations
if st.button("Recommend"):
    recommendations = recommend(selected_movie, number_of_movies)

    if recommendations.empty:
        st.error("Movie not found.")
    else:
        # Display the recommended items clearly
        st.subheader("Because you selected: " + selected_movie)
        for _, row in recommendations.iterrows():
            genres = row["genres_text"] if row["genres_text"] != "" else "Not available"
            overview = row["overview"] if row["overview"] != "" else "No description available."

            st.markdown("**" + row["title"] + "**  (similarity: " + str(round(row["similarity"] * 100)) + "%)")
            st.caption("Genres: " + genres)
            st.write(overview)