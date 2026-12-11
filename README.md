# Assignment 20: Building & Deploying a Recommendation System

# Movie Recommendation System

A content-based movie recommendation system. Select a movie and the app shows the most similar movies, based on their descriptions, genres and keywords.

**Live app:** https://YOUR-APP-NAME.onrender.com

## Dataset

- **Name:** TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`)
- **Kaggle link:** https://www.kaggle.com/tmdb/tmdb-movie-metadata

## How it works

1. **Preprocessing:** the overview, genres and keywords of each movie are combined, converted to lowercase, cleaned of punctuation and special characters, and stopwords are removed.
2. **TF-IDF:** the cleaned text is converted into numeric vectors with `TfidfVectorizer` (`max_features=5000`, `ngram_range=(1, 2)`).
3. **Cosine similarity:** the similarity between the selected movie and all other movies is calculated, and the top N movies are shown.
4. **App:** a simple Streamlit interface with a dropdown, a button and the list of recommendations.

## Files

- `app.py`: the Streamlit app
- `movies_clean.csv`: the cleaned movie data used by the app
- `movie_recommendation.ipynb`: the notebook with the data exploration, preprocessing, TF-IDF, similarity and the recommend function
- `requirements.txt`: the Python packages needed
- `tmdb_5000_movies.csv`: the original dataset

## Run locally

1. Install the packages: `pip install -r requirements.txt`
2. Start the app: `streamlit run app.py`

## Deployment

The app is deployed on Render as a Web Service, connected to this GitHub repository.
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
