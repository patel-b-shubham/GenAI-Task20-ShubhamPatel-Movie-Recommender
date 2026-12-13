# Assignment 20 - Building & Deploying a Recommendation System (Movie Recommender)

Name: Shubham Patel

A content-based movie recommendation system. The user selects a movie, and the app shows the most similar movies based on their descriptions, genres and keywords. It is built with Python, pandas, scikit-learn and Streamlit, and deployed on Render.

**Live app:** https://genai-task20-shubhampatel-movie.onrender.com

**GitHub repository:** https://github.com/patel-b-shubham/GenAI-Task20-ShubhamPatel-Movie-Recommender

## Dataset

- **Name:** TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`)
- **Kaggle link:** https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- **Content:** 4,803 movies (4,800 after removing 3 duplicate titles) with columns such as `title`, `overview`, `genres` and `keywords`
- **Item identifier:** `title`
- **Text features used:** `overview`, `genres` and `keywords`

## How it works

1. **Preprocessing:** the overview, genres and keywords of each movie are combined into one text. The text is converted to lowercase, punctuation and special characters are removed, and English stopwords are removed. Missing values are replaced with an empty string.
2. **TF-IDF vectorization:** the cleaned text is converted into numbers with `TfidfVectorizer` (`max_features=5000`, `ngram_range=(1, 2)`), which gives a matrix of 4,800 movies x 5,000 terms.
3. **Cosine similarity:** the similarity between the selected movie and all other movies is calculated. Cosine similarity compares the direction of the vectors and not their length, so long and short descriptions can still be compared fairly.
4. **Recommendation:** the movies with the highest similarity (not counting the selected movie itself) are shown.
5. **App:** a simple Streamlit page with a dropdown to select a movie, a slider to choose how many recommendations (3 to 10), and a button to show them. For each recommended movie it shows the title, the similarity, the genres and the overview.

This is content-based filtering only. No user ratings or collaborative filtering are used.

## Project structure

```
app.py                                  the Streamlit app
movies_clean.csv                        the cleaned movie data used by the app (created by the notebook)
recommendation_system_assignment.ipynb  notebook with the data exploration, preprocessing, TF-IDF,
                                        similarity and the recommend function
requirements.txt                        the Python packages needed
tmdb_5000_movies.csv                    the original dataset
README.md                               this file
.gitignore                              files Git should ignore
```

## Run locally

1. Install the packages:
```
pip install -r requirements.txt
```
2. Start the app:
```
streamlit run app.py
```
3. Open `http://localhost:8501` in your browser if it does not open automatically.

To run the notebook, open it in VS Code (or run `jupyter notebook recommendation_system_assignment.ipynb`) and run all cells. Task 2 of the notebook creates `movies_clean.csv`, which the app loads.

Keep `tmdb_5000_movies.csv` and `movies_clean.csv` in the same folder as the notebook and `app.py`.

## Example results

| Selected movie | Top recommendations |
|---|---|
| Avatar | Aliens, Alien³, Moonraker, Silent Running, Alien |
| The Dark Knight Rises | The Dark Knight, Batman, Batman Forever, Batman Returns, Batman Begins |
| Toy Story | Toy Story 3, Toy Story 2, then weaker matches such as Small Soldiers |

## Limitations

- The recommendations use only text, so they work best for movies with a clear theme or sequels. Movies such as "Titanic" and "Inception" get weaker matches, because their descriptions use words that many other movies share.
- Cast, director, ratings and popularity are not used.

## Deployment (Render)

The app runs as a Render **Web Service** connected to this GitHub repository.

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Instance type:** Free (the app may take about a minute to wake up after a period without visitors)

## Tech stack

Python, pandas, scikit-learn (`TfidfVectorizer`, `cosine_similarity`), Streamlit, Git and GitHub, Render.